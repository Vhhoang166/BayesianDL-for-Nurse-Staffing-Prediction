"""Target-aware neural fusion with a shared peer encoder and similarity weights."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .features import make_features
from .rolling import MAX_HORIZON, available_history_z


@dataclass
class PeerInformedMLP:
    scaler: StandardScaler
    params: dict[str, np.ndarray]
    peer_weights: np.ndarray

    def _forward(self, target_x: np.ndarray, peer_x: np.ndarray) -> np.ndarray:
        target_scaled = self.scaler.transform(target_x)
        flat_peer = peer_x.reshape(-1, peer_x.shape[-1])
        peer_scaled = self.scaler.transform(flat_peer).reshape(peer_x.shape)
        target_embedding = np.maximum(0.0, target_scaled @ self.params["Wt"] + self.params["bt"])
        peer_embedding = np.maximum(
            0.0, np.einsum("nmf,fe->nme", peer_scaled, self.params["Wp"]) + self.params["bp"]
        )
        peer_summary = np.einsum("m,nme->ne", self.peer_weights, peer_embedding)
        fused = np.concatenate([target_embedding, peer_summary], axis=1)
        hidden = np.maximum(0.0, fused @ self.params["Wf"] + self.params["bf"])
        return (hidden @ self.params["Wo"] + self.params["bo"]).ravel()

    def predict(self, target_x: np.ndarray, peer_x: np.ndarray) -> np.ndarray:
        return self._forward(target_x, peer_x)


def similarity_weights(distances: np.ndarray) -> np.ndarray:
    distances = np.asarray(distances, dtype=float)
    positive = distances[distances > 0]
    temperature = float(np.median(positive)) if len(positive) else 1.0
    scores = -distances / max(temperature, 1e-8)
    scores -= scores.max()
    weights = np.exp(scores)
    return weights / weights.sum()


def _initialize(feature_count: int, embedding: int, fusion_hidden: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        "Wt": rng.normal(0, np.sqrt(2 / feature_count), (feature_count, embedding)),
        "bt": np.zeros(embedding),
        "Wp": rng.normal(0, np.sqrt(2 / feature_count), (feature_count, embedding)),
        "bp": np.zeros(embedding),
        "Wf": rng.normal(0, np.sqrt(2 / (2 * embedding)), (2 * embedding, fusion_hidden)),
        "bf": np.zeros(fusion_hidden),
        "Wo": rng.normal(0, np.sqrt(2 / fusion_hidden), (fusion_hidden, 1)),
        "bo": np.zeros(1),
    }


def _loss_and_gradients(
    params: dict[str, np.ndarray],
    target_x: np.ndarray,
    peer_x: np.ndarray,
    peer_weights: np.ndarray,
    y: np.ndarray,
    l2: float,
) -> tuple[float, dict[str, np.ndarray]]:
    target_pre = target_x @ params["Wt"] + params["bt"]
    target_embedding = np.maximum(0.0, target_pre)
    peer_pre = np.einsum("nmf,fe->nme", peer_x, params["Wp"]) + params["bp"]
    peer_embedding = np.maximum(0.0, peer_pre)
    peer_summary = np.einsum("m,nme->ne", peer_weights, peer_embedding)
    fused = np.concatenate([target_embedding, peer_summary], axis=1)
    fusion_pre = fused @ params["Wf"] + params["bf"]
    hidden = np.maximum(0.0, fusion_pre)
    prediction = (hidden @ params["Wo"] + params["bo"]).ravel()
    error = prediction - y
    weight_keys = ("Wt", "Wp", "Wf", "Wo")
    loss = float(np.mean(error**2) + l2 * sum(np.sum(params[key] ** 2) for key in weight_keys))

    d_prediction = (2.0 / len(y)) * error[:, None]
    gradients = {
        "Wo": hidden.T @ d_prediction + 2 * l2 * params["Wo"],
        "bo": d_prediction.sum(axis=0),
    }
    d_hidden = d_prediction @ params["Wo"].T
    d_fusion_pre = d_hidden * (fusion_pre > 0)
    gradients["Wf"] = fused.T @ d_fusion_pre + 2 * l2 * params["Wf"]
    gradients["bf"] = d_fusion_pre.sum(axis=0)
    d_fused = d_fusion_pre @ params["Wf"].T
    embedding = target_embedding.shape[1]
    d_target_embedding = d_fused[:, :embedding]
    d_peer_summary = d_fused[:, embedding:]
    d_target_pre = d_target_embedding * (target_pre > 0)
    gradients["Wt"] = target_x.T @ d_target_pre + 2 * l2 * params["Wt"]
    gradients["bt"] = d_target_pre.sum(axis=0)
    d_peer_embedding = d_peer_summary[:, None, :] * peer_weights[None, :, None]
    d_peer_pre = d_peer_embedding * (peer_pre > 0)
    gradients["Wp"] = np.einsum("nmf,nme->fe", peer_x, d_peer_pre) + 2 * l2 * params["Wp"]
    gradients["bp"] = d_peer_pre.sum(axis=(0, 1))
    return loss, gradients


def fit_peer_informed_mlp(
    target_x: np.ndarray,
    peer_x: np.ndarray,
    y: np.ndarray,
    peer_weights: np.ndarray,
    seed: int,
    stop_days: int = 28,
    maximum_epochs: int = 200,
    patience: int = 20,
    embedding: int = 12,
    fusion_hidden: int = 12,
    learning_rate: float = 1e-3,
    l2: float = 1e-3,
) -> tuple[PeerInformedMLP, dict]:
    split = len(y) - stop_days
    scaler = StandardScaler().fit(
        np.vstack([target_x[:split], peer_x[:split].reshape(-1, peer_x.shape[-1])])
    )
    target_scaled = scaler.transform(target_x)
    peer_scaled = scaler.transform(peer_x.reshape(-1, peer_x.shape[-1])).reshape(peer_x.shape)
    params = _initialize(target_x.shape[1], embedding, fusion_hidden, seed)
    first = {key: np.zeros_like(value) for key, value in params.items()}
    second = {key: np.zeros_like(value) for key, value in params.items()}
    best_params = copy.deepcopy(params)
    best_loss = np.inf
    wait = 0
    beta1, beta2, epsilon = 0.9, 0.999, 1e-8
    epoch = 0
    for epoch in range(1, maximum_epochs + 1):
        _, gradients = _loss_and_gradients(
            params, target_scaled[:split], peer_scaled[:split], peer_weights, y[:split], l2
        )
        for key in params:
            first[key] = beta1 * first[key] + (1 - beta1) * gradients[key]
            second[key] = beta2 * second[key] + (1 - beta2) * gradients[key] ** 2
            first_hat = first[key] / (1 - beta1**epoch)
            second_hat = second[key] / (1 - beta2**epoch)
            params[key] -= learning_rate * first_hat / (np.sqrt(second_hat) + epsilon)
        model = PeerInformedMLP(scaler, params, peer_weights)
        stop_prediction = model.predict(target_x[split:], peer_x[split:])
        stop_loss = float(np.mean((y[split:] - stop_prediction) ** 2))
        if np.isfinite(stop_loss) and stop_loss < best_loss - 1e-5:
            best_loss = stop_loss
            best_params = copy.deepcopy(params)
            wait = 0
        else:
            wait += 1
        if wait >= patience:
            break
    return PeerInformedMLP(scaler, best_params, peer_weights), {
        "best_training_only_stop_mse_z": best_loss,
        "epochs_run": epoch,
        "peer_count": len(peer_weights),
        "embedding_size": embedding,
        "fusion_hidden_size": fusion_hidden,
        "learning_rate": learning_rate,
        "l2": l2,
    }


def rolling_peer_mlp_predictions(
    model: PeerInformedMLP,
    target,
    peers: list,
    peer_forecasters: dict[str, object],
    validation_dates: pd.DatetimeIndex,
) -> list[dict]:
    rows = []
    for origin_offset in range(0, len(validation_dates) - MAX_HORIZON + 1):
        target_history = list(available_history_z(target, origin_offset))
        peer_histories = {
            peer.facility_id: list(available_history_z(peer, origin_offset)) for peer in peers
        }
        origin_date = validation_dates[origin_offset] - pd.Timedelta(days=1)
        for horizon in range(1, MAX_HORIZON + 1):
            forecast_date = validation_dates[origin_offset + horizon - 1]
            target_feature = make_features(target_history, forecast_date, len(target_history))
            peer_features = np.vstack([
                make_features(peer_histories[peer.facility_id], forecast_date, len(peer_histories[peer.facility_id]))
                for peer in peers
            ])
            prediction_z = float(model.predict(target_feature[None, :], peer_features[None, :, :])[0])
            target_history.append(prediction_z)
            for peer, peer_feature in zip(peers, peer_features):
                peer_prediction_z = float(peer_forecasters[peer.facility_id].predict(peer_feature[None, :])[0])
                peer_histories[peer.facility_id].append(peer_prediction_z)
            rows.append(
                {
                    "forecast_origin": origin_date,
                    "forecast_date": forecast_date,
                    "horizon": horizon,
                    "actual": target.validation_raw[origin_offset + horizon - 1],
                    "prediction": max(0.0, target.mean + target.std * prediction_z),
                }
            )
    return rows

