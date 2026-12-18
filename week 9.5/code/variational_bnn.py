"""Mean-field variational Bayesian MLP for staffing prediction.

The architecture is intentionally fixed rather than searched: Bayesian
Linear(11, 32) -> ReLU -> Bayesian Linear(32, 16) -> ReLU -> Bayesian
Linear(16, 2).  The two outputs are predictive mean and log aleatoric standard
deviation in the target facility's standardized staffing scale.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr
from sklearn.preprocessing import StandardScaler


def _softplus(value: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, value)


def _sigmoid(value: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(value, -30.0, 30.0)))


@dataclass
class VariationalBayesianMLP:
    scaler: StandardScaler
    posterior_mu: dict[str, np.ndarray]
    posterior_rho: dict[str, np.ndarray]
    weight_samples: dict[str, np.ndarray]
    training_summary: dict
    training_history: list[dict]
    posterior_summary: list[dict]

    def draw_weight_samples(self, draws: int, seed: int) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(seed)
        samples = {}
        for name, mean in self.posterior_mu.items():
            shape = (draws,) + mean.shape
            samples[name] = mean[None, ...] + _softplus(self.posterior_rho[name])[None, ...] * rng.normal(size=shape)
        return samples

    def predict_components(
        self, x: np.ndarray, weight_samples: dict[str, np.ndarray] | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        samples = self.weight_samples if weight_samples is None else weight_samples
        values = self.scaler.transform(np.asarray(x, float))
        rows = []
        variances = []
        for value in values:
            hidden1 = np.maximum(
                0.0,
                np.einsum("i,sij->sj", value, samples["w1"])
                + samples["b1"],
            )
            hidden2 = np.maximum(
                0.0,
                np.einsum("si,sij->sj", hidden1, samples["w2"])
                + samples["b2"],
            )
            output = (
                np.einsum("si,sij->sj", hidden2, samples["w3"])
                + samples["b3"]
            )
            rows.append(output[:, 0])
            variances.append(np.exp(2.0 * np.clip(output[:, 1], -4.0, 2.0)))
        return np.asarray(rows), np.asarray(variances)

    def predict_distribution(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        component_mean, component_variance = self.predict_components(x)
        mean = component_mean.mean(axis=1)
        second_moment = (component_variance + component_mean**2).mean(axis=1)
        variance = np.maximum(second_moment - mean**2, 1e-8)
        return mean, np.sqrt(variance)

    def predict_staffing_risk(
        self,
        x: np.ndarray,
        facility_mean: float,
        facility_std: float,
        threshold: float,
        weight_samples: dict[str, np.ndarray] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Integrate staffing moments, event risk, and shortfall over weight draws."""
        component_z, component_variance_z = self.predict_components(x, weight_samples=weight_samples)
        component_mean = facility_mean + facility_std * component_z
        component_std = np.maximum(facility_std * np.sqrt(component_variance_z), 1e-6)
        mean = component_mean.mean(axis=1)
        variance = np.maximum(
            (component_std**2 + component_mean**2).mean(axis=1) - mean**2,
            1e-8,
        )
        standardized_threshold = (threshold - component_mean) / component_std
        component_risk = ndtr(standardized_threshold)
        density = np.exp(-0.5 * standardized_threshold**2) / np.sqrt(2.0 * np.pi)
        component_shortfall = (
            (threshold - component_mean) * component_risk + component_std * density
        )
        return (
            mean,
            np.sqrt(variance),
            np.clip(component_risk.mean(axis=1), 1e-6, 1.0 - 1e-6),
            np.maximum(component_shortfall.mean(axis=1), 0.0),
        )

    def sample_predictive_step(
        self,
        x: np.ndarray,
        weight_samples: dict[str, np.ndarray],
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Draw one standardized staffing value per row with one weight draw per row."""
        values = self.scaler.transform(np.asarray(x, float))
        if len(values) != weight_samples["w1"].shape[0]:
            raise ValueError("Trajectory rows and posterior weight draws must have the same length.")
        hidden1 = np.maximum(
            0.0,
            np.einsum("si,sij->sj", values, weight_samples["w1"]) + weight_samples["b1"],
        )
        hidden2 = np.maximum(
            0.0,
            np.einsum("si,sij->sj", hidden1, weight_samples["w2"]) + weight_samples["b2"],
        )
        output = np.einsum("si,sij->sj", hidden2, weight_samples["w3"]) + weight_samples["b3"]
        return output[:, 0] + np.exp(np.clip(output[:, 1], -4.0, 2.0)) * rng.normal(size=len(values))


def fit_variational_bayesian_mlp(
    x: np.ndarray,
    y: np.ndarray,
    seed: int = 42,
    epochs: int = 24,
    batch_size: int = 512,
    learning_rate: float = 8e-4,
    posterior_draws: int = 100,
) -> VariationalBayesianMLP:
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    scaler = StandardScaler().fit(x)
    design = scaler.transform(x)
    rng = np.random.default_rng(seed)
    dimensions = (design.shape[1], 32, 16, 2)

    mu = {
        "w1": rng.normal(0.0, np.sqrt(2.0 / dimensions[0]), (dimensions[0], dimensions[1])),
        "b1": np.zeros(dimensions[1]),
        "w2": rng.normal(0.0, np.sqrt(2.0 / dimensions[1]), (dimensions[1], dimensions[2])),
        "b2": np.zeros(dimensions[2]),
        "w3": rng.normal(0.0, 0.08, (dimensions[2], dimensions[3])),
        "b3": np.array([float(np.mean(y)), -0.3]),
    }
    rho = {name: np.full_like(value, -4.0) for name, value in mu.items()}
    adam_m = {name: np.zeros_like(value) for name, value in mu.items()}
    adam_v = {name: np.zeros_like(value) for name, value in mu.items()}
    adam_m_rho = {name: np.zeros_like(value) for name, value in mu.items()}
    adam_v_rho = {name: np.zeros_like(value) for name, value in mu.items()}
    step = 0
    training_history = []

    for epoch in range(epochs):
        order = rng.permutation(len(y))
        nll_sum = 0.0
        for start in range(0, len(y), batch_size):
            index = order[start : start + batch_size]
            xb = design[index]
            yb = y[index]
            epsilon = {name: rng.normal(size=value.shape) for name, value in mu.items()}
            sigma = {name: _softplus(value) for name, value in rho.items()}
            theta = {name: mu[name] + sigma[name] * epsilon[name] for name in mu}

            z1 = xb @ theta["w1"] + theta["b1"]
            h1 = np.maximum(0.0, z1)
            z2 = h1 @ theta["w2"] + theta["b2"]
            h2 = np.maximum(0.0, z2)
            output = h2 @ theta["w3"] + theta["b3"]
            prediction = output[:, 0]
            raw_log_std = output[:, 1]
            log_std = np.clip(raw_log_std, -4.0, 2.0)
            inv_variance = np.exp(-2.0 * log_std)
            residual = prediction - yb
            nll_sum += float(np.sum(log_std + 0.5 * residual**2 * inv_variance))

            grad_output = np.empty_like(output)
            grad_output[:, 0] = residual * inv_variance / len(index)
            grad_output[:, 1] = (1.0 - residual**2 * inv_variance) / len(index)
            grad_output[(raw_log_std < -4.0) | (raw_log_std > 2.0), 1] = 0.0
            grad_theta = {}
            grad_theta["w3"] = h2.T @ grad_output
            grad_theta["b3"] = grad_output.sum(axis=0)
            grad_h2 = grad_output @ theta["w3"].T
            grad_z2 = grad_h2 * (z2 > 0.0)
            grad_theta["w2"] = h1.T @ grad_z2
            grad_theta["b2"] = grad_z2.sum(axis=0)
            grad_h1 = grad_z2 @ theta["w2"].T
            grad_z1 = grad_h1 * (z1 > 0.0)
            grad_theta["w1"] = xb.T @ grad_z1
            grad_theta["b1"] = grad_z1.sum(axis=0)

            step += 1
            for name in mu:
                sigmoid_rho = _sigmoid(rho[name])
                grad_mu = grad_theta[name] + mu[name] / len(y)
                grad_rho = (
                    grad_theta[name] * epsilon[name] * sigmoid_rho
                    + (sigma[name] - 1.0 / np.maximum(sigma[name], 1e-8))
                    * sigmoid_rho
                    / len(y)
                )
                adam_m[name] = 0.9 * adam_m[name] + 0.1 * grad_mu
                adam_v[name] = 0.999 * adam_v[name] + 0.001 * grad_mu**2
                adam_m_rho[name] = 0.9 * adam_m_rho[name] + 0.1 * grad_rho
                adam_v_rho[name] = 0.999 * adam_v_rho[name] + 0.001 * grad_rho**2
                correction1 = 1.0 - 0.9**step
                correction2 = 1.0 - 0.999**step
                mu[name] -= learning_rate * (adam_m[name] / correction1) / (
                    np.sqrt(adam_v[name] / correction2) + 1e-8
                )
                rho[name] -= learning_rate * (adam_m_rho[name] / correction1) / (
                    np.sqrt(adam_v_rho[name] / correction2) + 1e-8
                )
                rho[name] = np.clip(rho[name], -7.0, 1.0)
        mean_nll = nll_sum / len(y)
        kl = 0.0
        for name in mu:
            sigma = _softplus(rho[name])
            kl += 0.5 * float(np.sum(mu[name] ** 2 + sigma**2 - 1.0 - np.log(np.maximum(sigma**2, 1e-16))))
        training_history.append(
            {
                "epoch": epoch + 1,
                "mean_gaussian_nll_without_constant": mean_nll,
                "kl_divergence": kl,
                "negative_elbo_per_training_row": mean_nll + kl / len(y),
            }
        )

    sample_rng = np.random.default_rng(seed + 10000)
    samples = {}
    for name in mu:
        shape = (posterior_draws,) + mu[name].shape
        samples[name] = mu[name][None, ...] + _softplus(rho[name])[None, ...] * sample_rng.normal(size=shape)
    posterior_summary = []
    for layer, names in [
        ("Bayesian Linear 11->32", ["w1", "b1"]),
        ("Bayesian Linear 32->16", ["w2", "b2"]),
        ("Bayesian output 16->2", ["w3", "b3"]),
    ]:
        standard_deviation = np.concatenate([_softplus(rho[name]).ravel() for name in names])
        posterior_summary.append(
            {
                "layer": layer,
                "parameters": int(len(standard_deviation)),
                "mean_posterior_sd": float(np.mean(standard_deviation)),
                "median_posterior_sd": float(np.median(standard_deviation)),
                "max_posterior_sd": float(np.max(standard_deviation)),
            }
        )
    return VariationalBayesianMLP(
        scaler=scaler,
        posterior_mu=mu,
        posterior_rho=rho,
        weight_samples=samples,
        training_summary={
            "architecture": [dimensions[0], 32, 16, 2],
            "posterior_scope": "mean-field variational posterior over every weight and bias",
            "output": "predictive mean plus aleatoric log standard deviation",
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "training_rows": int(len(y)),
            "posterior_predictive_weight_draws": posterior_draws,
            "final_training_gaussian_nll_without_constant": float(training_history[-1]["mean_gaussian_nll_without_constant"]),
            "final_kl_divergence": float(training_history[-1]["kl_divergence"]),
            "final_negative_elbo_per_training_row": float(training_history[-1]["negative_elbo_per_training_row"]),
        },
        training_history=training_history,
        posterior_summary=posterior_summary,
    )
