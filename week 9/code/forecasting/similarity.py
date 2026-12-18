"""Statewide prevalidation similarity, clustering, and peer definitions."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform


COMPOSITE_WEIGHTS = {"dtw_z": 0.25, "corr_z": 0.10, "level_diff": 0.65}
DTW_WINDOW = 14
N_CLUSTERS = 25
CLUSTER_CANDIDATES = (20, 25, 30)
NEIGHBOR_K = (5, 10, 20)


def zscore_rows(values: np.ndarray) -> np.ndarray:
    means = values.mean(axis=1, keepdims=True)
    stds = values.std(axis=1, keepdims=True)
    stds[stds < 1e-8] = 1.0
    return (values - means) / stds


def normalize_distance(matrix: np.ndarray) -> np.ndarray:
    values = matrix[np.triu_indices_from(matrix, k=1)]
    low, high = float(values.min()), float(values.max())
    if math.isclose(low, high):
        return np.zeros_like(matrix)
    result = (matrix - low) / (high - low)
    np.fill_diagonal(result, 0.0)
    return result


def vectorized_dtw_matrix(values_z: np.ndarray, window: int, batch_size: int) -> np.ndarray:
    n, length = values_z.shape
    result = np.zeros((n, n), dtype=np.float64)
    for batch_start in range(0, n, batch_size):
        batch_end = min(batch_start + batch_size, n)
        left = values_z[batch_start:batch_end]
        width = batch_end - batch_start
        infinity = np.full((width, n), np.inf, dtype=np.float64)
        previous = [infinity] * (length + 1)
        previous[0] = np.zeros((width, n), dtype=np.float64)
        for i in range(1, length + 1):
            current = [infinity] * (length + 1)
            for j in range(max(1, i - window), min(length, i + window) + 1):
                cost = np.abs(left[:, i - 1, None] - values_z[None, :, j - 1])
                current[j] = cost + np.minimum(
                    np.minimum(previous[j], current[j - 1]), previous[j - 1]
                )
            previous = current
        result[batch_start:batch_end] = previous[length]
        print(f"Jul-Sep 2024 DTW rows complete: {batch_end}/{n}", flush=True)
    result = (result + result.T) / 2.0
    np.fill_diagonal(result, 0.0)
    return result


def build_or_load_similarity(
    facilities: list[str],
    peer_raw: np.ndarray,
    output_dir: Path,
    batch_size: int = 16,
) -> tuple[np.ndarray, pd.DataFrame]:
    matrix_dir = output_dir / "similarity_matrices"
    matrix_dir.mkdir(parents=True, exist_ok=True)
    composite_path = matrix_dir / "cna_jul_sep_2024_composite.npy"
    order_path = matrix_dir / "facility_order.csv"
    cached_order = []
    if order_path.exists():
        cached_order = pd.read_csv(order_path, dtype={"facility_id": str})["facility_id"].tolist()
    if composite_path.exists() and cached_order == facilities:
        composite = np.load(composite_path)
        print("Using cached Jul-Sep 2024 similarity matrices.", flush=True)
    else:
        values_z = zscore_rows(peer_raw)
        dtw = vectorized_dtw_matrix(values_z, DTW_WINDOW, batch_size)
        corr = 1.0 - np.corrcoef(values_z)
        corr = np.nan_to_num(corr, nan=1.0, posinf=1.0, neginf=1.0)
        corr = np.clip(corr, 0.0, 2.0)
        np.fill_diagonal(corr, 0.0)
        levels = np.abs(peer_raw.mean(axis=1)[:, None] - peer_raw.mean(axis=1)[None, :])
        composite = (
            COMPOSITE_WEIGHTS["dtw_z"] * normalize_distance(dtw)
            + COMPOSITE_WEIGHTS["corr_z"] * normalize_distance(corr)
            + COMPOSITE_WEIGHTS["level_diff"] * normalize_distance(levels)
        )
        composite = (composite + composite.T) / 2.0
        np.fill_diagonal(composite, 0.0)
        np.save(matrix_dir / "cna_jul_sep_2024_dtw_z.npy", dtw)
        np.save(matrix_dir / "cna_jul_sep_2024_corr_z.npy", corr)
        np.save(matrix_dir / "cna_jul_sep_2024_level_diff.npy", levels)
        np.save(composite_path, composite)
        pd.DataFrame({"matrix_index": range(len(facilities)), "facility_id": facilities}).to_csv(order_path, index=False)

    assignments = cluster_assignments(composite, facilities, N_CLUSTERS)
    return composite, assignments


def cluster_assignments(
    composite: np.ndarray, facilities: list[str], n_clusters: int
) -> pd.DataFrame:
    hierarchy = linkage(squareform(composite, checks=False), method="complete")
    labels = fcluster(hierarchy, t=n_clusters, criterion="maxclust")
    assignments = pd.DataFrame({"facility_id": facilities, "cluster": labels})
    assignments["n_clusters"] = n_clusters
    assignments["cluster_size"] = assignments["cluster"].map(assignments["cluster"].value_counts())
    index = {facility_id: number for number, facility_id in enumerate(facilities)}
    mean_distances = []
    medoid_distances = []
    compactness_lookup = {}
    medoid_lookup = {}
    for cluster, group in assignments.groupby("cluster"):
        members = group["facility_id"].tolist()
        member_indices = [index[member] for member in members]
        within = composite[np.ix_(member_indices, member_indices)]
        if len(members) > 1:
            compactness_lookup[cluster] = float(within[np.triu_indices(len(members), k=1)].mean())
            medoid_lookup[cluster] = members[int(np.argmin(within.mean(axis=1)))]
        else:
            compactness_lookup[cluster] = 0.0
            medoid_lookup[cluster] = members[0]
    for facility_id, cluster in zip(assignments["facility_id"], assignments["cluster"]):
        members = assignments.loc[assignments["cluster"] == cluster, "facility_id"].tolist()
        peers = [member for member in members if member != facility_id]
        distances = [composite[index[facility_id], index[peer]] for peer in peers]
        mean_distances.append(float(np.mean(distances)) if distances else np.nan)
        medoid_distances.append(float(composite[index[facility_id], index[medoid_lookup[cluster]]]))
    assignments["mean_same_cluster_peer_distance"] = mean_distances
    assignments["cluster_compactness"] = assignments["cluster"].map(compactness_lookup)
    assignments["cluster_medoid_facility_id"] = assignments["cluster"].map(medoid_lookup)
    assignments["distance_to_cluster_medoid"] = medoid_distances
    return assignments


def peer_sets(
    target_id: str,
    facilities: list[str],
    composite: np.ndarray,
    assignments: pd.DataFrame,
) -> dict[str, list[str]]:
    index = {facility_id: number for number, facility_id in enumerate(facilities)}
    cluster_lookup = assignments.set_index("facility_id")["cluster"]
    cluster = int(cluster_lookup.loc[target_id])
    same_cluster = assignments.loc[
        (assignments["cluster"] == cluster) & (assignments["facility_id"] != target_id),
        "facility_id",
    ].tolist()
    order = np.argsort(composite[index[target_id]])
    nearest = [facilities[item] for item in order if facilities[item] != target_id]
    result = {"Same cluster": same_cluster}
    for k in NEIGHBOR_K:
        result[f"Nearest neighbors k={k}"] = nearest[:k]
    result["All facilities"] = [facility for facility in facilities if facility != target_id]
    return result
