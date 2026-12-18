"""Frozen configuration for the 2024 chronological validation experiment."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ValidationConfig:
    outcome: str = "CNA minutes per resident-day"
    model_train_start: str = "2024-01-01"
    model_train_end: str = "2024-06-30"
    peer_start: str = "2024-07-01"
    peer_end: str = "2024-09-30"
    validation_start: str = "2024-10-01"
    validation_end: str = "2024-12-31"
    portfolio_size: int = 64
    seed: int = 42
    minimum_date_coverage: float = 0.95
    minimum_positive_census_fraction: float = 0.99
    maximum_cna_zero_fraction: float = 0.01
    ridge_alpha: float = 4.0
    random_forest_estimators: int = 200
    random_forest_max_depth: int = 8
    early_stop_days: int = 28
    early_stop_patience: int = 12
    maximum_mlp_epochs: int = 120

    def as_dict(self) -> dict:
        return asdict(self)


MLP_CANDIDATES = (
    {"candidate": "mlp_16_8_l2_1e-4", "hidden_layers": (16, 8), "alpha": 1e-4, "learning_rate_init": 1e-3},
    {"candidate": "mlp_32_16_l2_1e-4", "hidden_layers": (32, 16), "alpha": 1e-4, "learning_rate_init": 1e-3},
    {"candidate": "mlp_32_16_l2_1e-3", "hidden_layers": (32, 16), "alpha": 1e-3, "learning_rate_init": 1e-3},
)

