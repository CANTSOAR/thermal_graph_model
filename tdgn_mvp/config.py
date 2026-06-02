from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TDGNLayerConfig:
    input_dim: int
    output_dim: int
    active_output_dim: int | None = None


@dataclass
class TDGNMutationConfig:
    ema_beta: float = 0.99
    delta_w: float = 1e-3
    delta_t: float = 5e-3
    tau_cold_global: float = 0.05
    tau_hot: float = 0.75
    global_heat: float = 1e-3
    parameter_heat: float = 1e-4
    temperature_max: float = 1.0
    mutation_interval: int = 100
    reward_plateau_threshold: float = 0.8


@dataclass
class TDGNConfig:
    layers: list[TDGNLayerConfig]
    temperature_init: float = 0.25
    activation: str = "tanh"
    mutation: TDGNMutationConfig = field(default_factory=TDGNMutationConfig)
