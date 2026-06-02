from __future__ import annotations

from torch import Tensor

from .model import TDGNNetwork


def tdgn_loss(base_loss: Tensor, model: TDGNNetwork, lambda_temp: float) -> Tensor:
    return base_loss + lambda_temp * model.temperature_regularizer()


def run_tdgn_maintenance(
    model: TDGNNetwork,
    step: int,
    mutation_interval: int | None = None,
) -> dict[str, int]:
    model.update_ema()

    interval = mutation_interval or model.mutation_config.mutation_interval
    if interval <= 0:
        return {"pruned_edges": 0, "created_nodes": 0}
    if (step + 1) % interval != 0:
        return {"pruned_edges": 0, "created_nodes": 0}
    return model.mutate_topology()
