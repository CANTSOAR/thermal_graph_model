from __future__ import annotations

from dataclasses import asdict

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import TDGNConfig


def _make_activation(name: str) -> nn.Module:
    activations = {
        "relu": nn.ReLU(),
        "tanh": nn.Tanh(),
        "gelu": nn.GELU(),
        "elu": nn.ELU(),
        "identity": nn.Identity(),
    }
    try:
        return activations[name]
    except KeyError as exc:
        raise ValueError(f"Unsupported activation: {name}") from exc


def _inverse_softplus(value: float) -> float:
    tensor_value = torch.tensor(value, dtype=torch.float32)
    return torch.log(torch.expm1(tensor_value)).item()


class TDGNLinear(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        active_output_dim: int,
        temperature_init: float,
        temperature_max: float,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.temperature_max = temperature_max

        self.weight = nn.Parameter(torch.empty(output_dim, input_dim))
        self.raw_temperature = nn.Parameter(
            torch.full(
                (output_dim, input_dim),
                _inverse_softplus(temperature_init),
            )
        )

        self.register_buffer("edge_mask", torch.zeros(output_dim, input_dim, dtype=torch.bool))
        self.register_buffer("weight_ema", torch.zeros(output_dim, input_dim))
        self.register_buffer("temperature_ema", torch.zeros(output_dim, input_dim))
        self.register_buffer("active_outputs", torch.zeros(output_dim, dtype=torch.bool))

        self.reset_parameters(active_output_dim)

    def reset_parameters(self, active_output_dim: int) -> None:
        nn.init.xavier_uniform_(self.weight)
        self.edge_mask.zero_()
        self.active_outputs.zero_()
        self.active_outputs[:active_output_dim] = True
        self.edge_mask[:active_output_dim, :] = True
        with torch.no_grad():
            temp = self.temperature()
            self.weight_ema.copy_(self.weight)
            self.temperature_ema.copy_(temp)

    def temperature(self) -> Tensor:
        return F.softplus(self.raw_temperature).clamp(max=self.temperature_max)

    def effective_weight(self) -> Tensor:
        eps = torch.randn_like(self.weight)
        noisy_weight = self.weight + self.temperature() * eps
        return noisy_weight * self.edge_mask

    def forward(self, x: Tensor) -> Tensor:
        output = F.linear(x, self.effective_weight())
        return output * self.active_outputs.to(dtype=output.dtype)

    @torch.no_grad()
    def update_ema(self, beta: float, global_heat: float) -> None:
        current_temp = self.temperature()
        self.weight_ema.mul_(beta).add_(self.weight, alpha=1.0 - beta)
        self.temperature_ema.mul_(beta).add_(current_temp, alpha=1.0 - beta)
        self.temperature_ema.add_(global_heat)

    def temperature_regularizer(self) -> Tensor:
        return self.temperature().square().sum()


class TDGNNetwork(nn.Module):
    def __init__(self, config: TDGNConfig) -> None:
        super().__init__()
        self.config = config
        self.mutation_config = config.mutation
        self.activation = _make_activation(config.activation)

        layers = []
        for layer_cfg in config.layers:
            active_output_dim = (
                layer_cfg.output_dim
                if layer_cfg.active_output_dim is None
                else layer_cfg.active_output_dim
            )
            layers.append(
                TDGNLinear(
                    input_dim=layer_cfg.input_dim,
                    output_dim=layer_cfg.output_dim,
                    active_output_dim=active_output_dim,
                    temperature_init=config.temperature_init,
                    temperature_max=config.mutation.temperature_max,
                )
            )
        self.layers = nn.ModuleList(layers)

    def forward(self, x: Tensor) -> Tensor:
        hidden = x
        for index, layer in enumerate(self.layers):
            hidden = layer(hidden)
            if index < len(self.layers) - 1:
                hidden = self.activation(hidden)
        return hidden

    def temperature_regularizer(self) -> Tensor:
        return sum(layer.temperature_regularizer() for layer in self.layers)

    @torch.no_grad()
    def update_ema(self) -> None:
        for layer in self.layers:
            layer.update_ema(
                beta=self.mutation_config.ema_beta,
                global_heat=self.mutation_config.global_heat,
            )

    @torch.no_grad()
    def mutate_topology(self) -> dict[str, int]:
        pruned_edges = 0
        created_nodes = 0

        for layer in self.layers:
            prune_mask = (
                layer.edge_mask
                & (layer.weight_ema.abs() < self.mutation_config.delta_w)
                & (layer.temperature_ema < self.mutation_config.delta_t)
            )
            pruned_edges += int(prune_mask.sum().item())
            layer.edge_mask[prune_mask] = False

        for layer_index in range(len(self.layers) - 1):
            source = self.layers[layer_index]
            target = self.layers[layer_index + 1]

            hot_nodes = (
                source.active_outputs
                & source.temperature_ema.max(dim=1).values.gt(self.mutation_config.tau_hot)
            )
            available_nodes = (~source.active_outputs).nonzero(as_tuple=False).flatten()

            if available_nodes.numel() == 0:
                continue

            for hot_idx in hot_nodes.nonzero(as_tuple=False).flatten():
                if available_nodes.numel() == 0:
                    break

                newborn_idx = int(available_nodes[0].item())
                available_nodes = available_nodes[1:]

                self._duplicate_hidden_unit(source, target, int(hot_idx.item()), newborn_idx)
                created_nodes += 1

        self._deactivate_disconnected_hidden_units()
        return {"pruned_edges": pruned_edges, "created_nodes": created_nodes}

    @torch.no_grad()
    def _duplicate_hidden_unit(
        self,
        source: TDGNLinear,
        target: TDGNLinear,
        hot_idx: int,
        newborn_idx: int,
    ) -> None:
        source.active_outputs[newborn_idx] = True

        source.edge_mask[newborn_idx] = source.edge_mask[hot_idx]
        source.weight[newborn_idx] = source.weight[hot_idx] * 0.5
        source.weight[hot_idx].mul_(0.5)
        source.weight_ema[newborn_idx] = source.weight_ema[hot_idx]
        source.temperature_ema[newborn_idx].fill_(self.mutation_config.temperature_max)
        source.raw_temperature[newborn_idx].fill_(
            _inverse_softplus(self.mutation_config.temperature_max)
        )

        target.edge_mask[:, newborn_idx] = target.edge_mask[:, hot_idx]
        target.weight[:, newborn_idx] = target.weight[:, hot_idx] * 0.5
        target.weight[:, hot_idx].mul_(0.5)
        target.weight_ema[:, newborn_idx] = target.weight_ema[:, hot_idx]
        target.temperature_ema[:, newborn_idx].fill_(self.mutation_config.temperature_max)
        target.raw_temperature[:, newborn_idx].fill_(
            _inverse_softplus(self.mutation_config.temperature_max)
        )

    @torch.no_grad()
    def _deactivate_disconnected_hidden_units(self) -> None:
        for layer_index in range(len(self.layers) - 1):
            source = self.layers[layer_index]
            target = self.layers[layer_index + 1]
            still_connected = source.edge_mask.any(dim=1) & target.edge_mask.any(dim=0)
            source.active_outputs &= still_connected

    def summary(self) -> dict[str, object]:
        layer_summaries = []
        for layer in self.layers:
            layer_summaries.append(
                {
                    "input_dim": layer.input_dim,
                    "output_dim": layer.output_dim,
                    "active_outputs": int(layer.active_outputs.sum().item()),
                    "active_edges": int(layer.edge_mask.sum().item()),
                }
            )

        return {
            "activation": self.config.activation,
            "mutation": asdict(self.mutation_config),
            "layers": layer_summaries,
        }
