from __future__ import annotations

import math
import random
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import TDGNMutationConfig


def _inverse_softplus(value: float) -> float:
    tensor_value = torch.tensor(value, dtype=torch.float32)
    return torch.log(torch.expm1(tensor_value)).item()


@dataclass
class NodeState:
    node_id: str
    depth: int
    kind: str
    feature_index: int | None = None


@dataclass
class EdgeState:
    edge_id: str
    src: str
    dst: str
    weight_ema: float
    temperature_ema: float


class ThermalGraphNetwork(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        mutation: TDGNMutationConfig,
        *,
        initial_connection_pattern: str = "full",
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.mutation = mutation
        self.rng = random.Random(seed)

        self.edge_weights = nn.ParameterDict()
        self.edge_raw_temperatures = nn.ParameterDict()

        self.nodes: dict[str, NodeState] = {}
        self.edges: dict[str, EdgeState] = {}
        self._next_hidden_index = 0
        self._next_edge_index = 0

        for input_index in range(input_dim):
            node_id = f"in_{input_index}"
            self.nodes[node_id] = NodeState(
                node_id=node_id,
                depth=0,
                kind="input",
                feature_index=input_index,
            )

        for output_index in range(output_dim):
            node_id = f"out_{output_index}"
            self.nodes[node_id] = NodeState(
                node_id=node_id,
                depth=1000,
                kind="output",
                feature_index=output_index,
            )

        if initial_connection_pattern == "full":
            edge_pairs = [
                (input_index, output_index)
                for input_index in range(input_dim)
                for output_index in range(output_dim)
            ]
        elif initial_connection_pattern == "diagonal":
            edge_pairs = [
                (input_index, input_index % output_dim)
                for input_index in range(input_dim)
            ]
        else:
            raise ValueError(f"Unsupported initial connection pattern: {initial_connection_pattern}")

        for input_index, output_index in edge_pairs:
            self._add_edge(
                src=f"in_{input_index}",
                dst=f"out_{output_index}",
                weight_value=float(torch.empty(1).uniform_(-0.2, 0.2).item()),
                temperature_value=0.15,
            )

    def forward(self, observations: Tensor, sample_noise: bool = True) -> Tensor:
        activations: dict[str, Tensor] = {}
        for node in self.nodes.values():
            if node.kind in {"input", "input_clone"}:
                activations[node.node_id] = observations[:, node.feature_index]

        ordered_nodes = sorted(
            (node for node in self.nodes.values() if node.kind != "input"),
            key=lambda node: (node.depth, node.node_id),
        )

        for node in ordered_nodes:
            incoming = self._incoming_edges(node.node_id)
            if not incoming:
                pre_activation = observations.new_zeros(observations.shape[0])
            else:
                contributions = []
                for edge in incoming:
                    src_value = activations[edge.src]
                    effective_weight = self._sample_effective_weight(edge.edge_id, sample_noise=sample_noise)
                    contributions.append(src_value * effective_weight)
                pre_activation = torch.stack(contributions, dim=0).sum(dim=0)

            if node.kind == "hidden":
                activations[node.node_id] = torch.tanh(pre_activation)
            else:
                activations[node.node_id] = pre_activation

        outputs = [activations[f"out_{index}"] for index in range(self.output_dim)]
        return torch.stack(outputs, dim=1)

    def temperature_regularizer(self) -> Tensor:
        if not self.edges:
            return torch.tensor(0.0)
        return sum(self._temperature(edge_id).square() for edge_id in self.edges)

    @torch.no_grad()
    def apply_parameter_heat(self) -> None:
        for raw_temperature in self.edge_raw_temperatures.values():
            raw_temperature.add_(self.mutation.parameter_heat)

    @torch.no_grad()
    def update_ema(self) -> None:
        beta = self.mutation.ema_beta
        for edge_id, edge in self.edges.items():
            current_weight = float(self.edge_weights[edge_id].item())
            current_temperature = float(self._temperature(edge_id).item())
            edge.weight_ema = beta * edge.weight_ema + (1.0 - beta) * current_weight
            edge.temperature_ema = (
                beta * edge.temperature_ema
                + (1.0 - beta) * current_temperature
                + self.mutation.global_heat
            )

    @torch.no_grad()
    def mutate(self, step: int, recent_reward: float) -> dict[str, int]:
        self.update_ema()
        if (step + 1) % self.mutation.mutation_interval != 0:
            return {"pruned_edges": 0, "created_nodes": 0, "added_edges": 0}

        pruned_edges = self._prune_cold_edges()
        created_nodes = 0
        added_edges = 0

        hot_edge = self._find_hot_edge()
        if hot_edge is not None:
            created_nodes += self._splice_edge(hot_edge.edge_id)

        hot_node = self._find_hot_node()
        if hot_node is not None:
            created_nodes += self._clone_node(hot_node)

        if self._should_add_leap_edge(recent_reward):
            added_edges += self._add_random_forward_edge()

        pruned_edges += self._prune_orphan_hidden_nodes()
        return {
            "pruned_edges": pruned_edges,
            "created_nodes": created_nodes,
            "added_edges": added_edges,
        }

    def summary(self) -> dict[str, float | int]:
        hidden_nodes = [node for node in self.nodes.values() if node.kind == "hidden"]
        return {
            "nodes": len(self.nodes),
            "hidden_nodes": len(hidden_nodes),
            "edges": len(self.edges),
            "avg_temp": self.global_average_temperature(),
        }

    def node_outgoing_temperature(self, node_id: str) -> float:
        outgoing = self._outgoing_edges(node_id)
        if not outgoing:
            return 0.0
        return sum(edge.temperature_ema for edge in outgoing) / len(outgoing)

    def global_average_temperature(self) -> float:
        if not self.edges:
            return 0.0
        return sum(edge.temperature_ema for edge in self.edges.values()) / len(self.edges)

    def debug_structure(self) -> dict[str, list[dict[str, object]]]:
        nodes = [
            {
                "node_id": node.node_id,
                "kind": node.kind,
                "depth": node.depth,
            }
            for node in sorted(self.nodes.values(), key=lambda node: (node.depth, node.node_id))
        ]
        edges = [
            {
                "edge_id": edge.edge_id,
                "src": edge.src,
                "dst": edge.dst,
                "weight_ema": round(edge.weight_ema, 4),
                "temperature_ema": round(edge.temperature_ema, 4),
            }
            for edge in sorted(self.edges.values(), key=lambda edge: edge.edge_id)
        ]
        return {"nodes": nodes, "edges": edges}

    def _sample_effective_weight(self, edge_id: str, *, sample_noise: bool) -> Tensor:
        weight = self.edge_weights[edge_id]
        if not sample_noise:
            return weight
        eps = torch.randn_like(weight)
        return weight + self._temperature(edge_id) * eps

    def _temperature(self, edge_id: str) -> Tensor:
        return F.softplus(self.edge_raw_temperatures[edge_id]).clamp(max=self.mutation.temperature_max)

    def _incoming_edges(self, node_id: str) -> list[EdgeState]:
        return [edge for edge in self.edges.values() if edge.dst == node_id]

    def _outgoing_edges(self, node_id: str) -> list[EdgeState]:
        return [edge for edge in self.edges.values() if edge.src == node_id]

    def _add_edge(
        self,
        *,
        src: str,
        dst: str,
        weight_value: float,
        temperature_value: float,
    ) -> str:
        if self.nodes[src].depth >= self.nodes[dst].depth:
            raise ValueError(f"Edge {src}->{dst} violates DAG depth ordering")

        edge_id = f"e_{self._next_edge_index}"
        self._next_edge_index += 1
        self.edge_weights[edge_id] = nn.Parameter(torch.tensor(weight_value, dtype=torch.float32))
        self.edge_raw_temperatures[edge_id] = nn.Parameter(
            torch.tensor(_inverse_softplus(temperature_value), dtype=torch.float32)
        )
        self.edges[edge_id] = EdgeState(
            edge_id=edge_id,
            src=src,
            dst=dst,
            weight_ema=weight_value,
            temperature_ema=temperature_value,
        )
        return edge_id

    def _remove_edge(self, edge_id: str) -> None:
        del self.edges[edge_id]
        del self.edge_weights[edge_id]
        del self.edge_raw_temperatures[edge_id]

    def _add_hidden_node(self, depth: int) -> str:
        node_id = f"h_{self._next_hidden_index}"
        self._next_hidden_index += 1
        self.nodes[node_id] = NodeState(node_id=node_id, depth=depth, kind="hidden")
        return node_id

    def _remove_hidden_node(self, node_id: str) -> int:
        removed_edges = 0
        for edge in list(self._incoming_edges(node_id)) + list(self._outgoing_edges(node_id)):
            if edge.edge_id in self.edges:
                self._remove_edge(edge.edge_id)
                removed_edges += 1
        del self.nodes[node_id]
        return removed_edges

    def _find_hot_edge(self) -> EdgeState | None:
        candidate_edges = [
            edge
            for edge in self.edges.values()
            if edge.temperature_ema > self.mutation.tau_hot and self.nodes[edge.src].kind != "output"
        ]
        if not candidate_edges:
            return None
        return max(candidate_edges, key=lambda edge: edge.temperature_ema)

    def _find_hot_node(self) -> str | None:
        candidates = [
            node.node_id
            for node in self.nodes.values()
            if node.kind != "output" and self._outgoing_edges(node.node_id)
        ]
        if not candidates:
            return None

        hottest_node = max(candidates, key=self.node_outgoing_temperature)
        if self.node_outgoing_temperature(hottest_node) <= self.mutation.tau_hot:
            return None
        return hottest_node

    def _should_add_leap_edge(self, recent_reward: float) -> bool:
        return (
            self.global_average_temperature() < self.mutation.tau_cold_global
            and recent_reward < self.mutation.reward_plateau_threshold
        )

    @torch.no_grad()
    def _prune_cold_edges(self) -> int:
        pruned = 0
        for edge_id, edge in list(self.edges.items()):
            if abs(edge.weight_ema) < self.mutation.delta_w and edge.temperature_ema < self.mutation.delta_t:
                self._remove_edge(edge_id)
                pruned += 1
        return pruned

    @torch.no_grad()
    def _prune_orphan_hidden_nodes(self) -> int:
        pruned_edges = 0
        orphan_nodes = []
        for node in self.nodes.values():
            if node.kind != "hidden":
                continue
            if not self._incoming_edges(node.node_id) or not self._outgoing_edges(node.node_id):
                orphan_nodes.append(node.node_id)
        for node_id in orphan_nodes:
            pruned_edges += self._remove_hidden_node(node_id)
        return pruned_edges

    @torch.no_grad()
    def _splice_edge(self, edge_id: str) -> int:
        if edge_id not in self.edges:
            return 0

        edge = self.edges[edge_id]
        src_depth = self.nodes[edge.src].depth
        dst_depth = self.nodes[edge.dst].depth
        hidden_depth = self._allocate_depth_between(edge.src, edge.dst)
        hidden_node = self._add_hidden_node(hidden_depth)

        old_weight = float(self.edge_weights[edge_id].item())
        magnitude = math.sqrt(abs(old_weight)) if abs(old_weight) > 1e-6 else 0.1
        first_weight = magnitude
        second_weight = math.copysign(magnitude, old_weight if abs(old_weight) > 1e-6 else 1.0)

        src = edge.src
        dst = edge.dst
        self._remove_edge(edge_id)
        self._add_edge(
            src=src,
            dst=hidden_node,
            weight_value=first_weight,
            temperature_value=self.mutation.temperature_max,
        )
        self._add_edge(
            src=hidden_node,
            dst=dst,
            weight_value=second_weight,
            temperature_value=self.mutation.temperature_max,
        )
        return 1

    @torch.no_grad()
    def _clone_node(self, node_id: str) -> int:
        original = self.nodes[node_id]
        if original.kind == "output":
            return 0

        clone_depth = 0 if original.kind == "input" else original.depth
        clone_id = self._add_hidden_node(clone_depth)
        if original.kind == "input":
            self.nodes[clone_id].kind = "input_clone"
            self.nodes[clone_id].feature_index = original.feature_index

        incoming = self._incoming_edges(node_id)
        outgoing = self._outgoing_edges(node_id)

        for edge in incoming:
            original_weight = float(self.edge_weights[edge.edge_id].item())
            halved_weight = original_weight * 0.5
            self.edge_weights[edge.edge_id].fill_(halved_weight)
            edge.weight_ema = halved_weight
            self._add_edge(
                src=edge.src,
                dst=clone_id,
                weight_value=halved_weight,
                temperature_value=self.mutation.temperature_max,
            )

        if original.kind == "input":
            incoming = []

        for edge in outgoing:
            original_weight = float(self.edge_weights[edge.edge_id].item())
            halved_weight = original_weight * 0.5
            self.edge_weights[edge.edge_id].fill_(halved_weight)
            edge.weight_ema = halved_weight
            self._add_edge(
                src=clone_id,
                dst=edge.dst,
                weight_value=halved_weight,
                temperature_value=self.mutation.temperature_max,
            )

        return 1

    @torch.no_grad()
    def _add_random_forward_edge(self) -> int:
        candidates = []
        for src in self.nodes.values():
            if src.kind == "output":
                continue
            for dst in self.nodes.values():
                if dst.kind in {"input", "input_clone"}:
                    continue
                if src.node_id == dst.node_id:
                    continue
                if src.depth >= dst.depth:
                    continue
                if self._edge_exists(src.node_id, dst.node_id):
                    continue
                candidates.append((src.node_id, dst.node_id))

        if not candidates:
            return 0

        src, dst = self.rng.choice(candidates)
        self._add_edge(src=src, dst=dst, weight_value=0.0, temperature_value=self.mutation.temperature_max)
        return 1

    def _edge_exists(self, src: str, dst: str) -> bool:
        return any(edge.src == src and edge.dst == dst for edge in self.edges.values())

    def _allocate_depth_between(self, src_id: str, dst_id: str) -> int:
        src_depth = self.nodes[src_id].depth
        dst_depth = self.nodes[dst_id].depth
        if dst_depth - src_depth > 1:
            return (src_depth + dst_depth) // 2

        self._rebalance_hidden_depths()
        src_depth = self.nodes[src_id].depth
        dst_depth = self.nodes[dst_id].depth
        if dst_depth - src_depth <= 1:
            raise RuntimeError("Unable to allocate depth between adjacent nodes after rebalance")
        return (src_depth + dst_depth) // 2

    def _rebalance_hidden_depths(self) -> None:
        hidden_nodes = sorted(
            (node for node in self.nodes.values() if node.kind == "hidden"),
            key=lambda node: (node.depth, node.node_id),
        )
        if not hidden_nodes:
            return
        max_slots = 998
        step = max(1, max_slots // (len(hidden_nodes) + 1))
        for index, node in enumerate(hidden_nodes, start=1):
            node.depth = min(999, index * step)
