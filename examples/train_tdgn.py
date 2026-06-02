from __future__ import annotations

import sys
from collections import deque
from pathlib import Path

import torch
from torch import Tensor
from torch.distributions import Categorical

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tdgn_mvp import (
    TDGNMutationConfig,
    ThermalGraphNetwork,
    save_graph_snapshot,
    save_training_plot,
)


class XorBandit:
    """A tiny RL problem that a pure linear policy cannot solve."""

    def __init__(self) -> None:
        self.states = torch.tensor(
            [
                [0.0, 0.0],
                [0.0, 1.0],
                [1.0, 0.0],
                [1.0, 1.0],
            ]
        )
        self.correct_actions = torch.tensor([0, 1, 1, 0], dtype=torch.long)

    def sample(self, batch_size: int) -> tuple[Tensor, Tensor]:
        indices = torch.randint(0, len(self.states), (batch_size,))
        return self.states[indices], self.correct_actions[indices]


def train() -> None:
    torch.manual_seed(5)
    output_dir = Path(__file__).resolve().parents[1] / "outputs" / "train_tdgn"
    output_dir.mkdir(parents=True, exist_ok=True)

    env = XorBandit()
    mutation = TDGNMutationConfig(
        ema_beta=0.95,
        delta_w=0.015,
        delta_t=0.08,
        tau_cold_global=0.19,
        tau_hot=0.24,
        global_heat=0.002,
        parameter_heat=0.0005,
        temperature_max=1.0,
        mutation_interval=20,
        reward_plateau_threshold=0.85,
    )
    policy = ThermalGraphNetwork(
        input_dim=2,
        output_dim=2,
        mutation=mutation,
        initial_connection_pattern="diagonal",
        seed=5,
    )
    optimizer = torch.optim.Adam(policy.parameters(), lr=2e-2)

    reward_window: deque[float] = deque(maxlen=50)
    baseline = 0.0
    reward_history: list[float] = []
    hidden_history: list[int] = []
    edge_history: list[int] = []

    print("initial_summary", policy.summary())
    print("initial_structure", policy.debug_structure())
    save_graph_snapshot(
        policy.debug_structure(),
        output_dir / "graph_step_000.png",
        title="Step 0: initial graph",
    )

    for step in range(240):
        observations, correct_actions = env.sample(batch_size=32)
        logits = policy(observations)
        dist = Categorical(logits=logits)
        actions = dist.sample()
        rewards = (actions == correct_actions).float()

        batch_reward = float(rewards.mean().item())
        reward_window.append(batch_reward)
        baseline = 0.9 * baseline + 0.1 * batch_reward
        advantage = rewards - baseline

        policy_loss = -(dist.log_prob(actions) * advantage.detach()).mean()
        entropy_bonus = dist.entropy().mean()
        loss = policy_loss - 0.01 * entropy_bonus + 1e-4 * policy.temperature_regularizer()

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        policy.apply_parameter_heat()

        recent_reward = sum(reward_window) / len(reward_window)
        mutations = policy.mutate(step, recent_reward)
        summary = policy.summary()
        reward_history.append(batch_reward)
        hidden_history.append(int(summary["hidden_nodes"]))
        edge_history.append(int(summary["edges"]))

        if (step + 1) % 20 == 0 or any(mutations.values()):
            save_graph_snapshot(
                policy.debug_structure(),
                output_dir / f"graph_step_{step + 1:03d}.png",
                title=f"Step {step + 1}: reward={batch_reward:.3f}, avg50={recent_reward:.3f}",
            )
            print(
                "step="
                f"{step + 1:03d} "
                f"reward={batch_reward:.3f} "
                f"avg50={recent_reward:.3f} "
                f"summary={summary} "
                f"mutations={mutations}"
            )

    print("final_summary", policy.summary())
    print("final_structure", policy.debug_structure())
    save_graph_snapshot(
        policy.debug_structure(),
        output_dir / "graph_final.png",
        title="Final graph",
    )
    save_training_plot(
        output_dir / "training_metrics.png",
        rewards=reward_history,
        hidden_nodes=hidden_history,
        edge_counts=edge_history,
    )

    with torch.no_grad():
        logits = policy(env.states)
        predictions = logits.argmax(dim=1)
        accuracy = (predictions == env.correct_actions).float().mean().item()
        print("xor_predictions", predictions.tolist())
        print("xor_accuracy", f"{accuracy:.3f}")
        print("artifacts_dir", str(output_dir))


if __name__ == "__main__":
    train()
