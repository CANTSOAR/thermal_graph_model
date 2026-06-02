from __future__ import annotations

import math
import sys
from collections import deque
from pathlib import Path

import gymnasium as gym
import torch
from torch import Tensor
from torch.distributions import Categorical

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tdgn_mvp import (
    TDGNMutationConfig,
    ThermalGraphNetwork,
    save_cartpole_evaluation_snapshot,
    save_cartpole_mp4,
    save_graph_snapshot,
    save_training_plot,
)


def normalize_observation(observation: Tensor) -> Tensor:
    scale = torch.tensor([4.8, 5.0, 0.418, 5.0], dtype=torch.float32)
    return torch.clamp(observation / scale, min=-1.0, max=1.0)


def discounted_returns(rewards: list[float], gamma: float) -> Tensor:
    running = 0.0
    returns = []
    for reward in reversed(rewards):
        running = reward + gamma * running
        returns.append(running)
    returns.reverse()
    tensor = torch.tensor(returns, dtype=torch.float32)
    if tensor.numel() > 1:
        tensor = (tensor - tensor.mean()) / (tensor.std(unbiased=False) + 1e-6)
    return tensor


def select_action(policy: ThermalGraphNetwork, observation: Tensor) -> tuple[Tensor, Tensor]:
    logits = policy(observation.unsqueeze(0)).squeeze(0)
    distribution = Categorical(logits=logits)
    action = distribution.sample()
    return action, distribution.log_prob(action)


def run_training_episode(
    env: gym.Env,
    policy: ThermalGraphNetwork,
    *,
    gamma: float,
) -> tuple[Tensor, float, int]:
    observation, _ = env.reset()
    done = False
    truncated = False

    log_probs: list[Tensor] = []
    rewards: list[float] = []

    while not done and not truncated:
        obs_tensor = normalize_observation(torch.tensor(observation, dtype=torch.float32))
        action, log_prob = select_action(policy, obs_tensor)
        observation, reward, done, truncated, _ = env.step(int(action.item()))
        log_probs.append(log_prob)
        rewards.append(float(reward))

    returns = discounted_returns(rewards, gamma)
    policy_loss = -(torch.stack(log_probs) * returns).sum()
    return policy_loss, float(sum(rewards)), len(rewards)


@torch.no_grad()
def evaluate_policy(
    policy: ThermalGraphNetwork,
    *,
    seed: int,
    max_steps: int = 500,
) -> tuple[float, int, list[tuple[float, float, float, float]]]:
    env = gym.make("CartPole-v1")
    observation, _ = env.reset(seed=seed)
    states = [tuple(float(value) for value in observation)]
    episode_return = 0.0
    steps = 0

    while steps < max_steps:
        obs_tensor = normalize_observation(torch.tensor(observation, dtype=torch.float32))
        logits = policy(obs_tensor.unsqueeze(0)).squeeze(0)
        action = int(logits.argmax().item())
        observation, reward, done, truncated, _ = env.step(action)
        episode_return += float(reward)
        steps += 1
        states.append(tuple(float(value) for value in observation))
        if done or truncated:
            break

    env.close()
    return episode_return, steps, states


def train() -> None:
    torch.manual_seed(11)

    output_dir = Path(__file__).resolve().parents[1] / "outputs" / "cartpole_tdgn"
    output_dir.mkdir(parents=True, exist_ok=True)

    mutation = TDGNMutationConfig(
        ema_beta=0.97,
        delta_w=0.01,
        delta_t=0.05,
        tau_cold_global=0.12,
        tau_hot=0.18,
        global_heat=0.0015,
        parameter_heat=0.0003,
        temperature_max=1.0,
        mutation_interval=10,
        reward_plateau_threshold=250.0,
    )
    policy = ThermalGraphNetwork(
        input_dim=4,
        output_dim=2,
        mutation=mutation,
        initial_connection_pattern="diagonal",
        seed=11,
    )
    optimizer = torch.optim.Adam(policy.parameters(), lr=8e-3)
    env = gym.make("CartPole-v1")

    episodes = 180
    eval_interval = 20
    gamma = 0.99
    recent_returns: deque[float] = deque(maxlen=25)

    train_returns: list[float] = []
    eval_returns: list[float] = []
    hidden_history: list[int] = []
    edge_history: list[int] = []

    save_graph_snapshot(
        policy.debug_structure(),
        output_dir / "graph_episode_000.png",
        title="Episode 0: initial graph",
    )

    initial_eval_return, initial_eval_length, initial_states = evaluate_policy(policy, seed=101)
    save_cartpole_evaluation_snapshot(
        output_dir / "cartpole_eval_episode_000.png",
        states=initial_states,
        structure=policy.debug_structure(),
        title="Episode 0 evaluation",
        episode_return=initial_eval_return,
        episode_length=initial_eval_length,
    )
    save_cartpole_mp4(
        output_dir / "cartpole_eval_episode_000.mp4",
        states=initial_states,
        title="Episode 0 evaluation",
    )

    print("initial_summary", policy.summary())

    for episode in range(1, episodes + 1):
        policy_loss, episode_return, episode_length = run_training_episode(
            env,
            policy,
            gamma=gamma,
        )
        loss = policy_loss + 1e-4 * policy.temperature_regularizer()

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        policy.apply_parameter_heat()

        recent_returns.append(episode_return)
        recent_mean_return = sum(recent_returns) / len(recent_returns)
        mutations = policy.mutate(episode - 1, recent_mean_return)
        summary = policy.summary()

        train_returns.append(episode_return)
        hidden_history.append(int(summary["hidden_nodes"]))
        edge_history.append(int(summary["edges"]))

        if episode % 10 == 0 or any(mutations.values()):
            print(
                "episode="
                f"{episode:03d} "
                f"return={episode_return:.1f} "
                f"len={episode_length} "
                f"avg25={recent_mean_return:.1f} "
                f"summary={summary} "
                f"mutations={mutations}"
            )

        if episode % eval_interval == 0:
            eval_return, eval_length, eval_states = evaluate_policy(policy, seed=100 + episode)
            eval_returns.append(eval_return)
            save_graph_snapshot(
                policy.debug_structure(),
                output_dir / f"graph_episode_{episode:03d}.png",
                title=f"Episode {episode}: graph",
            )
            save_cartpole_evaluation_snapshot(
                output_dir / f"cartpole_eval_episode_{episode:03d}.png",
                states=eval_states,
                structure=policy.debug_structure(),
                title=f"Episode {episode} evaluation",
                episode_return=eval_return,
                episode_length=eval_length,
            )
            save_cartpole_mp4(
                output_dir / f"cartpole_eval_episode_{episode:03d}.mp4",
                states=eval_states,
                title=f"Episode {episode} evaluation",
            )
            print(
                "evaluation="
                f"{episode:03d} "
                f"return={eval_return:.1f} "
                f"len={eval_length}"
            )

    env.close()

    save_training_plot(
        output_dir / "training_metrics.png",
        rewards=train_returns,
        hidden_nodes=hidden_history,
        edge_counts=edge_history,
    )

    print("final_summary", policy.summary())
    print("artifacts_dir", str(output_dir))


if __name__ == "__main__":
    train()
