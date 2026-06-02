from __future__ import annotations

import argparse
import json
import math
import sys
from collections import deque
from pathlib import Path

import gymnasium as gym
import torch
from torch import Tensor, nn
from torch.distributions import Categorical

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tdgn_mvp import (
    TDGNMutationConfig,
    ThermalGraphNetwork,
    save_acrobot_evaluation_snapshot,
    save_comparison_plot,
    save_graph_snapshot,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare Acrobot baselines against TDGN variants.")
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--eval-interval", type=int, default=10)
    parser.add_argument("--seeds", type=int, nargs="+", default=[13, 23, 33])
    parser.add_argument("--output-dir", type=str, default="outputs/acrobot_compare")
    return parser.parse_args()


def normalize_observation(observation: Tensor) -> Tensor:
    scale = torch.tensor([1.0, 1.0, 1.0, 1.0, 4.0 * math.pi, 9.0 * math.pi], dtype=torch.float32)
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


class MLPActorCritic(nn.Module):
    def __init__(self, input_dim: int, action_dim: int, hidden_dims: list[int]) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        current_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(current_dim, hidden_dim))
            layers.append(nn.Tanh())
            current_dim = hidden_dim
        self.backbone = nn.Sequential(*layers)
        self.policy_head = nn.Linear(current_dim, action_dim)
        self.value_head = nn.Linear(current_dim, 1)

    def forward(self, observation: Tensor) -> tuple[Tensor, Tensor]:
        features = self.backbone(observation)
        return self.policy_head(features), self.value_head(features).squeeze(-1)

    def summary(self) -> dict[str, int]:
        return {"parameters": sum(param.numel() for param in self.parameters())}


class TDGNActorCritic(nn.Module):
    def __init__(
        self,
        input_dim: int,
        action_dim: int,
        mutation: TDGNMutationConfig,
        *,
        allow_growth: bool,
        seed: int,
    ) -> None:
        super().__init__()
        self.allow_growth = allow_growth
        self.policy_graph = ThermalGraphNetwork(
            input_dim=input_dim,
            output_dim=action_dim,
            mutation=mutation,
            initial_connection_pattern="diagonal",
            seed=seed,
        )
        self.value_graph = ThermalGraphNetwork(
            input_dim=input_dim,
            output_dim=1,
            mutation=mutation,
            initial_connection_pattern="diagonal",
            seed=seed + 1000,
        )

    def forward(self, observation: Tensor, *, sample_noise: bool = True) -> tuple[Tensor, Tensor]:
        logits = self.policy_graph(observation, sample_noise=sample_noise)
        value = self.value_graph(observation, sample_noise=sample_noise).squeeze(-1)
        return logits, value

    def temperature_regularizer(self) -> Tensor:
        return self.policy_graph.temperature_regularizer() + self.value_graph.temperature_regularizer()

    @torch.no_grad()
    def step_topology(self, step: int, recent_reward: float) -> dict[str, int]:
        self.policy_graph.apply_parameter_heat()
        self.value_graph.apply_parameter_heat()

        if not self.allow_growth:
            self.policy_graph.update_ema()
            self.value_graph.update_ema()
            return {"pruned_edges": 0, "created_nodes": 0, "added_edges": 0}

        policy_mutations = self.policy_graph.mutate(step, recent_reward)
        value_mutations = self.value_graph.mutate(step, recent_reward)
        return {
            "pruned_edges": policy_mutations["pruned_edges"] + value_mutations["pruned_edges"],
            "created_nodes": policy_mutations["created_nodes"] + value_mutations["created_nodes"],
            "added_edges": policy_mutations["added_edges"] + value_mutations["added_edges"],
        }

    def summary(self) -> dict[str, object]:
        return {
            "policy_graph": self.policy_graph.summary(),
            "value_graph": self.value_graph.summary(),
        }


def make_model(model_name: str, *, input_dim: int, action_dim: int, seed: int) -> nn.Module:
    if model_name == "mlp_small":
        return MLPActorCritic(input_dim, action_dim, hidden_dims=[32])
    if model_name == "mlp_large":
        return MLPActorCritic(input_dim, action_dim, hidden_dims=[64, 64])
    if model_name == "tdgn_fixed":
        return TDGNActorCritic(
            input_dim,
            action_dim,
            mutation=TDGNMutationConfig(
                ema_beta=0.98,
                delta_w=0.01,
                delta_t=0.04,
                tau_cold_global=0.10,
                tau_hot=0.16,
                global_heat=0.001,
                parameter_heat=0.0002,
                temperature_max=1.0,
                mutation_interval=10,
                reward_plateau_threshold=-120.0,
            ),
            allow_growth=False,
            seed=seed,
        )
    if model_name == "tdgn_growth":
        return TDGNActorCritic(
            input_dim,
            action_dim,
            mutation=TDGNMutationConfig(
                ema_beta=0.98,
                delta_w=0.01,
                delta_t=0.04,
                tau_cold_global=0.10,
                tau_hot=0.16,
                global_heat=0.001,
                parameter_heat=0.0002,
                temperature_max=1.0,
                mutation_interval=10,
                reward_plateau_threshold=-120.0,
            ),
            allow_growth=True,
            seed=seed,
        )
    raise ValueError(f"Unsupported model: {model_name}")


def policy_value_forward(model: nn.Module, observation: Tensor, *, sample_noise: bool) -> tuple[Tensor, Tensor]:
    if isinstance(model, TDGNActorCritic):
        return model(observation, sample_noise=sample_noise)
    logits, value = model(observation)
    return logits, value


def temperature_regularizer(model: nn.Module) -> Tensor:
    if isinstance(model, TDGNActorCritic):
        return model.temperature_regularizer()
    return torch.tensor(0.0)


@torch.no_grad()
def model_summary(model: nn.Module) -> dict[str, object]:
    if isinstance(model, TDGNActorCritic):
        return model.summary()
    if isinstance(model, MLPActorCritic):
        return model.summary()
    return {}


def parameter_count(model: nn.Module) -> int:
    return sum(param.numel() for param in model.parameters())


@torch.no_grad()
def tdgn_size_metrics(model: nn.Module) -> dict[str, int] | None:
    if not isinstance(model, TDGNActorCritic):
        return None
    policy_summary = model.policy_graph.summary()
    value_summary = model.value_graph.summary()
    return {
        "policy_hidden_nodes": int(policy_summary["hidden_nodes"]),
        "policy_edges": int(policy_summary["edges"]),
        "value_hidden_nodes": int(value_summary["hidden_nodes"]),
        "value_edges": int(value_summary["edges"]),
        "total_hidden_nodes": int(policy_summary["hidden_nodes"]) + int(value_summary["hidden_nodes"]),
        "total_edges": int(policy_summary["edges"]) + int(value_summary["edges"]),
    }


def run_training_episode(env: gym.Env, model: nn.Module, *, gamma: float) -> tuple[Tensor, float, int]:
    observation, _ = env.reset()
    done = False
    truncated = False

    log_probs: list[Tensor] = []
    values: list[Tensor] = []
    rewards: list[float] = []
    entropies: list[Tensor] = []

    while not done and not truncated:
        obs_tensor = normalize_observation(torch.tensor(observation, dtype=torch.float32)).unsqueeze(0)
        logits, value = policy_value_forward(model, obs_tensor, sample_noise=True)
        distribution = Categorical(logits=logits.squeeze(0))
        action = distribution.sample()
        observation, reward, done, truncated, _ = env.step(int(action.item()))
        log_probs.append(distribution.log_prob(action))
        entropies.append(distribution.entropy())
        values.append(value.squeeze(0))
        rewards.append(float(reward))

    returns = discounted_returns(rewards, gamma)
    values_tensor = torch.stack(values)
    advantages = returns - values_tensor.detach()

    policy_loss = -(torch.stack(log_probs) * advantages).sum()
    value_loss = 0.5 * torch.nn.functional.mse_loss(values_tensor, returns, reduction="sum")
    entropy_loss = -0.01 * torch.stack(entropies).sum()
    loss = policy_loss + value_loss + entropy_loss + 1e-4 * temperature_regularizer(model)
    return loss, float(sum(rewards)), len(rewards)


@torch.no_grad()
def evaluate_policy(
    model: nn.Module,
    *,
    seed: int,
    max_steps: int = 500,
) -> tuple[float, int, list[tuple[float, float, float, float, float, float]]]:
    env = gym.make("Acrobot-v1")
    observation, _ = env.reset(seed=seed)
    states = [tuple(float(value) for value in observation)]
    episode_return = 0.0
    steps = 0

    while steps < max_steps:
        obs_tensor = normalize_observation(torch.tensor(observation, dtype=torch.float32)).unsqueeze(0)
        logits, _ = policy_value_forward(model, obs_tensor, sample_noise=False)
        action = int(logits.squeeze(0).argmax().item())
        observation, reward, done, truncated, _ = env.step(action)
        episode_return += float(reward)
        steps += 1
        states.append(tuple(float(value) for value in observation))
        if done or truncated:
            break

    env.close()
    return episode_return, steps, states


def run_single_model_seed(
    model_name: str,
    seed: int,
    *,
    episodes: int,
    eval_interval: int,
    gamma: float,
    input_dim: int,
    action_dim: int,
    output_dir: Path,
) -> dict[str, object]:
    model_output_dir = output_dir / model_name / f"seed_{seed}"
    model_output_dir.mkdir(parents=True, exist_ok=True)

    env = gym.make("Acrobot-v1")
    model = make_model(model_name, input_dim=input_dim, action_dim=action_dim, seed=seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-3)
    recent_returns: deque[float] = deque(maxlen=20)

    train_returns: list[float] = []
    eval_returns: list[float] = []
    eval_steps: list[int] = []
    mutation_events: list[dict[str, int]] = []

    if isinstance(model, TDGNActorCritic) and model.allow_growth:
        save_graph_snapshot(
            model.policy_graph.debug_structure(),
            model_output_dir / "graph_episode_000.png",
            title=f"{model_name} seed {seed}: episode 0 graph",
        )

    initial_eval_return, initial_eval_length, initial_states = evaluate_policy(model, seed=seed + 1000)
    eval_returns.append(initial_eval_return)
    eval_steps.append(0)
    save_acrobot_evaluation_snapshot(
        model_output_dir / "eval_episode_000.png",
        states=initial_states,
        title=f"{model_name} seed {seed} episode 0",
        episode_return=initial_eval_return,
        episode_length=initial_eval_length,
        structure=model.policy_graph.debug_structure()
        if isinstance(model, TDGNActorCritic) and model.allow_growth
        else None,
    )

    print(f"model={model_name} seed={seed} initial_summary={model_summary(model)}")

    for episode in range(1, episodes + 1):
        loss, episode_return, episode_length = run_training_episode(env, model, gamma=gamma)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        recent_returns.append(episode_return)
        recent_mean_return = sum(recent_returns) / len(recent_returns)

        mutations = {"pruned_edges": 0, "created_nodes": 0, "added_edges": 0}
        if isinstance(model, TDGNActorCritic):
            mutations = model.step_topology(episode - 1, recent_mean_return)
        mutation_events.append(mutations)
        train_returns.append(episode_return)

        if episode % 10 == 0 or any(mutations.values()):
            print(
                "model="
                f"{model_name} "
                f"seed={seed} "
                f"episode={episode:03d} "
                f"return={episode_return:.1f} "
                f"len={episode_length} "
                f"avg20={recent_mean_return:.1f} "
                f"mutations={mutations}"
            )

        if episode % eval_interval == 0:
            eval_return, eval_length, eval_states = evaluate_policy(model, seed=seed + 1000 + episode)
            eval_returns.append(eval_return)
            eval_steps.append(episode)
            save_acrobot_evaluation_snapshot(
                model_output_dir / f"eval_episode_{episode:03d}.png",
                states=eval_states,
                title=f"{model_name} seed {seed} episode {episode}",
                episode_return=eval_return,
                episode_length=eval_length,
                structure=model.policy_graph.debug_structure()
                if isinstance(model, TDGNActorCritic) and model.allow_growth
                else None,
            )
            if isinstance(model, TDGNActorCritic) and model.allow_growth:
                save_graph_snapshot(
                    model.policy_graph.debug_structure(),
                    model_output_dir / f"graph_episode_{episode:03d}.png",
                    title=f"{model_name} seed {seed}: episode {episode} graph",
                )
            print(
                "model="
                f"{model_name} "
                f"seed={seed} "
                f"evaluation={episode:03d} "
                f"return={eval_return:.1f} "
                f"len={eval_length}"
            )

    env.close()

    final_summary = model_summary(model)
    mutation_totals = {
        key: int(sum(event[key] for event in mutation_events))
        for key in ["pruned_edges", "created_nodes", "added_edges"]
    }
    size_metrics = tdgn_size_metrics(model)
    result = {
        "seed": seed,
        "train_returns": train_returns,
        "eval_returns": eval_returns,
        "eval_steps": eval_steps,
        "summary": final_summary,
        "parameter_count": parameter_count(model),
        "mutation_totals": mutation_totals,
        "size_metrics": size_metrics,
        "final_eval_return": eval_returns[-1],
        "artifact_dir": str(model_output_dir),
        "representative_eval_image": str(model_output_dir / f"eval_episode_{eval_steps[-1]:03d}.png"),
        "representative_graph_image": str(model_output_dir / f"graph_episode_{eval_steps[-1]:03d}.png")
        if isinstance(model, TDGNActorCritic) and model.allow_growth
        else None,
    }
    with open(model_output_dir / "results.json", "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    return result


def aggregate_sequences(sequences: list[list[float]]) -> tuple[list[float], list[float]]:
    length = min(len(sequence) for sequence in sequences)
    means: list[float] = []
    stds: list[float] = []
    for index in range(length):
        values = torch.tensor([sequence[index] for sequence in sequences], dtype=torch.float32)
        means.append(float(values.mean().item()))
        stds.append(float(values.std(unbiased=False).item()))
    return means, stds


def save_mean_std_plot(
    output_path: Path,
    *,
    x_values: list[int],
    means: dict[str, list[float]],
    stds: dict[str, list[float]],
    title: str,
    ylabel: str,
) -> None:
    import matplotlib.pyplot as plt

    output_path.parent.mkdir(parents=True, exist_ok=True)
    palette = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b"]

    fig, ax = plt.subplots(figsize=(11, 6))
    fig.patch.set_facecolor("#faf7f2")
    for index, (label, mean_values) in enumerate(means.items()):
        color = palette[index % len(palette)]
        std_values = stds[label]
        xs = x_values[: len(mean_values)]
        ax.plot(xs, mean_values, label=label, linewidth=2.2, color=color)
        lower = [m - s for m, s in zip(mean_values, std_values)]
        upper = [m + s for m, s in zip(mean_values, std_values)]
        ax.fill_between(xs, lower, upper, color=color, alpha=0.18)
    ax.set_title(title)
    ax.set_xlabel("Episode")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def build_report(output_dir: Path, experiment_results: dict[str, object]) -> None:
    aggregate = experiment_results["aggregate"]
    model_names = experiment_results["model_names"]
    seeds = experiment_results["seeds"]
    leaderboard = experiment_results["leaderboard"]

    cards = []
    for model_name in model_names:
        per_seed = experiment_results["per_model"][model_name]
        rows = []
        for seed_result in per_seed["seeds"]:
            eval_image = Path(seed_result["representative_eval_image"]).relative_to(output_dir)
            graph_image = (
                Path(seed_result["representative_graph_image"]).relative_to(output_dir)
                if seed_result["representative_graph_image"]
                else None
            )
            rows.append(
                f"""
                <div class="seed-card">
                  <div class="seed-title">Seed {seed_result['seed']} | final eval {seed_result['final_eval_return']:.1f}</div>
                  <img src="{eval_image.as_posix()}" alt="{model_name} seed {seed_result['seed']} eval">
                  {f'<img src="{graph_image.as_posix()}" alt="{model_name} seed {seed_result["seed"]} graph">' if graph_image else ''}
                </div>
                """
            )

        summary = per_seed["aggregate_summary"]
        cards.append(
            f"""
            <section class="model-section">
              <h2>{model_name}</h2>
              <p>Mean final eval: {summary['mean_final_eval']:.1f} | Std: {summary['std_final_eval']:.1f} | Seeds: {len(seeds)}</p>
              <div class="seed-grid">
                {''.join(rows)}
              </div>
            </section>
            """
        )

    best_high = {
        "mean_final_eval": max(row["mean_final_eval"] for row in leaderboard.values()),
    }
    best_low = {
        "mean_params": min(row["mean_params"] for row in leaderboard.values()),
        "mean_total_hidden_nodes": min(row["mean_total_hidden_nodes"] for row in leaderboard.values()),
        "mean_total_edges": min(row["mean_total_edges"] for row in leaderboard.values()),
    }
    best_mutation_high = {
        "mean_created_nodes": max(row["mean_created_nodes"] for row in leaderboard.values()),
    }

    def badge(value: float, target: float, *, higher_is_better: bool) -> str:
        is_best = abs(value - target) < 1e-6
        if not is_best:
            return ""
        label = "Best" if higher_is_better else "Smallest"
        return f' <span class="badge">{label}</span>'

    leaderboard_rows = []
    for model_name in model_names:
        row = leaderboard[model_name]
        leaderboard_rows.append(
            f"""
            <tr>
              <td>{model_name}</td>
              <td>{row['mean_final_eval']:.1f} +- {row['std_final_eval']:.1f}{badge(row['mean_final_eval'], best_high['mean_final_eval'], higher_is_better=True)}</td>
              <td>{row['mean_params']:.0f}{badge(row['mean_params'], best_low['mean_params'], higher_is_better=False)}</td>
              <td>{row['mean_total_hidden_nodes']:.1f}{badge(row['mean_total_hidden_nodes'], best_low['mean_total_hidden_nodes'], higher_is_better=False)}</td>
              <td>{row['mean_total_edges']:.1f}{badge(row['mean_total_edges'], best_low['mean_total_edges'], higher_is_better=False)}</td>
              <td>{row['mean_created_nodes']:.1f}{badge(row['mean_created_nodes'], best_mutation_high['mean_created_nodes'], higher_is_better=True)}</td>
              <td>{row['mean_added_edges']:.1f}</td>
              <td>{row['mean_pruned_edges']:.1f}</td>
            </tr>
            """
        )

    html = f"""
    <!doctype html>
    <html lang="en">
    <head>
      <meta charset="utf-8">
      <title>Acrobot TDGN Comparison</title>
      <style>
        body {{
          margin: 0;
          padding: 32px;
          font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
          background: #0a0a0a;
          color: #f4f4f4;
        }}
        h1, h2 {{
          margin: 0 0 12px 0;
        }}
        p {{
          color: #d0d0d0;
        }}
        .hero {{
          margin-bottom: 28px;
        }}
        .plot-grid {{
          display: grid;
          grid-template-columns: 1fr 1fr;
          gap: 20px;
          margin-bottom: 32px;
        }}
        .leaderboard {{
          margin-bottom: 36px;
        }}
        table {{
          width: 100%;
          border-collapse: collapse;
          background: #111;
          border: 1px solid #222;
          border-radius: 12px;
          overflow: hidden;
        }}
        th, td {{
          padding: 12px 14px;
          border-bottom: 1px solid #1f1f1f;
          text-align: left;
          vertical-align: top;
        }}
        th {{
          color: #f6d365;
          background: #121212;
          font-size: 13px;
        }}
        td {{
          color: #f0f0f0;
          font-size: 14px;
        }}
        .badge {{
          display: inline-block;
          margin-left: 6px;
          padding: 2px 6px;
          border-radius: 999px;
          background: #1d4ed8;
          color: #fff;
          font-size: 11px;
        }}
        .plot-grid img, .seed-card img {{
          width: 100%;
          border-radius: 10px;
          border: 1px solid #222;
          background: #111;
        }}
        .model-section {{
          margin-bottom: 36px;
          padding-top: 12px;
          border-top: 1px solid #1f1f1f;
        }}
        .seed-grid {{
          display: grid;
          grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
          gap: 18px;
        }}
        .seed-card {{
          background: #111;
          border: 1px solid #222;
          border-radius: 12px;
          padding: 14px;
        }}
        .seed-title {{
          margin-bottom: 10px;
          font-size: 14px;
          color: #f6d365;
        }}
        .meta {{
          margin-top: 8px;
          font-size: 13px;
          color: #a9a9a9;
        }}
      </style>
    </head>
    <body>
      <section class="hero">
        <h1>Acrobot TDGN Comparison</h1>
        <p>Models: {", ".join(model_names)} | Seeds: {", ".join(str(seed) for seed in seeds)} | Episodes per seed: {experiment_results['episodes']}</p>
        <div class="meta">The top plots show mean performance across seeds with one standard deviation shading.</div>
      </section>
      <section class="plot-grid">
        <img src="aggregate/eval_return_mean_std.png" alt="Evaluation comparison">
        <img src="aggregate/train_return_mean_std.png" alt="Training comparison">
      </section>
      <section class="leaderboard">
        <h2>Leaderboard</h2>
        <p>Higher evaluation return is better. Lower parameter count and smaller final TDGN topology are better for efficiency.</p>
        <table>
          <thead>
            <tr>
              <th>Model</th>
              <th>Final Eval Mean +- Std</th>
              <th>Mean Params</th>
              <th>Mean Final Hidden Nodes</th>
              <th>Mean Final Edges</th>
              <th>Mean Created Nodes</th>
              <th>Mean Added Edges</th>
              <th>Mean Pruned Edges</th>
            </tr>
          </thead>
          <tbody>
            {''.join(leaderboard_rows)}
          </tbody>
        </table>
      </section>
      {''.join(cards)}
    </body>
    </html>
    """
    report_path = output_dir / "report.html"
    report_path.write_text(html, encoding="utf-8")


def run_experiment() -> None:
    args = parse_args()
    torch.manual_seed(args.seeds[0])

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    env = gym.make("Acrobot-v1")
    input_dim = int(env.observation_space.shape[0])
    action_dim = int(env.action_space.n)
    env.close()

    model_names = ["mlp_small", "mlp_large", "tdgn_fixed", "tdgn_growth"]
    gamma = 0.99

    experiment_results: dict[str, object] = {
        "episodes": args.episodes,
        "eval_interval": args.eval_interval,
        "seeds": args.seeds,
        "model_names": model_names,
        "per_model": {},
    }

    for model_name in model_names:
        seed_results = []
        for seed in args.seeds:
            seed_results.append(
                run_single_model_seed(
                    model_name,
                    seed,
                    episodes=args.episodes,
                    eval_interval=args.eval_interval,
                    gamma=gamma,
                    input_dim=input_dim,
                    action_dim=action_dim,
                    output_dir=output_dir,
                )
            )

        mean_final, std_final = aggregate_sequences([[result["final_eval_return"]] for result in seed_results])
        mean_params = sum(result["parameter_count"] for result in seed_results) / len(seed_results)
        mean_created_nodes = sum(result["mutation_totals"]["created_nodes"] for result in seed_results) / len(seed_results)
        mean_added_edges = sum(result["mutation_totals"]["added_edges"] for result in seed_results) / len(seed_results)
        mean_pruned_edges = sum(result["mutation_totals"]["pruned_edges"] for result in seed_results) / len(seed_results)
        tdgn_seed_sizes = [result["size_metrics"] for result in seed_results if result["size_metrics"] is not None]
        mean_total_hidden_nodes = (
            sum(metrics["total_hidden_nodes"] for metrics in tdgn_seed_sizes) / len(tdgn_seed_sizes)
            if tdgn_seed_sizes
            else 0.0
        )
        mean_total_edges = (
            sum(metrics["total_edges"] for metrics in tdgn_seed_sizes) / len(tdgn_seed_sizes)
            if tdgn_seed_sizes
            else 0.0
        )
        experiment_results["per_model"][model_name] = {
            "seeds": seed_results,
            "aggregate_summary": {
                "mean_final_eval": mean_final[0],
                "std_final_eval": std_final[0],
                "mean_params": mean_params,
                "mean_total_hidden_nodes": mean_total_hidden_nodes,
                "mean_total_edges": mean_total_edges,
                "mean_created_nodes": mean_created_nodes,
                "mean_added_edges": mean_added_edges,
                "mean_pruned_edges": mean_pruned_edges,
            },
        }

    eval_steps = [0] + list(range(args.eval_interval, args.episodes + 1, args.eval_interval))
    eval_means: dict[str, list[float]] = {}
    eval_stds: dict[str, list[float]] = {}
    train_means: dict[str, list[float]] = {}
    train_stds: dict[str, list[float]] = {}

    for model_name in model_names:
        per_seed = experiment_results["per_model"][model_name]["seeds"]
        eval_sequences = [result["eval_returns"] for result in per_seed]
        train_sequences = [result["train_returns"] for result in per_seed]
        eval_mean, eval_std = aggregate_sequences(eval_sequences)
        train_mean, train_std = aggregate_sequences(train_sequences)
        eval_means[model_name] = eval_mean
        eval_stds[model_name] = eval_std
        train_means[model_name] = train_mean
        train_stds[model_name] = train_std

    aggregate_dir = output_dir / "aggregate"
    aggregate_dir.mkdir(parents=True, exist_ok=True)
    save_mean_std_plot(
        aggregate_dir / "eval_return_mean_std.png",
        x_values=eval_steps,
        means=eval_means,
        stds=eval_stds,
        title="Acrobot evaluation return across seeds",
        ylabel="Evaluation return",
    )
    save_mean_std_plot(
        aggregate_dir / "train_return_mean_std.png",
        x_values=list(range(1, args.episodes + 1)),
        means=train_means,
        stds=train_stds,
        title="Acrobot training return across seeds",
        ylabel="Training return",
    )

    save_comparison_plot(
        aggregate_dir / "eval_return_mean_only.png",
        x_values=eval_steps,
        series=eval_means,
        title="Acrobot evaluation return mean only",
        ylabel="Evaluation return",
    )

    experiment_results["aggregate"] = {
        "eval_means": eval_means,
        "eval_stds": eval_stds,
        "train_means": train_means,
        "train_stds": train_stds,
    }
    experiment_results["leaderboard"] = {
        model_name: experiment_results["per_model"][model_name]["aggregate_summary"]
        for model_name in model_names
    }

    with open(output_dir / "results_summary.json", "w", encoding="utf-8") as handle:
        json.dump(experiment_results, handle, indent=2)

    build_report(output_dir, experiment_results)
    print("artifacts_dir", str(output_dir))


if __name__ == "__main__":
    run_experiment()
