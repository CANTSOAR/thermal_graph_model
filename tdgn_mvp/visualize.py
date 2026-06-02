from __future__ import annotations

import math
import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
from matplotlib.axes import Axes
from matplotlib.patches import Circle, Rectangle


NODE_COLORS = {
    "input": "#1f77b4",
    "input_clone": "#6baed6",
    "hidden": "#f28e2b",
    "output": "#2ca02c",
}


def save_graph_snapshot(
    structure: dict[str, list[dict[str, object]]],
    output_path: str | Path,
    *,
    title: str = "",
) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12, 7))
    _draw_graph_snapshot(ax, structure, title=title)
    fig.patch.set_facecolor("#050505")

    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_cartpole_evaluation_snapshot(
    output_path: str | Path,
    *,
    states: list[tuple[float, float, float, float]],
    structure: dict[str, list[dict[str, object]]],
    title: str,
    episode_return: float,
    episode_length: int,
) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(16, 8), facecolor="#050505")
    grid = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 1.8], height_ratios=[1, 0.08])

    frame_axes = [fig.add_subplot(grid[0, index]) for index in range(3)]
    graph_ax = fig.add_subplot(grid[0, 3])
    footer_ax = fig.add_subplot(grid[1, :])

    sampled_states = _sample_frames(states, target_count=3)
    for ax, state, label in zip(frame_axes, sampled_states, ["start", "mid", "end"]):
        _draw_cartpole_state(ax, state, label=label)
        ax.set_title(label, color="#ffffff", fontsize=11)

    _draw_graph_snapshot(graph_ax, structure, title="Associated graph")

    footer_ax.set_facecolor("#050505")
    footer_ax.axis("off")
    footer_ax.text(
        0.01,
        0.5,
        f"{title} | return={episode_return:.1f} | episode_length={episode_length}",
        color="#ffffff",
        fontsize=13,
        va="center",
        ha="left",
    )

    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_acrobot_evaluation_snapshot(
    output_path: str | Path,
    *,
    states: list[tuple[float, float, float, float, float, float]],
    title: str,
    episode_return: float,
    episode_length: int,
    structure: dict[str, list[dict[str, object]]] | None = None,
) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(16, 8), facecolor="#050505")
    has_graph = structure is not None
    if has_graph:
        grid = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 1.8], height_ratios=[1, 0.08])
        graph_ax = fig.add_subplot(grid[0, 3])
    else:
        grid = fig.add_gridspec(2, 3, height_ratios=[1, 0.08])
        graph_ax = None

    frame_axes = [fig.add_subplot(grid[0, index]) for index in range(3)]
    footer_ax = fig.add_subplot(grid[1, :])

    sampled_states = _sample_frames(states, target_count=3)
    for ax, state, label in zip(frame_axes, sampled_states, ["start", "mid", "end"]):
        _draw_acrobot_state(ax, state)
        ax.set_title(label, color="#ffffff", fontsize=11)

    if graph_ax is not None:
        _draw_graph_snapshot(graph_ax, structure, title="Associated graph")

    footer_ax.set_facecolor("#050505")
    footer_ax.axis("off")
    footer_ax.text(
        0.01,
        0.5,
        f"{title} | return={episode_return:.1f} | episode_length={episode_length}",
        color="#ffffff",
        fontsize=13,
        va="center",
        ha="left",
    )

    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_cartpole_mp4(
    output_path: str | Path,
    *,
    states: list[tuple[float, float, float, float]],
    title: str,
    fps: int = 20,
    max_frames: int = 180,
) -> None:
    if not states:
        return
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required to export MP4 files")

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    sampled_states = _downsample_sequence(states, max_frames=max_frames)

    with tempfile.TemporaryDirectory(prefix="tdgn_cartpole_frames_") as tmpdir:
        tmpdir_path = Path(tmpdir)
        for index, state in enumerate(sampled_states):
            fig, ax = plt.subplots(figsize=(6, 4), facecolor="#050505")
            _draw_cartpole_state(ax, state, label="")
            ax.set_title(title, color="#ffffff", fontsize=12)
            fig.tight_layout()
            frame_path = tmpdir_path / f"frame_{index:04d}.png"
            fig.savefig(frame_path, dpi=150, bbox_inches="tight")
            plt.close(fig)

        command = [
            "ffmpeg",
            "-y",
            "-framerate",
            str(fps),
            "-i",
            str(tmpdir_path / "frame_%04d.png"),
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2,format=yuv420p",
            "-vcodec",
            "libx264",
            str(output),
        ]
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"ffmpeg failed to create {output}: {result.stderr}")


def _draw_graph_snapshot(ax: Axes, structure: dict[str, list[dict[str, object]]], *, title: str) -> None:
    nodes = structure["nodes"]
    edges = structure["edges"]
    positions = _layout_nodes(nodes)

    edge_temperatures = [float(edge["temperature_ema"]) for edge in edges] or [0.0]
    max_temp = max(edge_temperatures)
    temp_norm = mcolors.Normalize(vmin=0.0, vmax=max(1e-6, max_temp))
    cmap = plt.cm.coolwarm

    ax.set_facecolor("#050505")

    for edge in edges:
        src_x, src_y = positions[str(edge["src"])]
        dst_x, dst_y = positions[str(edge["dst"])]
        temperature = float(edge["temperature_ema"])
        weight = float(edge["weight_ema"])
        color = cmap(temp_norm(temperature))
        width = 1.0 + 4.0 * min(abs(weight), 1.0)
        alpha = 0.35 + 0.45 * min(temperature / max(max_temp, 1e-6), 1.0)
        ax.plot(
            [src_x, dst_x],
            [src_y, dst_y],
            color=color,
            linewidth=width,
            alpha=alpha,
            solid_capstyle="round",
            zorder=1,
        )
        mid_x = (src_x + dst_x) * 0.5
        mid_y = (src_y + dst_y) * 0.5
        ax.text(
            mid_x,
            mid_y,
            f"{weight:.2f}",
            color="#ffffff",
            fontsize=7,
            ha="center",
            va="center",
            bbox={
                "boxstyle": "round,pad=0.18",
                "facecolor": (0.02, 0.02, 0.02, 0.75),
                "edgecolor": "none",
            },
            zorder=2,
        )

    for node in nodes:
        x, y = positions[str(node["node_id"])]
        kind = str(node["kind"])
        color = NODE_COLORS.get(kind, "#7f7f7f")
        ax.scatter(
            x,
            y,
            s=380 if kind == "hidden" else 460,
            c=color,
            edgecolors="#f5f5f5",
            linewidths=1.0,
            zorder=3,
        )
        ax.text(
            x,
            y,
            str(node["node_id"]),
            ha="center",
            va="center",
            fontsize=8,
            color="#ffffff",
            zorder=4,
        )

    ax.set_title(title or "TDGN Graph Snapshot", fontsize=14, color="#ffffff")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    if edges:
        sm = plt.cm.ScalarMappable(norm=temp_norm, cmap=cmap)
        sm.set_array([])
        cbar = ax.figure.colorbar(sm, ax=ax, fraction=0.03, pad=0.02)
        cbar.set_label("Edge temperature EMA", rotation=90, color="#ffffff")
        cbar.ax.yaxis.set_tick_params(color="#ffffff")
        plt.setp(cbar.ax.get_yticklabels(), color="#ffffff")
        cbar.outline.set_edgecolor("#ffffff")


def save_training_plot(
    output_path: str | Path,
    *,
    rewards: list[float],
    hidden_nodes: list[int],
    edge_counts: list[int],
) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    steps = list(range(1, len(rewards) + 1))
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    fig.patch.set_facecolor("#faf7f2")

    axes[0].plot(steps, rewards, color="#1f77b4", linewidth=1.8)
    axes[0].set_ylabel("Reward")
    axes[0].set_title("Training Reward")
    axes[0].grid(alpha=0.25)

    axes[1].plot(steps, hidden_nodes, color="#f28e2b", linewidth=1.8, label="Hidden nodes")
    axes[1].plot(steps, edge_counts, color="#2ca02c", linewidth=1.8, label="Edges")
    axes[1].set_ylabel("Count")
    axes[1].set_xlabel("Training step")
    axes[1].set_title("Graph Growth")
    axes[1].grid(alpha=0.25)
    axes[1].legend(frameon=False)

    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_comparison_plot(
    output_path: str | Path,
    *,
    x_values: list[int],
    series: dict[str, list[float]],
    title: str,
    ylabel: str,
) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(11, 6))
    fig.patch.set_facecolor("#faf7f2")

    palette = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b"]
    for index, (label, values) in enumerate(series.items()):
        color = palette[index % len(palette)]
        ax.plot(x_values[: len(values)], values, label=label, linewidth=2.0, color=color)

    ax.set_title(title)
    ax.set_xlabel("Episode")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _sample_frames(frames: list, target_count: int) -> list:
    if not frames:
        return []
    if len(frames) <= target_count:
        return frames
    indices = [round(index * (len(frames) - 1) / (target_count - 1)) for index in range(target_count)]
    return [frames[index] for index in indices]


def _downsample_sequence(frames: list, *, max_frames: int) -> list:
    if len(frames) <= max_frames:
        return frames
    indices = [round(index * (len(frames) - 1) / (max_frames - 1)) for index in range(max_frames)]
    return [frames[index] for index in indices]


def _draw_cartpole_state(ax: Axes, state: tuple[float, float, float, float], *, label: str) -> None:
    x_position, _, pole_angle, _ = state
    ax.set_facecolor("#050505")
    ax.set_xlim(-2.6, 2.6)
    ax.set_ylim(-0.6, 1.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    track_y = -0.1
    cart_y = 0.05
    cart_width = 0.55
    cart_height = 0.18
    pole_length = 0.9
    pole_width = 0.06

    ax.plot([-2.5, 2.5], [track_y, track_y], color="#8f8f8f", linewidth=2.0, alpha=0.8)

    cart = Rectangle(
        (x_position - cart_width / 2, cart_y - cart_height / 2),
        cart_width,
        cart_height,
        facecolor="#c9c9c9",
        edgecolor="#ffffff",
        linewidth=1.2,
    )
    ax.add_patch(cart)

    wheel_radius = 0.05
    ax.add_patch(Circle((x_position - 0.17, track_y), wheel_radius, facecolor="#f28e2b", edgecolor="none"))
    ax.add_patch(Circle((x_position + 0.17, track_y), wheel_radius, facecolor="#f28e2b", edgecolor="none"))

    pivot_x = x_position
    pivot_y = cart_y + cart_height / 2
    pole_end_x = pivot_x + pole_length * math.sin(pole_angle)
    pole_end_y = pivot_y + pole_length * math.cos(pole_angle)
    ax.plot(
        [pivot_x, pole_end_x],
        [pivot_y, pole_end_y],
        color="#ff5a5f",
        linewidth=6.0,
        solid_capstyle="round",
    )
    ax.add_patch(Circle((pivot_x, pivot_y), 0.04, facecolor="#4e79a7", edgecolor="#ffffff", linewidth=0.8))


def _draw_acrobot_state(ax: Axes, state: tuple[float, float, float, float, float, float]) -> None:
    cos_theta1, sin_theta1, cos_theta2, sin_theta2, _, _ = state
    theta1 = math.atan2(sin_theta1, cos_theta1)
    theta2 = math.atan2(sin_theta2, cos_theta2)

    ax.set_facecolor("#050505")
    ax.set_xlim(-2.2, 2.2)
    ax.set_ylim(-2.2, 2.2)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    link_length = 1.0
    base_x, base_y = 0.0, 1.4
    joint1_x = base_x + link_length * math.sin(theta1)
    joint1_y = base_y - link_length * math.cos(theta1)
    joint2_x = joint1_x + link_length * math.sin(theta1 + theta2)
    joint2_y = joint1_y - link_length * math.cos(theta1 + theta2)

    ax.plot([-1.0, 1.0], [base_y, base_y], color="#8f8f8f", linewidth=2.0, alpha=0.8)
    ax.plot([base_x, joint1_x], [base_y, joint1_y], color="#7fb3ff", linewidth=6.0, solid_capstyle="round")
    ax.plot([joint1_x, joint2_x], [joint1_y, joint2_y], color="#ff5a5f", linewidth=6.0, solid_capstyle="round")
    ax.add_patch(Circle((base_x, base_y), 0.05, facecolor="#d9d9d9", edgecolor="#ffffff", linewidth=0.8))
    ax.add_patch(Circle((joint1_x, joint1_y), 0.05, facecolor="#d9d9d9", edgecolor="#ffffff", linewidth=0.8))
    ax.add_patch(Circle((joint2_x, joint2_y), 0.06, facecolor="#f28e2b", edgecolor="#ffffff", linewidth=0.8))


def _layout_nodes(nodes: list[dict[str, object]]) -> dict[str, tuple[float, float]]:
    depth_groups: dict[int, list[dict[str, object]]] = {}
    for node in nodes:
        depth_groups.setdefault(int(node["depth"]), []).append(node)

    sorted_depths = sorted(depth_groups)
    max_depth = max(sorted_depths) if sorted_depths else 1
    positions: dict[str, tuple[float, float]] = {}

    for depth in sorted_depths:
        group = sorted(depth_groups[depth], key=lambda item: str(item["node_id"]))
        group_size = len(group)
        if group_size == 1:
            ys = [0.5]
        else:
            ys = [index / (group_size - 1) for index in range(group_size)]

        x = depth / max_depth if max_depth else 0.0
        for node, y in zip(group, ys):
            positions[str(node["node_id"])] = (x, y)

    return positions
