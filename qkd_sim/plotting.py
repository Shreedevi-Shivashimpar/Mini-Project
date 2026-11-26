"""CSV-independent plotting helpers for policy comparison."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_summary(summary: list[dict], output_path: Path) -> None:
    scenarios = list(dict.fromkeys(row["scenario"] for row in summary))
    scenario_labels = {
        "none": "No Eve",
        "fixed": "Fixed Eve\n(all channels)",
        "intermittent": "Intermittent Eve\n(all channels)",
        "targeted_fixed": "Fixed Eve\n(targeted)",
        "targeted_intermittent": "Intermittent Eve\n(targeted)",
    }
    display_labels = [scenario_labels.get(scenario, scenario) for scenario in scenarios]
    policies = list(dict.fromkeys(row["policy"] for row in summary))
    metrics = [
        (
            "key_throughput_proxy_per_sent_bit",
            "Key-throughput proxy (sifted bits / sent bit)",
        ),
        ("estimated_qber", "Estimated QBER (fraction)"),
        ("switch_rate", "Channel switches / action transition"),
        ("mean_reward", "Mean reward (points / batch)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    x = np.arange(len(scenarios))
    width = 0.8 / len(policies)
    for axis, (metric, label) in zip(axes.flat, metrics):
        for policy_index, policy in enumerate(policies):
            matches = {
                row["scenario"]: row
                for row in summary
                if row["policy"] == policy
            }
            means = [
                matches[scenario][f"{metric}_mean"] for scenario in scenarios
            ]
            deviations = [
                matches[scenario][f"{metric}_std"] for scenario in scenarios
            ]
            offset = (policy_index - (len(policies) - 1) / 2) * width
            axis.bar(
                x + offset,
                means,
                width,
                yerr=deviations,
                capsize=3,
                label=policy,
            )
        axis.set_ylabel(label)
        axis.set_xticks(x, display_labels, fontsize=9)
        axis.grid(axis="y", alpha=0.25)
    axes[0, 0].set_title("Policy performance by scenario (mean ± 1 SD)")
    legend_handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        legend_handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.965),
        ncol=len(policies),
    )
    fig.suptitle("Changing multi-channel BB84 simulation", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
