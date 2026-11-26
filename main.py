"""Train, evaluate, and plot the multi-channel BB84 policy experiment."""

import argparse
import json
from pathlib import Path

from qkd_sim.experiment import (
    evaluate,
    paired_comparison,
    relative_percentage_improvement,
    summarize,
    summarize_by_training_seed,
    summarize_channel_selections,
    targeted_channel_selection_report,
    train_dqns,
    write_csv,
)
from qkd_sim.plotting import plot_summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    with args.config.open(encoding="utf-8") as config_file:
        config = json.load(config_file)
    agents = train_dqns(config)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for agent_seed, agent in agents.items():
        agent.save(str(args.output_dir / f"dqn_model_seed_{agent_seed}.npz"))
    rows = evaluate(config, agents)
    summary = summarize(rows)
    training_summary = summarize_by_training_seed(rows)
    selection_summary = summarize_channel_selections(rows, config)
    targeted_selection = targeted_channel_selection_report(selection_summary)
    paired_summary = paired_comparison(rows, config)
    write_csv(args.output_dir / "results_by_run.csv", rows)
    write_csv(args.output_dir / "summary.csv", summary)
    write_csv(
        args.output_dir / "summary_by_training_seed.csv", training_summary
    )
    write_csv(
        args.output_dir / "channel_selection_summary.csv", selection_summary
    )
    write_csv(
        args.output_dir / "targeted_channel_selection.csv", targeted_selection
    )
    write_csv(args.output_dir / "paired_comparison.csv", paired_summary)
    plot_summary(summary, args.output_dir / "policy_comparison.png")

    print(
        f"Completed {len(rows)} policy episodes using "
        f"{len(agents)} independently trained DQN agents."
    )
    print(f"Results: {args.output_dir.resolve()}")
    print("Summary (mean ± standard deviation across seeds):")
    for row in summary:
        print(
            f"  {row['scenario']:12s} {row['policy']:12s} "
            f"throughput={row['key_throughput_proxy_per_sent_bit_mean']:.4f} "
            f"QBER={row['estimated_qber_mean']:.4f} "
            f"switches={row['switch_count_mean']:.2f} "
            f"reward={row['mean_reward_mean']:.2f}"
        )
    print("DQN relative improvement over other strategies:")
    summary_by_scenario = {}
    for row in summary:
        summary_by_scenario.setdefault(row["scenario"], {})[row["policy"]] = row
    for scenario, policy_rows in summary_by_scenario.items():
        dqn_row = policy_rows["DQN"]
        for baseline in ("Greedy", "Round-Robin"):
            baseline_row = policy_rows[baseline]
            throughput_gain = relative_percentage_improvement(
                dqn_row["key_throughput_proxy_per_sent_bit_mean"],
                baseline_row["key_throughput_proxy_per_sent_bit_mean"],
            )
            reward_gain = relative_percentage_improvement(
                dqn_row["mean_reward_mean"],
                baseline_row["mean_reward_mean"],
            )
            throughput_text = (
                f"{throughput_gain:+.2f}%"
                if throughput_gain is not None
                else "N/A"
            )
            reward_text = (
                f"{reward_gain:+.2f}%"
                if reward_gain is not None
                else "N/A"
            )
            print(
                f"  {scenario:24s} vs {baseline:12s} "
                f"throughput {throughput_text}, reward {reward_text}"
            )
    print("Target-channel selection after calibration:")
    for row in targeted_selection:
        print(
            f"  {row['scenario']:24s} {row['policy']:12s} "
            f"{row['target_channel']}: "
            f"{row['target_selection_rate_mean']:.3f} "
            f"± {row['target_selection_rate_std']:.3f}"
        )
    print("Overall performance (average across scenarios):")
    overall_by_policy = {}
    for policy in ("DQN", "Greedy", "Round-Robin"):
        policy_rows = [row for row in summary if row["policy"] == policy]
        overall_by_policy[policy] = {
            metric: sum(row[f"{metric}_mean"] for row in policy_rows)
            / len(policy_rows)
            for metric in (
                "key_throughput_proxy_per_sent_bit",
                "mean_reward",
            )
        }
    for baseline in ("Greedy", "Round-Robin"):
        throughput_gain = relative_percentage_improvement(
            overall_by_policy["DQN"]["key_throughput_proxy_per_sent_bit"],
            overall_by_policy[baseline]["key_throughput_proxy_per_sent_bit"],
        )
        reward_gain = relative_percentage_improvement(
            overall_by_policy["DQN"]["mean_reward"],
            overall_by_policy[baseline]["mean_reward"],
        )
        throughput_text = (
            f"{throughput_gain:+.2f}%"
            if throughput_gain is not None
            else "N/A"
        )
        reward_text = (
            f"{reward_gain:+.2f}%"
            if reward_gain is not None
            else "N/A"
        )
        print(
            f"  DQN vs {baseline:12s} "
            f"throughput {throughput_text}, reward {reward_text}"
        )
    best_policy = max(
        overall_by_policy,
        key=lambda policy: overall_by_policy[policy]["mean_reward"],
    )
    runner_up = sorted(
        overall_by_policy,
        key=lambda policy: overall_by_policy[policy]["mean_reward"],
        reverse=True,
    )[1]
    best_vs_runner_up = relative_percentage_improvement(
        overall_by_policy[best_policy]["mean_reward"],
        overall_by_policy[runner_up]["mean_reward"],
    )
    best_gain_text = (
        f"{best_vs_runner_up:+.2f}%"
        if best_vs_runner_up is not None
        else "N/A"
    )
    print(
        f"  Overall best by mean reward: {best_policy} "
        f"({best_gain_text} vs {runner_up})"
    )


if __name__ == "__main__":
    main()
