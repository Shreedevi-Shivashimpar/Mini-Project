"""DQN training and seeded, held-out policy evaluation."""

import csv
from pathlib import Path

import numpy as np

from qkd_sim.channel import ChannelEnvironment
from qkd_sim.dqn import DQNAgent
from qkd_sim.policies import DQNPolicy, GreedyPolicy, RoundRobinPolicy


def _train_dqn(
    config: dict, agent_seed: int, environment_seed_start: int
) -> DQNAgent:
    simulation = config["simulation"]
    channel_count = simulation["channel_count"]
    state_size = channel_count * 5
    agent = DQNAgent(
        state_size,
        channel_count,
        config["dqn"],
        seed=agent_seed,
    )
    for episode in range(simulation["training_episodes"]):
        environment = ChannelEnvironment(
            config, environment_seed_start + episode, attack="none"
        )
        state = environment.observation()
        done = False
        while not done:
            if environment.step_index < channel_count:
                action = environment.step_index % channel_count
            else:
                action = agent.select_action(state, explore=True)
            next_state, reward, done, _ = environment.step(action)
            agent.remember(state, action, reward, next_state, done)
            agent.train_step()
            state = next_state
    return agent


def train_dqn(config: dict) -> DQNAgent:
    """Train one agent; retained as a convenient single-run entry point."""
    simulation = config["simulation"]
    agent_seed = simulation.get(
        "training_agent_seed_start", simulation["training_seed_start"]
    )
    return _train_dqn(config, agent_seed, simulation["training_seed_start"])


def train_dqns(config: dict) -> dict[int, DQNAgent]:
    """Train independent agents on separate seeded episode sequences."""
    simulation = config["simulation"]
    replicate_count = simulation.get("training_replicates", 1)
    agent_seed_start = simulation.get(
        "training_agent_seed_start", simulation["training_seed_start"]
    )
    episodes_per_agent = simulation["training_episodes"]
    agents = {}
    for replicate in range(replicate_count):
        agent_seed = agent_seed_start + replicate
        environment_seed_start = (
            simulation["training_seed_start"] + replicate * episodes_per_agent
        )
        agents[agent_seed] = _train_dqn(
            config, agent_seed, environment_seed_start
        )
    return agents


def evaluate(config: dict, agents: dict[int, DQNAgent]) -> list[dict]:
    simulation = config["simulation"]
    channel_count = simulation["channel_count"]
    scenarios = config["attacks"]["evaluation_scenarios"]
    rows = []

    for scenario in scenarios:
        for run in range(simulation["evaluation_runs"]):
            seed = simulation["evaluation_seed_start"] + run
            policy_specs = [
                (
                    "Greedy",
                    "",
                    GreedyPolicy(
                        channel_count,
                        simulation["error_penalty"],
                        simulation["channel_switch_cost"],
                        simulation["reward_scale"],
                    ),
                ),
                ("Round-Robin", "", RoundRobinPolicy(channel_count)),
            ]
            policy_specs.extend(
                ("DQN", agent_seed, DQNPolicy(agent))
                for agent_seed, agent in sorted(agents.items())
            )
            for policy_name, agent_seed, policy in policy_specs:
                environment = ChannelEnvironment(config, seed, attack=scenario)
                state = environment.observation()
                sent_bits = detected_bits = sifted_bits = errors = switches = 0
                selection_counts = np.zeros(channel_count, dtype=int)
                rewards = []
                done = False
                while not done:
                    if environment.step_index < channel_count:
                        action = environment.step_index % channel_count
                    else:
                        action = policy.select_action(state)
                        selection_counts[action] += 1
                    state, reward, done, info = environment.step(action)
                    sent_bits += info["sent_bits"]
                    detected_bits += info["detected_bits"]
                    sifted_bits += info["sifted_bits"]
                    errors += info["errors"]
                    switches += int(info["switched"])
                    rewards.append(reward)
                transitions = max(1, simulation["episode_length"] - 1)
                row = {
                    "scenario": scenario,
                    "policy": policy_name,
                    "training_seed": agent_seed,
                    "seed": seed,
                    "mean_sifted_bits_per_batch": sifted_bits
                    / simulation["episode_length"],
                    "key_throughput_proxy_per_sent_bit": sifted_bits / sent_bits,
                    "estimated_qber": errors / sifted_bits
                    if sifted_bits
                    else float("nan"),
                    "detection_rate": detected_bits / sent_bits,
                    "switch_count": switches,
                    "switch_rate": switches / transitions,
                    "mean_reward": float(np.mean(rewards)),
                }
                decision_count = max(1, simulation["episode_length"] - channel_count)
                for channel_index in range(channel_count):
                    row[f"post_calibration_count_channel_{channel_index}"] = int(
                        selection_counts[channel_index]
                    )
                    row[f"post_calibration_rate_channel_{channel_index}"] = (
                        selection_counts[channel_index] / decision_count
                    )
                rows.append(row)
    return rows


def summarize(rows: list[dict]) -> list[dict]:
    return _summarize(rows, include_training_seed=False)


def summarize_by_training_seed(rows: list[dict]) -> list[dict]:
    """Summarize each DQN training replicate over held-out episodes."""
    return _summarize(rows, include_training_seed=True)


def summarize_channel_selections(rows: list[dict], config: dict) -> list[dict]:
    """Summarize post-calibration channel choices for each trained agent."""
    channel_count = config["simulation"]["channel_count"]
    channels = config["channels"]
    targets = set(config["attacks"].get("targeted_channel_indices", []))
    groups = {}
    for row in rows:
        training_seed = row.get("training_seed", "") or "baseline"
        groups.setdefault(
            (row["scenario"], row["policy"], training_seed), []
        ).append(row)

    selection_rows = []
    for (scenario, policy, training_seed), group in groups.items():
        for channel_index in range(channel_count):
            key = f"post_calibration_rate_channel_{channel_index}"
            values = np.asarray([row[key] for row in group], dtype=float)
            selection_rows.append(
                {
                    "scenario": scenario,
                    "policy": policy,
                    "training_seed": training_seed,
                    "channel_index": channel_index,
                    "channel_name": channels[channel_index]["name"],
                    "targeted_by_eve": bool(
                        scenario.startswith("targeted_")
                        and channel_index in targets
                    ),
                    "evaluation_runs": len(group),
                    "post_calibration_selection_rate_mean": float(np.mean(values)),
                    "post_calibration_selection_rate_std": float(
                        np.std(values, ddof=1) if len(values) > 1 else 0.0
                    ),
                }
            )
    return selection_rows


def targeted_channel_selection_report(rows: list[dict]) -> list[dict]:
    """Combine agent-level selection rates for targeted Eve channels."""
    targets = [row for row in rows if row["targeted_by_eve"]]
    groups = {}
    for row in targets:
        groups.setdefault((row["scenario"], row["policy"]), []).append(row)
    report = []
    for (scenario, policy), group in groups.items():
        rates = np.asarray(
            [row["post_calibration_selection_rate_mean"] for row in group],
            dtype=float,
        )
        variation = (
            float(np.std(rates, ddof=1))
            if policy == "DQN" and len(rates) > 1
            else float(
                np.mean(
                    [
                        row["post_calibration_selection_rate_std"]
                        for row in group
                    ]
                )
            )
        )
        report.append(
            {
                "scenario": scenario,
                "policy": policy,
                "target_channel": ", ".join(
                    dict.fromkeys(row["channel_name"] for row in group)
                ),
                "training_agents": len(
                    {row["training_seed"] for row in group if row["policy"] == "DQN"}
                )
                if policy == "DQN"
                else 0,
                "variation_source": (
                    "training_agent_seeds" if policy == "DQN" else "evaluation_seeds"
                ),
                "target_selection_rate_mean": float(np.mean(rates)),
                "target_selection_rate_std": variation,
            }
        )
    return report


def relative_percentage_improvement(dqn_value: float, baseline_value: float) -> float | None:
    """Return (DQN - baseline) as a percentage of the baseline magnitude."""
    if baseline_value == 0:
        return None
    return ((dqn_value - baseline_value) / abs(baseline_value)) * 100.0


def paired_comparison(rows: list[dict], config: dict) -> list[dict]:
    """Compare DQN with each baseline on matched evaluation scenarios.

    Bootstrap resampling is crossed: DQN training seeds and evaluation seeds
    are sampled independently, while each DQN/baseline pair stays matched on
    its evaluation seed.
    """
    analysis = config.get("analysis", {})
    bootstrap_replicates = analysis.get("bootstrap_replicates", 2000)
    if bootstrap_replicates < 1:
        raise ValueError("bootstrap_replicates must be positive")
    rng = np.random.default_rng(analysis.get("bootstrap_seed", 9000))
    metrics = [
        "key_throughput_proxy_per_sent_bit",
        "estimated_qber",
        "switch_rate",
        "mean_reward",
    ]
    scenarios = list(dict.fromkeys(row["scenario"] for row in rows))
    report = []

    for scenario in scenarios:
        scenario_rows = [row for row in rows if row["scenario"] == scenario]
        evaluation_seeds = sorted(
            {row["seed"] for row in scenario_rows if row["policy"] == "DQN"}
        )
        training_seeds = sorted(
            {
                row["training_seed"]
                for row in scenario_rows
                if row["policy"] == "DQN"
            }
        )
        if not training_seeds or not evaluation_seeds:
            continue

        dqn_lookup = {
            (row["training_seed"], row["seed"]): row
            for row in scenario_rows
            if row["policy"] == "DQN"
        }
        for baseline in ("Greedy", "Round-Robin"):
            baseline_lookup = {
                row["seed"]: row
                for row in scenario_rows
                if row["policy"] == baseline
            }
            for metric in metrics:
                paired_deltas = np.asarray(
                    [
                        [
                            dqn_lookup[(agent_seed, evaluation_seed)][metric]
                            - baseline_lookup[evaluation_seed][metric]
                            for evaluation_seed in evaluation_seeds
                        ]
                        for agent_seed in training_seeds
                    ],
                    dtype=float,
                )
                agent_draws = rng.integers(
                    0,
                    len(training_seeds),
                    size=(bootstrap_replicates, len(training_seeds)),
                )
                evaluation_draws = rng.integers(
                    0,
                    len(evaluation_seeds),
                    size=(bootstrap_replicates, len(evaluation_seeds)),
                )
                bootstrap_values = paired_deltas[
                    agent_draws[:, :, None], evaluation_draws[:, None, :]
                ].mean(axis=(1, 2))
                lower, upper = np.quantile(bootstrap_values, [0.025, 0.975])
                report.append(
                    {
                        "scenario": scenario,
                        "comparison": f"DQN - {baseline}",
                        "metric": metric,
                        "training_agents": len(training_seeds),
                        "evaluation_seeds": len(evaluation_seeds),
                        "mean_paired_delta": float(np.mean(paired_deltas)),
                        "bootstrap_ci95_low": float(lower),
                        "bootstrap_ci95_high": float(upper),
                        "bootstrap_replicates": bootstrap_replicates,
                        "resampling_unit": "training_seed_and_matched_evaluation_seed",
                    }
                )
    return report


def _summarize(rows: list[dict], include_training_seed: bool) -> list[dict]:
    metric_names = [
        "mean_sifted_bits_per_batch",
        "key_throughput_proxy_per_sent_bit",
        "estimated_qber",
        "detection_rate",
        "switch_count",
        "switch_rate",
        "mean_reward",
    ]
    groups = {}
    for row in rows:
        training_seed = row.get("training_seed", "") or "baseline"
        key = (row["scenario"], row["policy"])
        if include_training_seed:
            key += (training_seed,)
        groups.setdefault(key, []).append(row)

    summary = []
    for key, group in groups.items():
        scenario, policy = key[:2]
        result = {
            "scenario": scenario,
            "policy": policy,
            "training_seed": key[2] if include_training_seed else "",
            "evaluation_runs": len(group),
        }
        for metric in metric_names:
            values = np.asarray([row[metric] for row in group], dtype=float)
            result[f"{metric}_mean"] = float(np.nanmean(values))
            result[f"{metric}_std"] = float(np.nanstd(values, ddof=1))
        summary.append(result)
    return summary


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError("Cannot write an empty results table")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
