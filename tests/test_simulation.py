import json
import unittest
from pathlib import Path

import numpy as np

from qkd_sim.bb84 import simulate_bb84_batch
from qkd_sim.channel import ChannelEnvironment
from qkd_sim.experiment import relative_percentage_improvement, summarize
from qkd_sim.policies import GreedyPolicy, RoundRobinPolicy


CONFIG = json.loads(Path("config.json").read_text(encoding="utf-8"))


class BB84SimulationTests(unittest.TestCase):
    def test_batch_is_reproducible_and_counts_are_consistent(self):
        first = simulate_bb84_batch(
            2000, 0.8, 0.02, np.random.default_rng(42), eve_intercepts=True
        )
        second = simulate_bb84_batch(
            2000, 0.8, 0.02, np.random.default_rng(42), eve_intercepts=True
        )
        self.assertEqual(first, second)
        self.assertLessEqual(first.sifted_bits, first.detected_bits)
        self.assertLessEqual(first.errors, first.sifted_bits)

    def test_intercept_resend_induces_about_quarter_qber(self):
        ordinary = simulate_bb84_batch(
            50000, 1.0, 0.0, np.random.default_rng(12), eve_intercepts=False
        )
        attacked = simulate_bb84_batch(
            50000, 1.0, 0.0, np.random.default_rng(12), eve_intercepts=True
        )
        self.assertEqual(ordinary.errors, 0)
        self.assertAlmostEqual(attacked.qber, 0.25, delta=0.015)

    def test_same_seed_has_same_counterfactual_outcomes(self):
        first = ChannelEnvironment(CONFIG, seed=77, attack="intermittent")
        second = ChannelEnvironment(CONFIG, seed=77, attack="intermittent")
        self.assertEqual(first.outcomes, second.outcomes)
        self.assertEqual(first.attack_schedule.tolist(), second.attack_schedule.tolist())
        self.assertEqual(first.observation().shape, (first.state_size,))
        self.assertEqual(first.state_size, 5 * len(first.channels))

    def test_round_robin_cycles_through_channels(self):
        policy = RoundRobinPolicy(CONFIG["simulation"]["channel_count"])
        observation = np.zeros(CONFIG["simulation"]["channel_count"] * 4)
        actions = [
            policy.select_action(observation)
            for _ in range(CONFIG["simulation"]["channel_count"] + 1)
        ]
        self.assertEqual(actions, [0, 1, 2, 3, 0])

    def test_greedy_accounts_for_switch_cost(self):
        policy = GreedyPolicy(channel_count=2, error_penalty=4.0, switch_cost=0.5)
        observation = np.array(
            [0.8, 0.805, 0.02, 0.02, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0]
        )
        self.assertEqual(policy.select_action(observation), 0)

    def test_summary_has_across_run_standard_deviation(self):
        rows = [
            {
                "scenario": "none",
                "policy": "Greedy",
                "mean_sifted_bits_per_batch": value,
                "key_throughput_proxy_per_sent_bit": value / 100,
                "estimated_qber": 0.02,
                "detection_rate": 0.8,
                "switch_count": 1,
                "switch_rate": 0.1,
                "mean_reward": value,
            }
            for value in (5.0, 7.0)
        ]
        result = summarize(rows)[0]
        self.assertEqual(result["mean_sifted_bits_per_batch_mean"], 6.0)
        self.assertAlmostEqual(
            result["mean_sifted_bits_per_batch_std"], np.sqrt(2.0)
        )

    def test_relative_percentage_improvement_handles_positive_and_negative_baselines(self):
        self.assertAlmostEqual(
            relative_percentage_improvement(0.003, 0.002),
            50.0,
        )
        self.assertAlmostEqual(
            relative_percentage_improvement(-0.15, -0.50),
            70.0,
        )
        self.assertIsNone(relative_percentage_improvement(1.0, 0.0))


if __name__ == "__main__":
    unittest.main()
