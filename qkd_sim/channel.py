"""Changing-channel environment with policy-independent random outcomes."""

from dataclasses import dataclass

import numpy as np

from qkd_sim.bb84 import BatchOutcome, simulate_bb84_batch


@dataclass(frozen=True)
class ChannelProfile:
    name: str
    transmission: float
    noise_qber: float
    transmission_drift: float
    noise_drift: float
    abrupt_transmission_change: list[float]
    abrupt_noise_change: list[float]


class ChannelEnvironment:
    """One reproducible episode; observations contain measured data only."""

    def __init__(self, config: dict, seed: int, attack: str = "none") -> None:
        simulation = config["simulation"]
        self.seed = seed
        self.attack = attack
        self.bits_per_batch = simulation["bits_per_batch"]
        self.episode_length = simulation["episode_length"]
        self.smoothing = simulation["estimate_smoothing"]
        self.switch_cost = simulation["channel_switch_cost"]
        self.reward_scale = simulation["reward_scale"]
        self.error_penalty = simulation["error_penalty"]
        self.evidence_reference_sifted_bits = simulation[
            "evidence_reference_sifted_bits"
        ]
        self.channels = [
            ChannelProfile(**channel) for channel in config["channels"]
        ]
        if len(self.channels) != simulation["channel_count"]:
            raise ValueError("channel_count must match the configured channels")
        if self.episode_length < len(self.channels):
            raise ValueError("episode_length must allow one calibration batch per channel")
        if attack not in (
            "none",
            "fixed",
            "intermittent",
            "targeted_fixed",
            "targeted_intermittent",
        ):
            raise ValueError(f"Unknown attack scenario: {attack}")

        scenario_rng = np.random.default_rng(seed)
        self.profiles = self._make_profiles(scenario_rng)
        self.attack_schedule = self._make_attack_schedule(config, scenario_rng)
        self.outcomes = self._make_outcomes(seed)
        self.step_index = 0
        self.previous_channel: int | None = None
        self.detection_estimates = np.full(
            len(self.channels), simulation["initial_detection_estimate"]
        )
        self.qber_estimates = np.full(
            len(self.channels), simulation["initial_qber_estimate"]
        )
        self.sifted_evidence = np.zeros(len(self.channels), dtype=np.int64)
        self.last_observed_step = np.full(len(self.channels), -1, dtype=int)

    def _make_profiles(self, rng: np.random.Generator) -> list[dict[str, np.ndarray]]:
        profiles = []
        time = np.arange(self.episode_length, dtype=float)
        for channel in self.channels:
            phase = rng.uniform(0.0, 2.0 * np.pi)
            period = max(8.0, self.episode_length * rng.uniform(0.7, 1.4))
            transmission = channel.transmission + channel.transmission_drift * np.sin(
                2.0 * np.pi * time / period + phase
            )
            noise = channel.noise_qber + channel.noise_drift * np.sin(
                2.0 * np.pi * time / (period * 1.17) + phase
            )

            if self.episode_length > 1:
                change_step = int(
                    rng.integers(
                        max(1, self.episode_length // 4),
                        max(2, 3 * self.episode_length // 4),
                    )
                )
                transmission_shift = rng.uniform(
                    *channel.abrupt_transmission_change
                )
                noise_shift = rng.uniform(*channel.abrupt_noise_change)
                transmission[change_step:] += transmission_shift
                noise[change_step:] += noise_shift

            profiles.append(
                {
                    "transmission": np.clip(transmission, 0.0001, 0.99),
                    "noise_qber": np.clip(noise, 0.0, 0.45),
                }
            )
        return profiles

    def _make_attack_schedule(
        self, config: dict, rng: np.random.Generator
    ) -> np.ndarray:
        base_schedule = np.zeros(self.episode_length, dtype=bool)
        targeted = self.attack.startswith("targeted_")
        scenario = self.attack.removeprefix("targeted_") if targeted else self.attack
        if scenario == "fixed":
            base_schedule[:] = True
        elif scenario == "intermittent":
            attacks = config["attacks"]
            period = attacks["intermittent_period"]
            duty_cycle = attacks["intermittent_duty_cycle"]
            if period <= 0 or not 0.0 <= duty_cycle <= 1.0:
                raise ValueError("Invalid intermittent attack period or duty cycle")
            phase = int(rng.integers(0, period))
            base_schedule = ((np.arange(self.episode_length) + phase) % period) < (
                period * duty_cycle
            )
        if scenario not in ("none", "fixed", "intermittent"):
            raise ValueError(f"Unknown attack scenario: {self.attack}")

        schedule = np.broadcast_to(
            base_schedule[:, None], (self.episode_length, len(self.channels))
        ).copy()
        if targeted:
            attacks = config["attacks"]
            target_indices = attacks.get("targeted_channel_indices", [])
            if not target_indices:
                raise ValueError(
                    "targeted_channel_indices must name at least one channel"
                )
            if any(
                not isinstance(index, int) or not 0 <= index < len(self.channels)
                for index in target_indices
            ):
                raise ValueError("A targeted channel index is out of range")
            schedule[:] = False
            schedule[:, target_indices] = base_schedule[:, None]
        return schedule

    def _make_outcomes(self, seed: int) -> list[list[BatchOutcome]]:
        rng = np.random.default_rng(np.random.SeedSequence([seed, 9137]))
        outcomes = []
        for step in range(self.episode_length):
            step_outcomes = []
            for channel_index in range(len(self.channels)):
                profile = self.profiles[channel_index]
                step_outcomes.append(
                    simulate_bb84_batch(
                        self.bits_per_batch,
                        float(profile["transmission"][step]),
                        float(profile["noise_qber"][step]),
                        rng,
                        bool(self.attack_schedule[step, channel_index]),
                    )
                )
            outcomes.append(step_outcomes)
        return outcomes

    def observation(self) -> np.ndarray:
        previous = np.zeros(len(self.channels), dtype=np.float32)
        if self.previous_channel is not None:
            previous[self.previous_channel] = 1.0
        evidence = np.minimum(
            1.0,
            self.sifted_evidence / self.evidence_reference_sifted_bits,
        ).astype(np.float32)
        age = np.ones(len(self.channels), dtype=np.float32)
        observed = self.last_observed_step >= 0
        if np.any(observed):
            steps_since_observation = (
                self.step_index - 1 - self.last_observed_step[observed]
            )
            age[observed] = np.clip(
                steps_since_observation / max(1, self.episode_length - 1),
                0.0,
                1.0,
            )
        return np.concatenate(
            (
                self.detection_estimates.astype(np.float32),
                self.qber_estimates.astype(np.float32),
                evidence,
                age,
                previous,
            )
        )

    @property
    def state_size(self) -> int:
        return len(self.channels) * 5

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict]:
        if not 0 <= action < len(self.channels):
            raise ValueError(f"Channel action {action} is out of range")
        if self.step_index >= self.episode_length:
            raise RuntimeError("Episode is already complete")

        outcome = self.outcomes[self.step_index][action]
        detection_rate = outcome.detection_rate
        batch_qber = outcome.qber
        weight = self.smoothing
        self.detection_estimates[action] = (
            (1.0 - weight) * self.detection_estimates[action]
            + weight * detection_rate
        )
        if outcome.sifted_bits:
            self.qber_estimates[action] = (
                (1.0 - weight) * self.qber_estimates[action]
                + weight * batch_qber
            )
        self.sifted_evidence[action] += outcome.sifted_bits
        self.last_observed_step[action] = self.step_index

        switched = (
            self.previous_channel is not None and action != self.previous_channel
        )
        reward = self.reward_scale * (
            outcome.sifted_bits / self.bits_per_batch
            - self.error_penalty * outcome.errors / self.bits_per_batch
        )
        if switched:
            reward -= self.switch_cost

        self.previous_channel = action
        self.step_index += 1
        info = {
            "sent_bits": outcome.sent_bits,
            "detected_bits": outcome.detected_bits,
            "sifted_bits": outcome.sifted_bits,
            "errors": outcome.errors,
            "detection_rate": detection_rate,
            "estimated_qber": batch_qber,
            "switched": switched,
        }
        return self.observation(), float(reward), self.step_index >= self.episode_length, info
