"""Readable channel-selection policies used for training and comparison."""

import numpy as np


class GreedyPolicy:
    """Choose the estimated best channel under the shared reward model."""

    def __init__(
        self,
        channel_count: int,
        error_penalty: float,
        switch_cost: float,
        reward_scale: float = 100.0,
    ) -> None:
        self.channel_count = channel_count
        self.reward_scale = reward_scale
        self.error_penalty = error_penalty
        self.switch_cost = switch_cost

    def select_action(self, observation: np.ndarray) -> int:
        detection = observation[: self.channel_count]
        qber = observation[self.channel_count : 2 * self.channel_count]
        scores = (
            0.5
            * self.reward_scale
            * detection
            * (1.0 - self.error_penalty * qber)
        )
        previous = observation[4 * self.channel_count : 5 * self.channel_count]
        if np.any(previous):
            scores = scores - (previous < 0.5) * self.switch_cost
        return int(np.argmax(scores))


class RoundRobinPolicy:
    def __init__(self, channel_count: int) -> None:
        self.channel_count = channel_count
        self.next_action = 0

    def select_action(self, observation: np.ndarray) -> int:
        del observation
        action = self.next_action
        self.next_action = (self.next_action + 1) % self.channel_count
        return action


class DQNPolicy:
    def __init__(self, agent) -> None:
        self.agent = agent

    def select_action(self, observation: np.ndarray) -> int:
        return self.agent.select_action(observation, explore=False)
