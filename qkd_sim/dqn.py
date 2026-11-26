"""Minimal NumPy DQN: replay buffer, target network, and epsilon-greedy actions."""

from collections import deque

import numpy as np


class DQNAgent:
    def __init__(self, state_size: int, action_count: int, settings: dict, seed: int):
        self.state_size = state_size
        self.action_count = action_count
        self.settings = settings
        self.rng = np.random.default_rng(seed)
        hidden = settings["hidden_units"]
        self.weights = self._initialize_network(state_size, hidden, action_count)
        self.target_weights = self._copy_weights(self.weights)
        self.replay = deque(maxlen=settings["replay_capacity"])
        self.environment_steps = 0
        self.gradient_steps = 0

    def _initialize_network(self, input_size: int, hidden: int, output_size: int):
        scale1 = np.sqrt(2.0 / input_size)
        scale2 = np.sqrt(2.0 / hidden)
        return [
            self.rng.normal(0.0, scale1, (input_size, hidden)),
            np.zeros(hidden),
            self.rng.normal(0.0, scale2, (hidden, output_size)),
            np.zeros(output_size),
        ]

    @staticmethod
    def _copy_weights(weights):
        return [weight.copy() for weight in weights]

    @staticmethod
    def _forward(states: np.ndarray, weights):
        first = states @ weights[0] + weights[1]
        hidden = np.maximum(first, 0.0)
        values = hidden @ weights[2] + weights[3]
        return first, hidden, values

    @property
    def epsilon(self) -> float:
        fraction = min(
            1.0,
            self.environment_steps / self.settings["epsilon_decay_steps"],
        )
        return self.settings["epsilon_start"] + fraction * (
            self.settings["epsilon_end"] - self.settings["epsilon_start"]
        )

    def select_action(self, observation: np.ndarray, explore: bool = True) -> int:
        if explore:
            self.environment_steps += 1
            if self.rng.random() < self.epsilon:
                return int(self.rng.integers(self.action_count))
        _, _, values = self._forward(observation[None, :], self.weights)
        return int(np.argmax(values[0]))

    def remember(self, state, action, reward, next_state, done) -> None:
        self.replay.append(
            (
                state.astype(np.float32),
                int(action),
                float(reward),
                next_state.astype(np.float32),
                bool(done),
            )
        )

    def train_step(self) -> None:
        if (
            len(self.replay) < self.settings["warmup_steps"]
            or len(self.replay) < self.settings["batch_size"]
        ):
            return

        indexes = self.rng.choice(
            len(self.replay), size=self.settings["batch_size"], replace=False
        )
        transitions = [self.replay[index] for index in indexes]
        states = np.stack([item[0] for item in transitions])
        actions = np.array([item[1] for item in transitions])
        rewards = np.array([item[2] for item in transitions])
        next_states = np.stack([item[3] for item in transitions])
        dones = np.array([item[4] for item in transitions], dtype=float)

        _, _, next_values = self._forward(next_states, self.target_weights)
        targets = rewards + self.settings["gamma"] * (1.0 - dones) * np.max(
            next_values, axis=1
        )
        first, hidden, values = self._forward(states, self.weights)
        errors = values[np.arange(len(actions)), actions] - targets
        gradients_output = np.zeros_like(values)
        gradients_output[np.arange(len(actions)), actions] = np.clip(
            errors, -1.0, 1.0
        ) / len(actions)

        gradients = [None] * 4
        gradients[2] = hidden.T @ gradients_output
        gradients[3] = gradients_output.sum(axis=0)
        gradients_hidden = gradients_output @ self.weights[2].T
        gradients_hidden[first <= 0.0] = 0.0
        gradients[0] = states.T @ gradients_hidden
        gradients[1] = gradients_hidden.sum(axis=0)

        learning_rate = self.settings["learning_rate"]
        for index in range(len(self.weights)):
            self.weights[index] -= learning_rate * gradients[index]
        self.gradient_steps += 1
        if self.gradient_steps % self.settings["target_update_interval"] == 0:
            self.target_weights = self._copy_weights(self.weights)

    def save(self, path: str) -> None:
        np.savez(path, *self.weights)
