"""Hält Episoden bzw. Dateiverweise und liefert Lernfenster mit unverfälschtem Vorlauf.

Dreamer legt hier nur die Verweise auf seine Prüfdateien ab; deren große
Beobachtungsarrays bleiben auf Festplatte. Ältere RAM-Episoden werden weiterhin
unterstützt.
"""

from collections import deque
from numbers import Integral

from .EpisodeWindowSampling import episode_window, sample_window_positions, validate_episode


def positive_integer(name, value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} muss eine positive ganze Zahl sein.")
    return int(value)


class EpisodeReplayBuffer:
    def __init__(self, max_episodes=8, max_transitions=10_000):
        self.max_episodes = positive_integer("replay_episodes", max_episodes)
        self.max_transitions = positive_integer("replay_transitions", max_transitions)
        self.episodes = deque()
        self.transition_count = 0
        self._terminal_window_next = True

    def __len__(self):
        return len(self.episodes)

    def add(self, episode):
        steps = validate_episode(episode)
        self.episodes.append(episode)
        self.transition_count += steps
        # Eine zu große einzelne Episode bleibt vollständig statt abgeschnitten.
        while len(self.episodes) > 1 and (
            len(self.episodes) > self.max_episodes or self.transition_count > self.max_transitions
        ):
            oldest = self.episodes.popleft()
            self.transition_count -= len(oldest["actions"])

    def sample_sequences(self, batch_size, sequence_length, rng):
        if not self.episodes:
            raise ValueError("Der Sequenzspeicher enthält noch keine vollständige Episode.")
        lengths = []
        for episode in self.episodes:
            lengths.append(len(episode["actions"]))
        positions, self._terminal_window_next = sample_window_positions(
            lengths, batch_size, sequence_length, rng, self._terminal_window_next,
        )
        windows = []
        for episode_index, start, stop in positions:
            windows.append(episode_window(self.episodes[episode_index], start, stop))
        return windows
