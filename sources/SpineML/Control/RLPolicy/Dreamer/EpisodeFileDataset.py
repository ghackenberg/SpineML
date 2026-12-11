"""Behält alle gesammelten Lern-Episoden auf der Festplatte statt im Arbeitsspeicher."""

from pathlib import Path
import pickle

from .EpisodeWindowSampling import episode_window, sample_window_positions, validate_episode


class EpisodeFileDataset:
    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        if any(self.directory.iterdir()):
            raise ValueError("Der Ordner für Weltmodell-Daten muss neu oder leer sein.")
        self.episodes = []
        self.transition_count = 0
        self._terminal_window_next = True

    def __len__(self):
        return len(self.episodes)

    def add(self, episode):
        steps = validate_episode(episode)
        path = self.directory / f"episode_{len(self.episodes) + 1:06d}.pkl"
        with path.open("xb") as stream:
            pickle.dump(episode, stream, protocol=pickle.HIGHEST_PROTOCOL)
        self.episodes.append({"path": path, "steps": steps})
        self.transition_count += steps

    def sample_sequences(self, batch_size, sequence_length, rng):
        if not self.episodes:
            raise ValueError("Die Weltmodell-Daten enthalten noch keine vollständige Lern-Episode.")
        lengths = []
        for entry in self.episodes:
            lengths.append(entry["steps"])
        positions, self._terminal_window_next = sample_window_positions(
            lengths, batch_size, sequence_length, rng, self._terminal_window_next,
        )
        windows = []
        loaded = {}
        for episode_index, start, stop in positions:
            if episode_index not in loaded:
                # Nur selbst gespeicherte Pickle-Dateien öffnen.
                entry = self.episodes[episode_index]
                with entry["path"].open("rb") as stream:
                    loaded[episode_index] = pickle.load(stream)
            episode = loaded[episode_index]
            windows.append(episode_window(episode, start, stop))
        return windows

