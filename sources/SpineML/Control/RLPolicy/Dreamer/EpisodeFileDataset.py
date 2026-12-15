"""Behält alle gesammelten Lern-Episoden auf der Festplatte statt im Arbeitsspeicher."""

from pathlib import Path
import pickle
import re

from ..Shared.TrainingCheckpoint import atomic_write

from .EpisodeStorage import DiskEpisode, open_episode
from .EpisodeWindowSampling import episode_window, sample_window_positions, validate_episode


def _episode_file_name(name):
    return isinstance(name, str) and re.fullmatch(
        r"(?:episode_[0-9]{6,}\.pkl|rollout_[0-9a-f]{32}\.episode)", name,
    ) is not None


class EpisodeFileDataset:
    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        if any(self.directory.iterdir()):
            raise ValueError("Der Ordner für Weltmodell-Daten muss neu oder leer sein.")
        self.episodes = []
        self.transition_count = 0
        self._terminal_window_next = True
        self._next_episode_id = 1

    def __len__(self):
        return len(self.episodes)

    def add(self, episode):
        steps = validate_episode(episode)
        if isinstance(episode, DiskEpisode):
            # Der Worker hat die Beobachtungen bereits schrittweise geschrieben.
            # Hier wird nur die fertige Datei registriert, nicht erneut geladen oder kopiert.
            path = episode.path
            if (not _episode_file_name(path.name) or path.suffix != ".episode"
                    or not path.is_file() or path.is_symlink() or path.resolve().parent != self.directory):
                raise ValueError("Die fertige Lern-Episode muss im eigenen Datenordner liegen.")
            if any(entry["path"] == path for entry in self.episodes):
                raise ValueError("Die Lern-Episode wurde bereits im Dateidataset registriert.")
            self.episodes.append({"path": path, "steps": steps})
            self.transition_count += steps
            return

        # Kompatibilität für bisherige Episoden-Dictionaries und gespeicherte PKL-Dateien.
        while True:
            path = self.directory / f"episode_{self._next_episode_id:06d}.pkl"
            self._next_episode_id += 1
            if not path.exists() and not path.is_symlink():
                break

        def write(temporary):
            with temporary.open("wb") as stream:
                pickle.dump(episode, stream, protocol=pickle.HIGHEST_PROTOCOL)

        atomic_write(path, write)
        self.episodes.append({"path": path, "steps": steps})
        self.transition_count += steps

    def state_dict(self):
        """Speichert nur den bestätigten Dateiindex und den Zustand der Fensterauswahl."""
        return {
            "version": 1,
            "episodes": [
                {"file": entry["path"].name, "steps": entry["steps"],
                 "bytes": entry["path"].stat().st_size}
                for entry in self.episodes
            ],
            "terminal_window_next": self._terminal_window_next,
        }

    @classmethod
    def from_state(cls, directory, state):
        """Öffnet ausschließlich die Dateien des Checkpoints; spätere Dateien bleiben unbenutzt."""
        if not isinstance(state, dict) or state.get("version") != 1:
            raise ValueError("Unbekannter Dateiindex im Dreamer-Checkpoint.")
        if not isinstance(state.get("episodes"), list) or not isinstance(state.get("terminal_window_next"), bool):
            raise ValueError("Unvollständiger Dateiindex im Dreamer-Checkpoint.")
        dataset = object.__new__(cls)
        dataset.directory = Path(directory).resolve()
        if not dataset.directory.is_dir():
            raise ValueError("Der Ordner mit den gespeicherten Lern-Episoden fehlt.")
        dataset.episodes = []
        dataset.transition_count = 0
        dataset._terminal_window_next = state["terminal_window_next"]
        dataset._next_episode_id = 1
        seen = set()
        for entry in state["episodes"]:
            if not isinstance(entry, dict):
                raise ValueError("Ungültiger Episodeneintrag im Dreamer-Checkpoint.")
            name, steps, size = entry.get("file"), entry.get("steps"), entry.get("bytes")
            if (not _episode_file_name(name)
                    or name in seen or isinstance(steps, bool) or not isinstance(steps, int) or steps < 1
                    or isinstance(size, bool) or not isinstance(size, int) or size < 1):
                raise ValueError("Ungültiger Episodeneintrag im Dreamer-Checkpoint.")
            path = dataset.directory / name
            if (not path.is_file() or path.is_symlink() or path.resolve().parent != dataset.directory
                    or path.stat().st_size != size):
                raise ValueError(f"Gespeicherte Lern-Episode fehlt oder wurde verändert: {name}.")
            if path.suffix == ".episode" and validate_episode(open_episode(path)) != steps:
                raise ValueError("Eine gespeicherte Lern-Episode passt nicht zum Checkpoint-Dateiindex.")
            seen.add(name)
            dataset.episodes.append({"path": path, "steps": steps})
            dataset.transition_count += steps
        return dataset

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
                entry = self.episodes[episode_index]
                if entry["path"].suffix == ".episode":
                    # Der Vorlauf bleibt dateibasiert; erst einzelne Zugriffe lesen Beobachtungen.
                    loaded[episode_index] = open_episode(entry["path"])
                else:
                    # Nur alte, selbst gespeicherte PKL-Dateien benötigen noch die ganze Episode im RAM.
                    with entry["path"].open("rb") as stream:
                        loaded[episode_index] = pickle.load(stream)
                if validate_episode(loaded[episode_index]) != entry["steps"]:
                    raise ValueError("Eine gespeicherte Lern-Episode passt nicht zum Checkpoint-Dateiindex.")
            episode = loaded[episode_index]
            windows.append(episode_window(episode, start, stop))
        return windows

