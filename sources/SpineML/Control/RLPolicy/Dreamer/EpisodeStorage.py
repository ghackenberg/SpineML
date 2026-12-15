"""Schreibt Beobachtungen einzeln auf Festplatte und liest sie bei Bedarf zurück.

Diese Dateien enthalten eigene Pickle-Daten und dürfen nur aus vertrauenswürdigen
Trainingsläufen geöffnet werden. Im RAM bleiben lediglich Übergangsskalare,
Dateipositionen und höchstens zwei gelesene Beobachtungen je Episode.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
import math
from numbers import Integral
import operator
import os
from pathlib import Path
import pickle
import struct
import tempfile
from uuid import uuid4
import zlib

from .EpisodeWindowSampling import validate_episode


_HEADER = b"SPINEEP1"
_TRAILER = struct.Struct("<Q8s")
_RECORD = struct.Struct("<Q")
_END = b"SPINEEND"
_MAX_FOOTER_BYTES = 128 * 1024 * 1024
_RESERVED_FIELDS = frozenset(("observations", "actions", "rewards", "terminals", "truncations"))


def _equal(left, right):
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return left.keys() == right.keys() and all(_equal(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(_equal(a, b) for a, b in zip(left, right))
    result = left == right
    return bool(result.all()) if hasattr(result, "all") else bool(result)


class EpisodeWriter:
    """Übernimmt jeweils nur eine Beobachtung und veröffentlicht erst fertige Episoden."""

    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / f"rollout_{uuid4().hex}.episode"
        descriptor, name = tempfile.mkstemp(prefix=".rollout-", suffix=".partial", dir=self.directory)
        self._temporary = Path(name)
        self._stream = os.fdopen(descriptor, "w+b")
        self._stream.write(_HEADER)
        self._offsets = []
        self._fields = {name: [] for name in ("actions", "rewards", "terminals", "truncations")}
        self._started = False
        self._finished = False

    def _require_open(self):
        if self._stream is None or self._finished:
            raise RuntimeError("Dieser Episodenschreiber ist bereits geschlossen.")

    def _observation(self, observation):
        # Kompression ist verlustfrei; große Null-/Auffüllbereiche belegen so kaum Platte.
        payload = zlib.compress(pickle.dumps(observation, protocol=pickle.HIGHEST_PROTOCOL), level=1)
        offset = self._stream.tell()
        self._stream.write(_RECORD.pack(len(payload)))
        self._stream.write(payload)
        self._offsets.append(offset)

    def start(self, observation):
        self._require_open()
        if self._started:
            raise RuntimeError("Die erste Beobachtung wurde bereits geschrieben.")
        self._observation(observation)
        self._started = True

    def append(self, action, reward, terminated, truncated, observation):
        self._require_open()
        if not self._started:
            raise RuntimeError("Zuerst muss die Anfangsbeobachtung geschrieben werden.")
        if self._fields["terminals"] and (self._fields["terminals"][-1] or self._fields["truncations"][-1]):
            raise ValueError("Nach dem Episodenende darf kein Übergang folgen.")
        if isinstance(action, bool) or not isinstance(action, Integral) or action < 0:
            raise ValueError("Ein Aktionsindex muss eine nichtnegative ganze Zahl sein.")
        reward = float(reward)
        if not math.isfinite(reward):
            raise ValueError("Belohnungen müssen endlich sein.")
        if not isinstance(terminated, bool) or not isinstance(truncated, bool):
            raise ValueError("Episodenendmarkierungen müssen boolesch sein.")
        self._observation(observation)
        self._fields["actions"].append(int(action))
        self._fields["rewards"].append(reward)
        self._fields["terminals"].append(terminated)
        self._fields["truncations"].append(truncated)

    def finish(self, metadata):
        self._require_open()
        if not isinstance(metadata, Mapping) or _RESERVED_FIELDS.intersection(metadata):
            raise ValueError("Episodenmetadaten dürfen die gespeicherten Übergänge nicht ersetzen.")
        fields = dict(metadata)
        fields.update(self._fields)
        steps = validate_episode({**fields, "observations": self._offsets})
        if ("terminated" in fields and bool(fields["terminated"]) != fields["terminals"][-1]
                or "truncated" in fields and bool(fields["truncated"]) != fields["truncations"][-1]):
            raise ValueError("Episodenmetadaten und letzter Übergang widersprechen sich.")
        footer_position = self._stream.tell()
        pickle.dump({"version": 1, "steps": steps, "offsets": self._offsets, "fields": fields},
                    self._stream, protocol=pickle.HIGHEST_PROTOCOL)
        self._stream.write(_TRAILER.pack(footer_position, _END))
        self._stream.flush()
        os.fsync(self._stream.fileno())
        self._stream.close()
        self._stream = None
        # Ein Hardlink veröffentlicht atomar und überschreibt niemals eine bestehende Datei.
        os.link(self._temporary, self.path)
        self._temporary.unlink()
        self._finished = True
        self._offsets = []
        self._fields = {}
        return self.path

    def abort(self):
        """Entfernt nur die eigene unvollständige Hilfsdatei, niemals fertige Episoden."""
        if self._stream is not None:
            self._stream.close()
            self._stream = None
        self._temporary.unlink(missing_ok=True)

    close = abort

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class _ObservationReader:
    def __init__(self, path, offsets, footer_position):
        self.path = path
        self.offsets = offsets
        self.footer_position = footer_position
        self.cache = OrderedDict()

    def read(self, index):
        if index in self.cache:
            self.cache.move_to_end(index)
            return self.cache[index]
        offset = self.offsets[index]
        end = self.offsets[index + 1] if index + 1 < len(self.offsets) else self.footer_position
        try:
            with self.path.open("rb") as stream:
                stream.seek(offset)
                header = stream.read(_RECORD.size)
                if len(header) != _RECORD.size:
                    raise ValueError("Unvollständige Beobachtung in der Episodendatei.")
                size, = _RECORD.unpack(header)
                if size != end - offset - _RECORD.size or size < 1:
                    raise ValueError("Ungültige Beobachtungsgröße in der Episodendatei.")
                payload = stream.read(size)
                if len(payload) != size:
                    raise ValueError("Unvollständige Beobachtung in der Episodendatei.")
            value = pickle.loads(zlib.decompress(payload))
        except (OSError, EOFError, pickle.UnpicklingError, zlib.error, struct.error) as error:
            raise ValueError(f"Beobachtung {index} konnte nicht gelesen werden: {self.path.name}.") from error
        self.cache[index] = value
        if len(self.cache) > 2:
            self.cache.popitem(last=False)
        return value


class ObservationSequence(Sequence):
    """Ein Fenster bleibt ein Dateiverweis; erst ein einzelner Index lädt seine Beobachtung.

    Gelesene Beobachtungen dürfen nicht verändert werden: benachbarte Fenster
    teilen einen kleinen Lesecache. Der Trainingscode behandelt sie nur lesend.
    """

    def __init__(self, reader, indices=None):
        self._reader = reader
        self._indices = range(len(reader.offsets)) if indices is None else indices

    def __len__(self):
        return len(self._indices)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return ObservationSequence(self._reader, self._indices[index])
        return self._reader.read(self._indices[operator.index(index)])

    def __eq__(self, other):
        if not isinstance(other, Sequence) or len(self) != len(other):
            return False
        return all(_equal(left, right) for left, right in zip(self, other))


class DiskEpisode(Mapping):
    """Metadaten und kleine Übergangsspalten im RAM, große Beobachtungen auf Festplatte."""

    def __init__(self, path, fields, observations):
        self.path = path
        self._fields = fields
        self._observations = observations

    def __getitem__(self, name):
        return self._observations if name == "observations" else self._fields[name]

    def __len__(self):
        return len(self._fields) + 1

    def __iter__(self):
        yield from self._fields
        yield "observations"


def is_disk_episode(episode):
    return isinstance(episode, DiskEpisode)


def open_episode(path):
    """Öffnet eine vollständige eigene Episodendatei, ohne Beobachtungsarrays zu laden."""
    path = Path(path).resolve()
    if path.suffix != ".episode" or not path.is_file():
        raise ValueError(f"Keine vollständige Episodendatei: {path.name}.")
    size = path.stat().st_size
    if size < len(_HEADER) + _TRAILER.size:
        raise ValueError("Die Episodendatei ist unvollständig.")
    try:
        with path.open("rb") as stream:
            if stream.read(len(_HEADER)) != _HEADER:
                raise ValueError("Unbekanntes Episodendateiformat.")
            stream.seek(-_TRAILER.size, os.SEEK_END)
            footer_position, magic = _TRAILER.unpack(stream.read(_TRAILER.size))
            footer_size = size - _TRAILER.size - footer_position
            if magic != _END or footer_position < len(_HEADER) or not 1 <= footer_size <= _MAX_FOOTER_BYTES:
                raise ValueError("Die Episodendatei enthält keinen gültigen Abschluss.")
            stream.seek(footer_position)
            footer = pickle.loads(stream.read(footer_size))
    except (OSError, EOFError, pickle.UnpicklingError, struct.error) as error:
        raise ValueError(f"Die Episodendatei konnte nicht geöffnet werden: {path.name}.") from error
    if not isinstance(footer, dict) or footer.get("version") != 1:
        raise ValueError("Unbekannte Episodendateiversion.")
    steps, offsets, fields = (footer.get(name) for name in ("steps", "offsets", "fields"))
    if (isinstance(steps, bool) or not isinstance(steps, int) or steps < 1
            or not isinstance(offsets, (list, tuple)) or len(offsets) != steps + 1
            or not isinstance(fields, dict) or "observations" in fields):
        raise ValueError("Ungültiger Episodenindex.")
    previous = len(_HEADER) - 1
    for offset in offsets:
        if isinstance(offset, bool) or not isinstance(offset, int) or not previous < offset < footer_position - _RECORD.size:
            raise ValueError("Ungültige Beobachtungsposition im Episodenindex.")
        previous = offset
    if offsets[0] != len(_HEADER):
        raise ValueError("Die erste Beobachtung fehlt in der Episodendatei.")
    reader = _ObservationReader(path, tuple(offsets), footer_position)
    episode = DiskEpisode(path, fields, ObservationSequence(reader))
    try:
        if validate_episode(episode) != steps:
            raise ValueError("Episodenindex und Übergänge stimmen nicht überein.")
    except (KeyError, TypeError, IndexError) as error:
        raise ValueError("Ungültige Übergangsspalten in der Episodendatei.") from error
    if ("terminated" in fields and bool(fields["terminated"]) != fields["terminals"][-1]
            or "truncated" in fields and bool(fields["truncated"]) != fields["truncations"][-1]):
        raise ValueError("Episodenmetadaten und letzter Übergang widersprechen sich.")
    return episode
