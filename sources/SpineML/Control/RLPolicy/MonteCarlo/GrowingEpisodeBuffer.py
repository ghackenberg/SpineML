"""Mitwachsender Tianshou-Sammelpuffer für vollständige Episoden einer Lernphase."""

import numpy as np
from tianshou.data import VectorReplayBuffer
from tianshou.data.batch import create_value


class GrowingVectorReplayBuffer(VectorReplayBuffer):
    def __init__(self, buffer_num: int):
        # Klein anfangen; die Kapazität ist keine Grenze für die Episodenlänge.
        super().__init__(2 * buffer_num, buffer_num, ignore_obs_next=True)

    def hasnull(self) -> bool:
        """Prüft dieselben belegten Einträge wie Tianshou, ohne den ganzen Puffer zu kopieren."""
        indices = self.sample_indices(0)
        # Tianshous Batch.hasnull() kopiert verschachtelte Arrays. Kleine Blöcke
        # begrenzen diese temporären Kopien; keine Datenprüfung wird abgeschaltet.
        # Das ist weder die Lern-Minibatchgröße noch ein Episoden-/Pufferlimit.
        for start in range(0, len(indices), 16):
            if self[indices[start:start + 16]].hasnull():
                return True
        return False

    def add(self, batch, buffer_ids=None):
        if buffer_ids is None:
            worker_ids = range(self.buffer_num)
        else:
            worker_ids = buffer_ids
        # Vor dem Erreichen des Ringpufferendes wachsen: keine Einträge überschreiben
        # und auch die Startposition einer neuen Episode nicht auf 0 zurücksetzen.
        for worker_id in worker_ids:
            buffer = self.buffers[worker_id]
            if len(buffer) + 1 >= buffer.maxsize:
                self._grow()
                break
        return super().add(batch, buffer_ids=buffer_ids)

    def _grow(self):
        size_per_worker = self.buffers[0].maxsize * 2
        new_size = size_per_worker * self.buffer_num
        new_offsets = np.arange(self.buffer_num) * size_per_worker

        # Erst kopieren, dann umstellen; bei fehlendem RAM bleibt der alte Puffer erhalten.
        try:
            expanded = create_value(self._meta, new_size, stack=False)
            for old_offset, new_offset, buffer in zip(
                self._offset, new_offsets, self.buffers, strict=True,
            ):
                expanded[new_offset:new_offset + len(buffer)] = self._meta[
                    old_offset:old_offset + len(buffer)
                ]
            new_indices = np.arange(new_size)
            child_indices = []
            for buffer in self.buffers:
                child_indices.append(np.arange(size_per_worker))
            extended_offsets = np.append(new_offsets, new_size)
            last_indices = self.last_index + new_offsets - self._offset
        except MemoryError as error:
            raise MemoryError(
                "Der Episodenpuffer benötigt mehr RAM. Weniger Worker oder weniger "
                "Episoden pro Lernphase verwenden; es wurden keine Einträge überschrieben."
            ) from error

        # Tianshou verwaltet zusammenhängende Teilpuffer mit globalen Zeilenpositionen.
        self.last_index = last_indices
        self.maxsize = new_size
        self._indices = new_indices
        self._offset = new_offsets
        self._extend_offset = extended_offsets
        for buffer, indices in zip(self.buffers, child_indices, strict=True):
            buffer.maxsize = size_per_worker
            buffer._indices = indices
        self._meta = expanded
        self._set_batch_for_children()
