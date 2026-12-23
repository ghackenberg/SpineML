"""Atomare Trainingssicherungen und wiederherstellbare Zufallszustände."""

from __future__ import annotations

import os
from pathlib import Path
import random
import tempfile


def atomic_write(path, writer):
    """Ersetzt die letzte Sicherung erst, wenn die neue Datei vollständig geschrieben ist."""
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.stem}-", suffix=path.suffix or ".tmp", dir=path.parent,
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        # Die Hilfsdatei behält die Endung der Zieldatei, z. B. .pt.
        writer(temporary)
        # Unter Windows muss der Handle für fsync() auch Schreibzugriff besitzen.
        with temporary.open("r+b") as stream:
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        # Nur die von diesem Aufruf erzeugte Hilfsdatei entfernen.
        temporary.unlink(missing_ok=True)


def capture_random_state():
    """Sichert die Positionen der Zufallsfolgen, nicht nur deren ursprüngliche Seeds."""
    import numpy as np
    import torch

    numpy_state = np.random.get_state()
    state = {
        "python": random.getstate(),
        "numpy": [
            numpy_state[0], numpy_state[1].tolist(), int(numpy_state[2]),
            int(numpy_state[3]), float(numpy_state[4]),
        ],
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    else:
        state["torch_cuda"] = []
    return state


def restore_random_state(state):
    """Setzt die gemerkten Zufallsfolgen nach dem Wiederaufbau des Trainings fort."""
    import numpy as np
    import torch

    random.setstate(state["python"])
    numpy_state = state["numpy"]
    np.random.set_state((
        numpy_state[0], np.asarray(numpy_state[1], dtype=np.uint32),
        int(numpy_state[2]), int(numpy_state[3]), float(numpy_state[4]),
    ))
    torch.set_rng_state(state["torch"].cpu())
    if state["torch_cuda"]:
        if not torch.cuda.is_available():
            raise ValueError("Zum Fortsetzen dieses Trainings wird CUDA benötigt.")
        if len(state["torch_cuda"]) != torch.cuda.device_count():
            raise ValueError("Die Anzahl sichtbarer CUDA-GPUs stimmt nicht mit der Trainingssicherung überein.")
        cuda_states = []
        for value in state["torch_cuda"]:
            cuda_states.append(value.cpu())
        torch.cuda.set_rng_state_all(cuda_states)
