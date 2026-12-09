"""Bindet Tianshous Monte-Carlo-Verfahren REINFORCE an die Fabrikumgebung an."""

from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path

from gymnasium import spaces
import numpy as np
import torch

from .MonteCarloPolicy import MonteCarloPolicy, positive_integer


def _cuda_device(device: str) -> torch.device:
    """Prüft die gemeinsame CUDA-Vorgabe für Training und Vorhersagen."""
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("Das Netz benötigt CUDA für Training und Vorhersagen.")
    if not torch.cuda.is_available():
        raise ValueError("CUDA ist in dieser PyTorch-Installation nicht verfügbar.")
    return device


def _space_schema(space) -> dict:
    """Beschreibt verschachtelte Zahlenfelder mit Form und Datentyp."""
    if isinstance(space, spaces.Dict):
        fields = {}
        for name, child in space.spaces.items():
            fields[name] = _space_schema(child)
        return {"kind": "dict", "fields": fields}
    if isinstance(space, spaces.MultiBinary):
        dimensions = int(space.n) if np.isscalar(space.n) else list(space.n)
        return {"kind": "mask", "shape": list(space.shape), "dimensions": dimensions}
    if isinstance(space, spaces.Box):
        return {"kind": "box", "shape": list(space.shape), "dtype": str(space.dtype)}
    raise ValueError("Das Beobachtungsformat unterstützt Dict, Box und MultiBinary.")


def _restore_space(schema: dict):
    """Stellt die gespeicherten Untergruppen und Zahlenfelder wieder her."""
    if schema["kind"] == "dict":
        fields = {}
        for name, child in schema["fields"].items():
            fields[name] = _restore_space(child)
        return spaces.Dict(fields)
    shape = tuple(schema["shape"])
    if schema["kind"] == "mask":
        dimensions = schema["dimensions"]
        if isinstance(dimensions, list):
            dimensions = tuple(dimensions)
        return spaces.MultiBinary(dimensions)
    if schema["kind"] == "box":
        return spaces.Box(-1.0, 1.0, shape, np.dtype(schema["dtype"]))
    raise ValueError("Unbekanntes Zahlenfeld im gespeicherten Beobachtungsformat.")


class MonteCarloModel:
    """Unsere Ein-/Ausgabeanbindung; die Lernregel kommt unverändert aus Tianshou."""

    def __init__(
        self,
        observation_space: spaces.Dict,
        action_space: spaces.Discrete,
        environment_creators=(),
        *,
        network_schema: dict,
        learning_rate: float = 0.0001,
        batch_size: int = 64,
        episodes_per_update: int = 4,
        device: str = "cuda",
        seed: int | None = 0,
        embedding_dim: int = 32,
        hidden_dim: int = 64,
    ):
        # Eingabeformat für Fabrikzustände und Kandidatenmerkmale.
        self.observation_space = observation_space


        # Speichert eine unabhängige Kopie der Maskennamen und ID-Spaltenverknüpfungen, nicht der tatsächlichen 0/1-Maskenwerte.
        self.network_schema = deepcopy(network_schema)
        # Ausgabeformat für die Auswahl eines generierten Kandidaten, also dessen Nummer.
        self.action_space = action_space

        # Erzeuger der Simulationsumgebungen für die Worker-Prozesse.
        self.environment_creators = tuple(environment_creators)
        
        
        # Gewünschte Anzahl von Einträgen (Beobachtung, gewählte Aktion, Return) pro Minibatch für ein gemeinsames Netzupdate.
        self.batch_size = positive_integer("batch_size", batch_size)
        
        
        # Anzahl neuer Episoden vor jeder Lernphase.
        self.episodes_per_update = positive_integer("episodes_per_update", episodes_per_update)
        if not math.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate muss endlich und positiv sein.")
        self.learning_rate = float(learning_rate)

        self.device = _cuda_device(device)

        if seed is not None:
            # Reproduzierbares Mischen der Trainingseinträge.
            np.random.seed(seed)
            # Reproduzierbare Anfangsgewichte und Aktionsauswahl.
            torch.manual_seed(seed)

        self.policy = MonteCarloPolicy(
            observation_space, action_space, embedding_dim, hidden_dim,
            network_schema=self.network_schema,
        ).to(self.device)

        # REINFORCE wird erst beim Start von learn() erstellt.
        self.algorithm = None
        # Anzahl bereits gesammelter, beendeter Episoden.
        self.episodes_collected = 0
        # Zusammengefasste Ergebnisse für den Abschlussbericht, ohne laufende Protokolle.
        self.completed_episodes = 0
        self.completed_global_cost_sum = 0.0
        # Gesamtzahl erfasster Aktionsentscheidungen, nicht Simulationszeit.
        self.num_timesteps = 0
        # Anzahl bisheriger Adam-Schritte zur Anpassung der Netzparameter.
        self.gradient_updates = 0
        # Mittlerer Loss der letzten Lernphase; anfangs noch kein Ergebnis.
        self.last_loss = None
        # Prozess-IDs der Worker mit erfassten Episoden, ohne doppelte IDs.
        self.worker_pids = set()



    # Wählt mit dem aktuellen Actor-Netz Kandidaten aus, ohne die Netzgewichte anzupassen.
    def predict(self, observation, state=None, deterministic=True):



        # Stellt den Auswertungsmodus der Netzschichten ein.
        self.policy.eval()

        # Die Netzausgabe mit den aktuellen Gewichten berechnen,
        # ohne den Rechenweg für Gradienten aufzuzeichnen
        with torch.inference_mode():

            # Berechnet aus der Beobachtung einen rohen Auswahlwert pro Kandidat.
            logits = self.policy.logits(observation)

            # deterministic bestimmt die Auswahl, unabhängig vom Auswertungsmodus eval().
            if deterministic:

                # Wählt pro Beobachtung den Kandidatenindex mit dem höchsten Logit.
                actions = logits.argmax(dim=1)
            else:
                # Wandelt Logits in eine Verteilung um und zieht einen Index gemäß ihren Wahrscheinlichkeiten.
                actions = torch.distributions.Categorical(logits=logits).sample()


        # Vorher: tensor([1], device="cuda:0")
        # Danach: array([1])
        result = actions.cpu().numpy()

        # Gibt die Kandidatenindizes als NumPy-Array und den ungenutzten state unverändert zurück.
        return result, state




    def learn(self, total_episodes: int):


        from .MonteCarloTraining import create_algorithm, create_collector, create_trainer

        total_episodes = positive_integer("total_episodes", total_episodes)
        if not self.environment_creators:
            raise ValueError("Zum Training werden Simulationsumgebungen benötigt.")
        if self.episodes_collected:
            raise ValueError("Ein neues Training benötigt ein neues MonteCarloModel.")

        self.algorithm = create_algorithm(self)
        collector = create_collector(self)
        try:
            trainer = create_trainer(self, collector)

            while self.episodes_collected < total_episodes:
                # Die letzte Sammlung kann weniger Episoden enthalten.
                remaining_episodes = total_episodes - self.episodes_collected

                # Legt in den Trainer-Einstellungen fest, wie viele Episoden beim nächsten execute_epoch() gesammelt werden.
                # min() nimmt den kleineren Wert: gewünschte Episoden pro Sammlung oder insgesamt noch fehlende Episoden.
                # Beispiel: min(4, 10) ergibt 4 Episoden; min(4, 2) ergibt nur noch 2 Episoden.
                # Die Anzahl gilt insgesamt über alle Worker, nicht pro Worker.
                trainer.params.collection_step_num_episodes = min(
                    self.episodes_per_update, remaining_episodes,
                )

                statistics = trainer.execute_epoch()
                self._update_training_statistics(statistics)
            return self
        finally:
            collector.close()


# prüft die Daten einer gerade beendeten Episode auf Vollständigkeit.
    def _record_episode(self, episode_batch):

        #  Die Anzahl der gespeicherten Entscheidungseinträge dieser einen Episode.
        length = len(episode_batch)

        if length == 0:
            raise RuntimeError("Keine Erfahrungen zum Lernen vorhanden: Die Episodendaten sind leer.")


        info = json.loads(episode_batch.info.episode_summary[-1])

        if length != int(info["decision_count"]):
            raise RuntimeError("Die gespeicherten Entscheidungseinträge stimmen nicht mit der Episode überein; es wurde nicht trainiert.")

        self.episodes_collected += 1
        self.num_timesteps += length
        self.worker_pids.add(int(info["worker_pid"]))

        if info.get("reward_reason") == "completed":
            self.completed_episodes += 1
            self.completed_global_cost_sum += float(info["global_cost"])




    def _update_training_statistics(self, statistics):

        # Mittlerer Loss von Minibatches
        self.last_loss = float(statistics.training_stat.loss.mean)

        self.gradient_updates = 0


        # Liest die bisherige Gesamtzahl der Adam-Schritte während des Trainings aus.
        for state in self.algorithm.optim.state_dict()["state"].values():
            self.gradient_updates = max(self.gradient_updates, int(state.get("step", 0)))

        if not math.isfinite(self.last_loss):
            raise RuntimeError("Das REINFORCE-Training lieferte keinen endlichen Loss.")


# model.save("model.pt")
    def save(self, path: str | Path) -> None:
        # Das Format speichert auch die verschachtelten Untergruppen.
        torch.save({
            "format_version": 6,
            "network_schema": self.network_schema,
            "algorithm": "TianshouREINFORCE",
            "observation_space": _space_schema(self.observation_space),
            "action_count": int(self.action_space.n),
            "embedding_dim": self.policy.embedding_dim,
            "hidden_dim": self.policy.hidden_dim,
            "policy_state": self.policy.state_dict(),
        }, Path(path))

    @classmethod
    def load(cls, path: str | Path, *, device="cuda", seed=None):
        device = _cuda_device(device)
        # Ausschließlich Tensoren und einfache Metadaten laden, keine Python-Objekte.
        checkpoint = torch.load(Path(path), map_location=device, weights_only=True)
        if checkpoint.get("format_version") != 6:
            raise ValueError(
                "Der Checkpoint verwendet das ältere Beobachtungsformat. "
                "Für Schema 6 mit Restanzahlen ausschließlich je Route bitte ein neues Netz trainieren."
            )
        if checkpoint.get("algorithm") != "TianshouREINFORCE":
            raise ValueError("Kein unterstützter Tianshou-REINFORCE-Checkpoint.")
        model = cls(
            _restore_space(checkpoint["observation_space"]),
            spaces.Discrete(checkpoint["action_count"]),
            network_schema=checkpoint["network_schema"],
            device=str(device), seed=seed,
            embedding_dim=checkpoint["embedding_dim"],
            hidden_dim=checkpoint["hidden_dim"],
        )
        model.policy.load_state_dict(checkpoint["policy_state"], strict=True)
        model.policy.eval()
        return model
