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
from ..Shared.TrainingCheckpoint import capture_random_state, restore_random_state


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
        self.seed = seed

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
        self.total_episodes = 0
        self.collections_completed = 0
        self.training_run_id = None
        self.training_signature = None
        self.worker_episode_counts = [0] * len(self.environment_creators)
        self._checkpoint_boundary = False
        self._loaded_training_checkpoint = False
        self._resume_optimizer_state = None
        self._resume_random_state = None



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




    def learn(self, total_episodes: int, *, resume=False, checkpoint_callback=None):


        from .MonteCarloTraining import create_algorithm, create_collector, create_trainer

        total_episodes = positive_integer("total_episodes", total_episodes)
        if not isinstance(resume, bool):
            raise TypeError("resume muss True oder False sein.")
        if not self.environment_creators:
            raise ValueError("Zum Training werden Simulationsumgebungen benötigt.")
        if resume and not self._loaded_training_checkpoint:
            raise ValueError("Zum Fortsetzen wird ein vollständiger Trainingscheckpoint benötigt.")
        if not resume and (self.episodes_collected or self._loaded_training_checkpoint):
            raise ValueError("Ein neues Training benötigt ein neues MonteCarloModel.")
        if resume and total_episodes < self.total_episodes:
            raise ValueError("Das gesamte Episodenziel darf beim Fortsetzen nicht verkleinert werden.")
        if len(self.worker_episode_counts) != len(self.environment_creators):
            raise ValueError("Die Worker-Anzahl muss zum Trainingscheckpoint passen.")
        self.total_episodes = total_episodes

        self.algorithm = create_algorithm(self)
        if resume:
            self.algorithm.optim.load_state_dict(self._resume_optimizer_state)
        collector = create_collector(self)
        try:
            trainer = create_trainer(self, collector)
            if resume:
                # Der neue Collector beginnt leer; der Aktions-/Mischzufall läuft am gesicherten Stand weiter.
                restore_random_state(self._resume_random_state)
                self._loaded_training_checkpoint = False
                self._resume_optimizer_state = None
                self._resume_random_state = None
            self._checkpoint_boundary = True
            if checkpoint_callback is not None:
                checkpoint_callback(self)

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

                self._checkpoint_boundary = False
                statistics = trainer.execute_epoch()
                self._update_training_statistics(statistics)
                self.collections_completed += 1
                self._checkpoint_boundary = True
                if checkpoint_callback is not None:
                    checkpoint_callback(self)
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
        if "training_worker_number" in info:
            worker = int(info["training_worker_number"])
            next_episode = int(info["next_episode_index"])
            if not 0 <= worker < len(self.worker_episode_counts):
                raise RuntimeError("Eine Episode meldet eine unbekannte Worker-Nummer.")
            if next_episode != self.worker_episode_counts[worker] + 1:
                raise RuntimeError("Der Episodenfortschritt eines Workers ist unstimmig.")
            self.worker_episode_counts[worker] = next_episode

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

    def save_training_checkpoint(self, path: str | Path) -> None:
        """Sichert den vollständigen Lernstand nur zwischen fertigen Sammel-/Lernphasen."""
        if not self._checkpoint_boundary or self.algorithm is None:
            raise RuntimeError("Trainingscheckpoints sind nur nach vollständig gelernten Sammlungen erlaubt.")
        torch.save({
            "checkpoint_type": "monte_carlo_training", "checkpoint_version": 1,
            "format_version": 6, "algorithm": "TianshouREINFORCE",
            "training_run_id": self.training_run_id,
            "training_signature": self.training_signature,
            "network_schema": self.network_schema,
            "observation_space": _space_schema(self.observation_space),
            "action_count": int(self.action_space.n),
            "embedding_dim": self.policy.embedding_dim, "hidden_dim": self.policy.hidden_dim,
            "learning_rate": self.learning_rate, "batch_size": self.batch_size,
            "episodes_per_update": self.episodes_per_update, "seed": self.seed,
            "policy_state": self.policy.state_dict(),
            "optimizer_state": self.algorithm.optim.state_dict(),
            "statistics": {
                "total_episodes": self.total_episodes,
                "collections_completed": self.collections_completed,
                "episodes_collected": self.episodes_collected,
                "completed_episodes": self.completed_episodes,
                "completed_global_cost_sum": self.completed_global_cost_sum,
                "num_timesteps": self.num_timesteps, "gradient_updates": self.gradient_updates,
                "last_loss": self.last_loss, "worker_pids": sorted(self.worker_pids),
                "worker_episode_counts": list(self.worker_episode_counts),
            },
            "random_state": capture_random_state(),
        }, Path(path))

    @classmethod
    def load_training_checkpoint(cls, path: str | Path, *, environment_creators=(), device="cuda"):
        """Lädt Netz, Adam, Zähler und Zufallszustände; keine alten On-Policy-Einträge."""
        from .MonteCarloTraining import create_algorithm

        device = _cuda_device(device)
        checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
        if (checkpoint.get("checkpoint_type") != "monte_carlo_training"
                or checkpoint.get("checkpoint_version") != 1
                or checkpoint.get("format_version") != 6
                or checkpoint.get("algorithm") != "TianshouREINFORCE"):
            raise ValueError("Zum Fortsetzen wird ein aktueller vollständiger Monte-Carlo-Trainingscheckpoint benötigt.")
        statistics = checkpoint["statistics"]
        integer_fields = (
            "total_episodes", "collections_completed", "episodes_collected", "completed_episodes",
            "num_timesteps", "gradient_updates",
        )
        for name in integer_fields:
            value = statistics[name]
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"Ungültiger Trainingszähler {name!r} im Checkpoint.")
        counts = statistics["worker_episode_counts"]
        if (not isinstance(counts, list) or not counts
                or any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in counts)
                or sum(counts) != statistics["episodes_collected"]
                or statistics["completed_episodes"] > statistics["episodes_collected"]
                or statistics["episodes_collected"] > statistics["total_episodes"]):
            raise ValueError("Die Episodenzähler des Trainingscheckpoints sind unstimmig.")
        creators = tuple(environment_creators)
        if creators and len(creators) != len(counts):
            raise ValueError("Die Worker-Anzahl muss zum Trainingscheckpoint passen.")
        run_id = checkpoint.get("training_run_id")
        if run_id is not None and (not isinstance(run_id, str) or not run_id):
            raise ValueError("Der Trainingscheckpoint enthält eine ungültige Laufkennung.")
        signature = checkpoint.get("training_signature")
        if signature is not None and (
            not isinstance(signature, str) or len(signature) != 64
            or any(character not in "0123456789abcdefABCDEF" for character in signature)
        ):
            raise ValueError("Der Trainingscheckpoint enthält eine ungültige Trainingssignatur.")
        model = cls(
            _restore_space(checkpoint["observation_space"]), spaces.Discrete(checkpoint["action_count"]),
            environment_creators=creators, network_schema=checkpoint["network_schema"],
            learning_rate=checkpoint["learning_rate"], batch_size=checkpoint["batch_size"],
            episodes_per_update=checkpoint["episodes_per_update"], seed=checkpoint["seed"],
            embedding_dim=checkpoint["embedding_dim"], hidden_dim=checkpoint["hidden_dim"], device=str(device),
        )
        model.policy.load_state_dict(checkpoint["policy_state"], strict=True)
        model.training_run_id = run_id
        model.training_signature = signature
        for name in integer_fields:
            setattr(model, name, statistics[name])
        model.completed_global_cost_sum = float(statistics["completed_global_cost_sum"])
        model.last_loss = statistics["last_loss"]
        if (not math.isfinite(model.completed_global_cost_sum) or model.completed_global_cost_sum < 0
                or (model.last_loss is not None and not math.isfinite(model.last_loss))):
            raise ValueError("Der Trainingscheckpoint enthält nichtendliche Kennzahlen.")
        model.worker_pids = set(statistics["worker_pids"])
        model.worker_episode_counts = list(counts)
        model._resume_optimizer_state = checkpoint["optimizer_state"]
        model._resume_random_state = checkpoint["random_state"]
        model.algorithm = create_algorithm(model)
        model.algorithm.optim.load_state_dict(model._resume_optimizer_state)
        model._loaded_training_checkpoint = True
        model._checkpoint_boundary = True
        restore_random_state(model._resume_random_state)
        return model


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
