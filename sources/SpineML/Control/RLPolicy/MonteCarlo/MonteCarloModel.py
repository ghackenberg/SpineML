"""Bindet Tianshous Monte-Carlo-Verfahren REINFORCE an die Fabrikumgebung an."""

from __future__ import annotations

from copy import deepcopy
from collections.abc import Mapping
import json
import math
from numbers import Real
from pathlib import Path

from gymnasium import spaces
import numpy as np
import torch

from .MonteCarloPolicy import MonteCarloPolicy, positive_integer
from ..Shared.TrainingStateStorage import capture_random_state, restore_random_state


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
        if np.isscalar(space.n):
            dimensions = int(space.n)
        else:
            dimensions = list(space.n)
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
        gamma: float = 1.0,
        baseline_mode: str = "none",
        batch_size: int = 64,
        episodes_per_update: int = 4,
        device: str = "cuda",
        seed: int | None = 0,
        embedding_dim: int = 32,
        hidden_dim: int = 64,
        wait_columns=(),
        mask_wait_columns=(),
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
        # Wertet spätere Belohnungen pro Entscheidung ab; 1 lässt sie unverändert.
        if isinstance(gamma, bool) or not isinstance(gamma, Real) or not 0 < gamma <= 1:
            raise ValueError("gamma muss endlich und größer als 0 sowie höchstens 1 sein.")
        self.gamma = float(gamma)
        if not math.isfinite(self.gamma) or self.gamma <= 0:
            raise ValueError("gamma muss endlich und größer als 0 sowie höchstens 1 sein.")
        if not isinstance(baseline_mode, str) or baseline_mode not in ("none", "past-episode-mean", "past-total-return"):
            raise ValueError("Unbekannter baseline_mode.")
        if baseline_mode != "none" and self.gamma != 1.0:
            raise ValueError("Die Episodenmittel-Baseline ist nur für gamma=1 vorgesehen.")
        self.baseline_mode = baseline_mode
        self.baseline_episode_count = 0
        self.baseline_return_sum = 0.0
        self._pending_episode_returns = []
        self._active_collection_baseline = None
        self.last_learning_signal = {}

        self.device = _cuda_device(device)
        self.seed = seed

        if seed is not None:
            # Reproduzierbares Mischen der Trainingseinträge.
            np.random.seed(seed)
            # Reproduzierbare Anfangsgewichte und Aktionsauswahl.
            torch.manual_seed(seed)

        policy = MonteCarloPolicy(
            observation_space, action_space, embedding_dim, hidden_dim,
            network_schema=self.network_schema, wait_columns=wait_columns,
            mask_wait_columns=mask_wait_columns,
        )
        self.policy = policy.to(self.device)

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
    def predict(self, observation, state=None, deterministic=True, *, hierarchical_candidates=None, wait_threshold=0.5, mask_wait_candidates=None):


        # Stellt den Auswertungsmodus der Netzschichten ein.
        self.policy.eval()

        # Die Netzausgabe mit den aktuellen Gewichten berechnen,
        # ohne den Rechenweg für Gradienten aufzuzeichnen
        with torch.inference_mode():

            # Berechnet aus der Beobachtung einen rohen Auswahlwert pro Kandidat.
            logits = self.policy.logits(observation)

            # deterministic bestimmt die Auswahl, unabhängig vom Auswertungsmodus eval().
            if mask_wait_candidates is not None:
                from SpineML.Control.RLPolicy.Shared.ActionSelection import productive_mask

                if logits.shape[0] != 1 or hierarchical_candidates is not None:
                    raise ValueError("Wartemaske benötigt eine einzelne Anfrage ohne Gruppenauswahl.")
                keep = productive_mask(mask_wait_candidates, observation["candidates"]["mask"])
                logits = logits.masked_fill(~torch.as_tensor(keep, device=logits.device), -torch.inf)

            if hierarchical_candidates is not None:
                from SpineML.Control.RLPolicy.Shared.ActionSelection import hierarchical_index

                if not deterministic or logits.shape[0] != 1:
                    raise ValueError("Zweistufige Auswahl benötigt eine einzelne deterministische Anfrage.")
                index = hierarchical_index(logits[0].tolist(), hierarchical_candidates,
                                           observation["candidates"]["mask"], wait_threshold=wait_threshold)
                actions = torch.tensor([index])
            elif deterministic and self.policy.wait_columns:
                # Ohne Rohkandidaten ebenfalls zuerst die wahrscheinlichere Gruppe wählen.
                features = self.policy._observations(observation)["candidates"]["features"]
                wait = features[:, :, list(self.policy.wait_columns)].bool().any(dim=-1)
                mass = logits.softmax(dim=1)
                prefer_wait = (mass * wait).sum(1) > (mass * ~wait).sum(1)
                actions = logits.masked_fill(wait != prefer_wait[:, None], -torch.inf).argmax(1)
            elif deterministic:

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


        from .ReinforceTrainingComponents import create_algorithm, create_collector, create_trainer

        total_episodes = positive_integer("total_episodes", total_episodes)
        if not isinstance(resume, bool):
            raise TypeError("resume muss True oder False sein.")
        if not self.environment_creators:
            raise ValueError("Zum Training werden Simulationsumgebungen benötigt.")
        if self.baseline_mode == "past-episode-mean":
            from ..Shared.VoluntaryWaitPenalty import checked_voluntary_wait_penalty

            for creator in self.environment_creators:
                configuration = getattr(creator, "env_config", None)
                if isinstance(configuration, Mapping) and checked_voluntary_wait_penalty(
                        configuration.get("voluntary_wait_penalty", 0.0)) > 0:
                    raise ValueError("Die terminale Episodenmittel-Baseline unterstützt keine Warte-Zwischenstrafen; baseline_mode='none' verwenden.")
        if resume and not self._loaded_training_checkpoint:
            raise ValueError("Zum Fortsetzen wird ein vollständiger Trainingscheckpoint benötigt.")
        if not resume and (self.episodes_collected or self._loaded_training_checkpoint):
            raise ValueError("Ein neues Training benötigt ein neues MonteCarloModel.")
        if resume and total_episodes < self.total_episodes:
            raise ValueError("Das gesamte Episodenziel darf beim Fortsetzen nicht verkleinert werden.")
        if len(self.worker_episode_counts) != len(self.environment_creators):
            raise ValueError("Die Worker-Anzahl muss zum Trainingscheckpoint passen.")
        if self._pending_episode_returns or self._active_collection_baseline is not None:
            raise RuntimeError("Eine unvollständige Baseline-Sammlung benötigt einen früheren Trainingscheckpoint.")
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
                if self.baseline_mode != "none":
                    self._active_collection_baseline = self.baseline_state["value"]
                else:
                    self._active_collection_baseline = None
                statistics = trainer.execute_epoch()
                self._update_training_statistics(statistics)
                self._commit_baseline_collection()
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

        if self.baseline_mode != "none":
            rewards = np.asarray(episode_batch.rew, dtype=np.float64).reshape(-1)
            if len(rewards) != length or not np.isfinite(rewards).all():
                raise ValueError("Zwischenrewards und Endbelohnung müssen vollständig und endlich sein.")
            if self.baseline_mode == "past-episode-mean" and (
                    np.any(rewards[:-1] != 0) or not -1 <= rewards[-1] <= 1):
                raise ValueError("Die Episodenmittel-Baseline benötigt ausschließlich eine endliche Endbelohnung in [-1, 1].")
            self._pending_episode_returns.append(math.fsum(rewards))

        observer = getattr(self, "episode_observer", None)
        if observer is not None:
            observer(self.episodes_collected + 1, info, np.asarray(episode_batch.rew, dtype=np.float64))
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


    @property
    def baseline_state(self):
        if self.baseline_episode_count:
            value = self.baseline_return_sum / self.baseline_episode_count
        else:
            value = 0.0
        return {"episode_count": self.baseline_episode_count, "return_sum": self.baseline_return_sum,
                "value": value}

    @property
    def return_baseline_value(self):
        if self._active_collection_baseline is not None:
            return self._active_collection_baseline
        return self.baseline_state["value"]

    def _commit_baseline_collection(self):
        if self.baseline_mode == "none":
            return
        count = len(self._pending_episode_returns)
        if not count or self.baseline_episode_count + count != self.episodes_collected:
            raise RuntimeError("Die vergangenen Episoden und der neue Baseline-Fortschritt sind unstimmig.")
        # Erst nach sämtlichen Adam-Schritten: aktuelle Episoden beeinflussen nur die nächste Sammlung.
        self.baseline_return_sum += math.fsum(self._pending_episode_returns)
        self.baseline_episode_count += count
        self._pending_episode_returns.clear()
        self._active_collection_baseline = None

    def _restore_baseline_state(self, state):
        if state is None:
            if self.baseline_mode != "none":
                raise ValueError("Im Trainingscheckpoint fehlt der Baseline-Zustand.")
            return
        if not isinstance(state, dict):
            raise ValueError("Ungültiger Baseline-Zustand im Trainingscheckpoint.")
        count, total = state.get("episode_count"), state.get("return_sum")
        if self.baseline_mode != "none":
            expected = self.episodes_collected
        else:
            expected = 0
        if (isinstance(count, bool) or not isinstance(count, int) or count < 0
                or count != expected or isinstance(total, bool) or not isinstance(total, Real)
                or (self.baseline_mode != "past-total-return" and abs(total) > count + 1e-8)
                or not math.isfinite(total)):
            raise ValueError("Ungültige Baseline-Zähler im Trainingscheckpoint.")
        if count != expected or (not count and total != 0):
            raise ValueError("Baseline-Zähler und Episodenfortschritt widersprechen sich.")
        if count:
            value = total / count
        else:
            value = 0.0
        if ("value" in state and (isinstance(state["value"], bool)
                or not isinstance(state["value"], Real) or not math.isfinite(state["value"])
                or not math.isclose(state["value"], value, rel_tol=1e-12, abs_tol=1e-12))):
            raise ValueError("Gespeicherter Baseline-Wert und Baseline-Zähler widersprechen sich.")
        self.baseline_episode_count, self.baseline_return_sum = count, float(total)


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
        if (self._pending_episode_returns or self._active_collection_baseline is not None or (self.baseline_mode != "none"
                and self.baseline_episode_count != self.episodes_collected)):
            raise RuntimeError("Vor der Trainingssicherung muss die Baseline-Sammlung vollständig abgeschlossen sein.")
        torch.save({
            "checkpoint_type": "monte_carlo_training", "checkpoint_version": 1,
            "format_version": 6, "algorithm": "TianshouREINFORCE",
            "training_run_id": self.training_run_id,
            "training_signature": self.training_signature,
            "network_schema": self.network_schema,
            "observation_space": _space_schema(self.observation_space),
            "action_count": int(self.action_space.n),
            "embedding_dim": self.policy.embedding_dim, "hidden_dim": self.policy.hidden_dim,
            "wait_columns": self.policy.wait_columns,
            "mask_wait_columns": self.policy.mask_wait_columns,
            "learning_rate": self.learning_rate, "batch_size": self.batch_size,
            "gamma": self.gamma,
            "baseline_mode": self.baseline_mode, "baseline_state": self.baseline_state,
            "last_learning_signal": deepcopy(self.last_learning_signal),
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
        from .ReinforceTrainingComponents import create_algorithm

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
        counts_message = "Die Episodenzähler des Trainingscheckpoints sind unstimmig."
        if not isinstance(counts, list) or not counts:
            raise ValueError(counts_message)
        for count in counts:
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise ValueError(counts_message)
        if (sum(counts) != statistics["episodes_collected"]
                or statistics["completed_episodes"] > statistics["episodes_collected"]
                or statistics["episodes_collected"] > statistics["total_episodes"]):
            raise ValueError(counts_message)
        creators = tuple(environment_creators)
        if creators and len(creators) != len(counts):
            raise ValueError("Die Worker-Anzahl muss zum Trainingscheckpoint passen.")
        run_id = checkpoint.get("training_run_id")
        if run_id is not None and (not isinstance(run_id, str) or not run_id):
            raise ValueError("Der Trainingscheckpoint enthält eine ungültige Laufkennung.")
        signature = checkpoint.get("training_signature")
        if signature is not None:
            signature_message = "Der Trainingscheckpoint enthält eine ungültige Trainingssignatur."
            if not isinstance(signature, str) or len(signature) != 64:
                raise ValueError(signature_message)
            for character in signature:
                if character not in "0123456789abcdefABCDEF":
                    raise ValueError(signature_message)
        model = cls(
            _restore_space(checkpoint["observation_space"]), spaces.Discrete(checkpoint["action_count"]),
            environment_creators=creators, network_schema=checkpoint["network_schema"],
            learning_rate=checkpoint["learning_rate"], batch_size=checkpoint["batch_size"],
            gamma=checkpoint.get("gamma", 1.0),
            baseline_mode=checkpoint.get("baseline_mode", "none"),
            episodes_per_update=checkpoint["episodes_per_update"], seed=checkpoint["seed"],
            embedding_dim=checkpoint["embedding_dim"], hidden_dim=checkpoint["hidden_dim"], device=str(device),
            wait_columns=checkpoint.get("wait_columns", ()),
            mask_wait_columns=checkpoint.get("mask_wait_columns", ()),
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
        model._restore_baseline_state(checkpoint.get("baseline_state"))
        signal = checkpoint.get("last_learning_signal", {})
        if not isinstance(signal, dict):
            raise ValueError("Ungültiges Baseline-Lernprotokoll im Trainingscheckpoint.")
        for value in signal.values():
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError("Ungültiges Baseline-Lernprotokoll im Trainingscheckpoint.")
        model.last_learning_signal = deepcopy(signal)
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
            "wait_columns": self.policy.wait_columns,
            "mask_wait_columns": self.policy.mask_wait_columns,
            "gamma": self.gamma,
            "baseline_mode": self.baseline_mode,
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
            gamma=checkpoint.get("gamma", 1.0),
            baseline_mode=checkpoint.get("baseline_mode", "none"),
            embedding_dim=checkpoint["embedding_dim"],
            hidden_dim=checkpoint["hidden_dim"],
            wait_columns=checkpoint.get("wait_columns", ()),
            mask_wait_columns=checkpoint.get("mask_wait_columns", ()),
        )
        model.policy.load_state_dict(checkpoint["policy_state"], strict=True)
        model.policy.eval()
        return model
