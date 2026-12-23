

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
from numbers import Integral
from pathlib import Path, PurePosixPath, PureWindowsPath
import random

import numpy as np

from ....SimulationInterface.InterfaceTypes import Policy, PolicyDecision, PolicyObservation
from .RLSimulationPolicy import DecisionRequest, RLSimulationPolicy
from .RLObservationEncoder import CAPACITY_NAMES, RLObservationEncoder


# deterministic: True wählt den besten erlaubten Kandidaten; False zieht zufällig gemäß den Auswahlwahrscheinlichkeiten.
# seed: Zufallsstartwert dieser Policy für reproduzierbare Zufallsauswahl; keine neuen NN-Gewichte.
def _validate_options(deterministic: bool, seed: int) -> int:
    if not isinstance(deterministic, bool):
        raise TypeError("deterministic muss ein boolescher Wert sein.")
    if isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed < 2**64:
        raise ValueError("seed muss eine ganze Zahl zwischen 0 und 2**64-1 sein.")
    return int(seed)




def training_algorithm_classes(manifest: Mapping):
   
    algorithm = manifest.get("algorithm")
    policy_class = manifest.get("policy_class")
    
    
    if algorithm == "TianshouREINFORCE" and policy_class in ("MonteCarloPolicy", "ReinforcePolicy"):
        from ..MonteCarlo.MonteCarloModel import MonteCarloModel
        from ..MonteCarlo.MonteCarloPolicy import MonteCarloPolicy

        return MonteCarloModel, MonteCarloPolicy
    
    
    raise ValueError("Erwartet wird ein Monte-Carlo-Modell mit Tianshou REINFORCE.")




# Prüft den Checkpoint-Dateinamen und gibt den Pfad zur gespeicherten Netzdatei im Trainingsordner zurück; lädt das Netz nicht und prüft noch nicht, ob die Datei existiert.
def training_checkpoint_path(
    run_directory: str | Path,
    manifest: Mapping,
    *,
    checkpoint_file: str | None = None,
) -> Path:


    name = manifest.get("checkpoint_file", "model.pt") if checkpoint_file is None else checkpoint_file
    if (not isinstance(name, str) or not name or name in (".", "..")
            or "\x00" in name or ":" in name
            or PurePosixPath(name).name != name or PureWindowsPath(name).name != name):
        raise ValueError("Der Checkpoint muss ein Dateiname innerhalb des Trainingsordners sein.")
    return Path(run_directory) / name






class TrainedCandidatePolicy(Policy):



    def __init__(
        self,
        run_directory: str | Path,
        *,
        model_file: str | Path | None = None,
        deterministic: bool = True,
        seed: int = 0,
        device: str = "cuda",
        hierarchical: bool = True,
        mask_wait: bool = True,
    ):

        # Prüft Auswahlmodus und Policy-Seed (Standard 0) für reproduzierbare Zufallsauswahl; 
        # kein Simulations-Seed und keine Änderung der NN-Gewichte.
        seed = _validate_options(deterministic, seed)


        # Speichert den vollständigen Pfad zum Trainingsordner mit Netzdatei und manifest.json, nicht zu einer einzelnen Datei.
        self.run_directory = Path(run_directory).resolve()

        manifest_path = self.run_directory / "manifest.json"
        
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise ValueError(f"Ungültiges JSON-Manifest: {manifest_path}") from error
        if not isinstance(manifest, dict):
            raise ValueError("Das Manifest muss einen RL-Trainingslauf beschreiben.")
        
        
        # Ermittelt aus Trainingsordner und Manifest den Pfad zur gespeicherten Netzdatei, z. B. model.pt; lädt das Netz noch nicht.
        checkpoint_path = training_checkpoint_path(self.run_directory, manifest)
        
        
        
        try:
            import torch as th
            from gymnasium import spaces
            from .TrainingSetup import validate_training_context

            
            
            algorithm_class, policy_class = training_algorithm_classes(manifest)
        except ImportError as error:
            
            extra = "rl-training"
            
            
            raise ImportError(
                f'Die trainierte Policy benötigt: python -m pip install ".[{extra}]"'
            ) from error

        
        
        context = manifest.get("artifact_context")
        
        
        if not isinstance(context, Mapping):
            raise ValueError("Im Manifest fehlt ein gültiger artifact_context.")
        # Der Runner muss dieselbe geprüfte Fabrikkonfiguration verwenden.
        self.model_path, _, environment = validate_training_context(context, model_file=model_file)
        
        
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Der NN-Checkpoint fehlt: {checkpoint_path}")
        
        self.artifact_context = context
        self.algorithm = manifest["algorithm"]
        self._decision_count = 0
        self._recurrent_state = None
        self.deterministic = deterministic
        self.hierarchical = hierarchical
        self.mask_wait = mask_wait
        capacities = {}
        
        
        for name in CAPACITY_NAMES:
            capacities[name] = environment[name]
        self.encoder = RLObservationEncoder(**capacities)

        selected_device = th.device(device)
        
        
        if selected_device.type != "cuda":
            raise ValueError("NN-Vorhersagen benötigen eine CUDA-GPU. CPU-Ausführung ist nicht vorgesehen.")
        if not th.cuda.is_available():
            raise ValueError("CUDA ist in dieser PyTorch-Installation nicht verfügbar. Kein CPU-Fallback.")
        try:
            # GPU-Funktionstest: erstellt einen kleinen Tensor [1.0] auf der ausgewählten CUDA-GPU.
            probe = th.ones(1, device=selected_device)
            # Wartet, bis die GPU-Operationen einschließlich dieses Tests abgeschlossen sind.
            th.cuda.synchronize(selected_device)
            # Entfernt die Variable für den nicht mehr benötigten Testtensor.
            del probe
        except RuntimeError as error:
            raise RuntimeError("Die CUDA-GPU ist für NN-Vorhersagen nicht verfügbar.") from error
        device_index = selected_device.index
        
        
        # Ohne explizite GPU-Nummer (z. B. bei "cuda") die aktuell ausgewählte GPU verwenden.
        if device_index is None:
            device_index = th.cuda.current_device()
        # Liste der GPUs für das Sichern/Wiederherstellen ihrer Zufallszustände; hier nur die ausgewählte GPU, z. B. [0].
        # Das Listenformat erlaubt mehrere Nummern, verteilt das Netz aber nicht automatisch auf mehrere GPUs.
        self._rng_devices = [device_index]




        # Sichert Pythons aktuellen Zufallszustand,
        python_rng = random.getstate()
        # Sichert auch NumPys Zufallszustand; 
        numpy_rng = np.random.get_state()
        
        
        try:

            with th.random.fork_rng(devices=self._rng_devices):


                self.model = algorithm_class.load(
                    checkpoint_path, device=selected_device, seed=None,
                )
        finally:
            random.setstate(python_rng)
            np.random.set_state(numpy_rng)

        if not isinstance(self.model.policy, policy_class):
            raise ValueError("Der Checkpoint enthält nicht die im Manifest angegebene Netzklasse.")

        
        
        # Holt den erwarteten Bauplan der Netzeingabe (Struktur, Formen, Datentypen und Wertebereiche) für den Vergleich mit dem geladenen Netz, keine aktuellen Zustandswerte.
        expected_observation_space = self.encoder.observation_space()
        
        
        if (self.model.observation_space != expected_observation_space
                or self.model.action_space != spaces.Discrete(self.encoder.max_actions)):
            raise ValueError("Beobachtungs-/Aktionsraum des Checkpoints passt nicht zum Manifest.")
        
        
        if self.model.network_schema != self.encoder.network_schema:
            raise ValueError("Die Feld- und Referenzzuordnungen des Checkpoints passen nicht zum Encoder.")
        
        
        # Schaltet das Netz in den Auswertungsmodus; 
        self.model.policy.set_training_mode(False)


        # Speichert den eigenen GPU-Zufallszustand für reproduzierbare Policy-Auswahl mit dem Policy-Seed.
        self._cuda_rng_state = th.Generator(device=selected_device).manual_seed(seed).get_state()
        

        
        # Erstellt die Simulations-Policy, die bei Bedarf über _select_candidate das geladene Netz nach einem Kandidatenindex fragt.
        self._candidate_policy = RLSimulationPolicy(self._select_candidate)
        
        # Macht denselben Aktionsgenerator für die Bridge zugänglich; kein zweiter Generator und keine Kopie.
        self.action_generator = self._candidate_policy.action_generator


        

    # Wird von RLSimulationPolicy aufgerufen: kodiert die Entscheidungsanfrage und fragt das geladene Netz nach einer Auswahl.
    # Prüft den gewählten Kandidatenindex und gibt ihn als int zurück; erstellt oder trainiert kein neues Netz.
    def _select_candidate(self, request: DecisionRequest) -> int:
        import torch as th

        
        # Kodiert die Rohdaten der Anfrage in die Netzeingaben context, entities und candidates als Zahlenarrays mit Masken.
        observation = self.encoder.encode(request)
        # Kopiert die Kandidatenmaske als Bool-Array, z. B. [1, 1, 0] -> [True, True, False]; True bedeutet auswählbar.
        masks = observation["candidates"]["mask"].astype(bool, copy=True)
        
        
        # Sichert die äußeren PyTorch-Zufallszustände für CPU/GPU und stellt sie beim Verlassen des Blocks wieder her.
        with th.random.fork_rng(devices=self._rng_devices):
            # Setzt den eigenen GPU-Zufallszustand der Policy ein; setzt ihre Auswahlfolge an der gemerkten Position fort.
            th.cuda.set_rng_state(self._cuda_rng_state, self._rng_devices[0])
            # Übergibt die kodierte Beobachtung an das geladene Netz und erhält den Kandidatenindex; kein Training.
            action, self._recurrent_state = self.model.predict(
                observation,
                state=self._recurrent_state,
                deterministic=self.deterministic,
                mask_wait_candidates=request.candidates if self.mask_wait else None,
                hierarchical_candidates=(request.candidates if self.deterministic and self.hierarchical
                                         and not self.mask_wait else None),
            )
            # Merkt sich die neue Position der Policy-Zufallsfolge für die nächste Aktionsauswahl.
            self._cuda_rng_state = th.cuda.get_rng_state(self._rng_devices[0])
        # Vereinheitlicht die zurückgegebene Auswahl als NumPy-Array, ohne eine weitere Vorhersage zu berechnen.
        selected = np.asarray(action)
        
        if selected.size != 1:
            raise ValueError("Das NN muss genau einen Kandidatenindex liefern.")
        index = selected.item()
        
        
        if (isinstance(index, bool) or not isinstance(index, Integral)
                or not 0 <= index < len(masks) or not masks[index]):
            raise ValueError("Das NN hat einen ungültigen Kandidatenindex geliefert.")
        self._decision_count += 1
        return int(index)

    # Wird von der Bridge mit der aktuellen Fabrikbeobachtung aufgerufen und prüft das simulierte Zeitlimit.
    # Liefert über RLSimulationPolicy eine PolicyDecision mit ausgewählten Aktionen, die die Bridge an die Simulation weitergibt.
    def make_decision(self, observation: PolicyObservation) -> PolicyDecision:
        current_time = float(observation.simulation_configuration_snapshot["time"])
        if current_time >= self.artifact_context["environment"]["max_simulation_time"]:
            raise RuntimeError("Die trainierte Policy hat ihr gespeichertes Simulationszeitlimit erreicht.")
        return self._candidate_policy.make_decision(observation)






@dataclass(frozen=True)
class TrainedPolicyFactory:
    """Picklebare Factory für frische NN-Policies je Simulationslauf und Seed."""

    run_directory: str | Path
    deterministic: bool = True
    device: str = "cuda"
    hierarchical: bool = True
    mask_wait: bool = True

    def __post_init__(self) -> None:
        _validate_options(self.deterministic, 0)
        object.__setattr__(self, "run_directory", str(Path(self.run_directory).resolve()))

    def __call__(self, seed: int) -> TrainedCandidatePolicy:
        return TrainedCandidatePolicy(
            self.run_directory,
            deterministic=self.deterministic,
            seed=seed,
            device=self.device,
            hierarchical=self.hierarchical,
            mask_wait=self.mask_wait,
        )
