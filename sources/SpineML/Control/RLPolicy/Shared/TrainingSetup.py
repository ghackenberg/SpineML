"""Bereitet Referenzwerte, gespeicherte Einstellungen und Trainingsumgebungen vor."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from numbers import Integral
from pathlib import Path
import runpy
from time import perf_counter

import gymnasium as gym

from ....GlobalEvaluation.GlobalSimulationEvaluation import (
    GlobalSimulationEvaluation,
    GlobalSimulationWeights,
)
from ....SimulationExecution.ModelLoader import _resolve_model_path
from .RLObservationEncoder import (
    CAPACITY_NAMES,
    observation_capacities,
    observation_schema,
)
from .RLReward import RLReward




_ENVIRONMENT_DEFAULTS = {
    "max_simulation_time": 10_000.0,  # Zeitgrenze der Simulation in simulierten Stunden.
    "response_timeout": 120.0,  # Höchstens 120 reale Sekunden auf Nachricht oder Threadende warten; bei Erfolg sofort weiter.
}





for capacity_name in CAPACITY_NAMES:

    _ENVIRONMENT_DEFAULTS[capacity_name] = None




def load_app_configuration() -> dict:
    
    
    app_path = Path(__file__).resolve().parents[4] / "apps" / "heuristic_optimization_app.py"
    
    
    
    configuration = runpy.run_path(str(app_path), run_name="__mp_main__")

    evaluation = configuration["_global_evaluation"]()


    return {
        # Dateiname der Fabrikkonfiguration, z. B. "example-5.py"; lädt die Fabrik hier noch nicht.
        "model_file": configuration["EXAMPLE_FILE"],
        # Seeds für die Referenzläufe mit der Standardheuristik, z. B. [1, 2].
        "baseline_seeds": list(configuration["SEEDS"]),
        # Getrennte Seeds für den späteren Vergleich, z. B. [101, 102, 103, 104, 105].
        "test_seeds": list(configuration["TEST_SEEDS"]),
        # Gewichte der globalen Kostenbewertung; asdict() wandelt das Gewichtsobjekt in ein Dictionary um.
        "global_weights": asdict(evaluation.weights),
    }




# Prüft die übergebenen Seeds und gibt sie als Tupel zurück, z. B. [1, 2] -> (1, 2).
def _validated_seeds(seeds: Iterable[int]) -> tuple[int, ...]:
    values = tuple(seeds)
    if not values:
        raise ValueError("Mindestens ein Simulations-Seed ist erforderlich.")
    validated = []
    for seed in values:
        if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
            raise ValueError("Simulations-Seeds müssen nichtnegative ganze Zahlen sein.")
        validated.append(int(seed))
    return tuple(validated)


# Führt Standardheuristik-Läufe aus und berechnet die Mittelwerte der vier Zeitkennzahlen als Referenzwerte; Quoten benötigen keine Zeitreferenz.
def calibrate_references(
    model_file: str | Path,
    seeds: Iterable[int],
    *,
    global_evaluation: GlobalSimulationEvaluation | None = None,
    progress: Callable[[int], None] | None = None,
) -> tuple[GlobalSimulationEvaluation, dict]:


    
    from ...HeuristicPolicy.HeuristicPolicyFactory import HeuristicPolicyFactory
    from ....SimulationExecution.ModelLoader import load_layout_and_scenario
    from ....SimulationExecution.SimulationRunner import SimulationRunner

    
    
    seeds = _validated_seeds(seeds)
    if global_evaluation is None:
        weights = load_app_configuration()["global_weights"]
    else:
        # Übernimmt die Gewichte der globalen Kostenbewertung als Dictionary, nicht die NN-Gewichte.
        weights = asdict(global_evaluation.weights)


    evaluation = GlobalSimulationEvaluation(GlobalSimulationWeights(**weights))
    started_at = perf_counter()
    layout, scenario = load_layout_and_scenario(model_file)
    
    
    
    runner = SimulationRunner(layout, scenario)
    policy_factory = HeuristicPolicyFactory()
    metrics_by_seed = []
    
    for seed in seeds:
        if progress is not None:
            progress(seed)
        metrics_by_seed.append(runner.run_policy(policy_factory(seed), seed))
    
    
  
    references = evaluation.calculate_baseline_reference_values(metrics_by_seed)
    
    
    RLReward(evaluation)  # Dieselben positiven Referenzen wie im Environment prüfen.
    
    
    metric_reports = []
    for seed, metrics in zip(seeds, metrics_by_seed):
        metric_reports.append({"seed": seed, "metrics": asdict(metrics)})
    
    
    return evaluation, {
        "seeds": list(seeds),
        "reference_values": references,
        "global_weights": asdict(evaluation.weights),
        "heuristic_weights": asdict(policy_factory.weights),
        "metrics_by_seed": metric_reports,
        "elapsed_seconds": perf_counter() - started_at,
    }





# Prüft die Einstellungen für SpineRLEnv und gibt sie als vollständiges Dictionary zurück.
# Enthält simulierte Zeitgrenze, reale Wartezeit und alle Encoder-Kapazitäten.
# Beispiel der Rückgabe (Ausschnitt; weitere Kapazitäten sind ebenfalls enthalten):
# {
#     "max_simulation_time": 10000.0, "response_timeout": 120.0,
#     "max_actions": 37, "max_entities": 43, "max_tools": 5,
# }
# Kapazitäten werden hier nur geprüft, nicht aus der Fabrik berechnet.
def _environment_config(config: Mapping | None) -> dict:


    # Kopiert die Standards, damit eigene Einstellungen die ursprünglichen Vorgaben nicht verändern.
    values = dict(_ENVIRONMENT_DEFAULTS)


    # 1. Prüft übergebene Einstellungsnamen und übernimmt die bekannten Einstellungen.
    if config is not None:
        # Alte gespeicherte Kontexte dürfen das frühere Limit enthalten; es wird nicht mehr angewendet.
        config = dict(config)
        config.pop("max_decisions", None)
        unknown = set(config) - set(values)
        if unknown:
            raise ValueError(f"Unbekannte RL-Environment-Einstellungen: {sorted(unknown)}")
        values.update(config)


    # 2. Prüft Kapazitäten: ganze Zahlen, kein True/False, Untergrenze einhalten.
    for name in CAPACITY_NAMES:
        value = values[name]
        # Kandidatenplätze mindestens 1; andere Kapazitäten dürfen 0 sein.
        minimum = 1 if name == "max_actions" else 0
        if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
            raise ValueError(f"{name} muss eine ganze Zahl ab {minimum} sein.")
        values[name] = int(value)


    # 3. Prüft Zeitwerte: int/float, kein True/False, endlich und größer als 0.
    for name in ("max_simulation_time", "response_timeout"):
        value = values[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} muss endlich und positiv sein.")
        values[name] = float(value)


    # Gibt alle geprüften Einstellungen zurück, nicht die Zustandsdaten einer Simulation.
    return values








# Stellt aus gespeicherten Gewichten und Zeitreferenzwerten ein geprüftes GlobalSimulationEvaluation-Objekt wieder her, ohne neue Simulationsläufe.
def evaluation_from_context(context: Mapping) -> GlobalSimulationEvaluation:
    try:
        weights = {}
        
        for name, value in context["global_weights"].items():
            weights[name] = float(value)
        weights = GlobalSimulationWeights(**weights)
        
        references = {}        
        for name, value in context["baseline_reference_values"].items():
            references[name] = float(value)
        
        evaluation = GlobalSimulationEvaluation(
            weights,
            baseline_reference_values=references,
        )
    
    
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise ValueError("Der Checkpoint-Kontext enthält keine gültige globale Bewertung.") from error
    RLReward(evaluation)
    return evaluation




# Erstellt vor dem Training ein Dictionary mit Fabrikkonfiguration, Bewertung, Umgebungseinstellungen und Netzeingabebeschreibung.
def build_training_context(
    model_file: str | Path,
    evaluation: GlobalSimulationEvaluation,
    env_config: Mapping | None = None,
) -> dict:
    """Erzeugt den JSON-fähigen Modell-, Bewertungs- und Beobachtungskontext."""
    model_path = _resolve_model_path(model_file)
    RLReward(evaluation)
    environment = dict(env_config or {})
    needs_capacities = False
    for name in CAPACITY_NAMES:
        if environment.get(name) is None:
            needs_capacities = True
    if needs_capacities:
        from ....SimulationExecution.ModelLoader import load_layout_and_scenario

        layout, scenario = load_layout_and_scenario(model_path)
        capacities = observation_capacities(layout, scenario)
        for name, capacity in capacities.items():
            if environment.get(name) is None:
                environment[name] = capacity
    environment = _environment_config(environment)
    weights = {}
    for name, value in asdict(evaluation.weights).items():
        weights[name] = float(value)
    references = {}
    for name, value in evaluation.baseline_reference_values.items():
        references[name] = float(value)
    return {
        # Version der Datenaufbereitung für die Netzeingaben; beim Laden muss sie zur aktuellen Version passen.
        "schema_version": 6,
        # Absoluter Pfad zur Fabrikkonfiguration, nicht zum später gespeicherten .pt-Netz.
        "model_file": str(model_path),
        # Fingerabdruck der Fabrikkonfigurationsdatei; damit wird beim Laden geprüft, ob ihr Inhalt verändert wurde.
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        # Gewichte für die globalen Produktionskosten, nicht die lernbaren Gewichte des Netzes.
        "global_weights": weights,
        # Mittelwerte der vier Zeitkennzahlen aus den Standardheuristik-Läufen; dienen zur relativen Kostenbewertung.
        "baseline_reference_values": references,
        # Einstellungen für SpineRLEnv: simulierte Zeitgrenze, reale Antwortwartezeit und maximale Eingabegrößen.
        "environment": environment,
        # Feldbeschreibung von context, entities und candidates; keine tatsächlichen Zustandsdaten oder Zahlenarrays.
        "observation_schema": observation_schema(),
    }




# Prüft beim Erstellen einer Trainingsumgebung oder Laden eines Netzes, ob Fabrikdatei, Eingabeschema, RL-Einstellungen und Bewertung zum gespeicherten Kontext passen.
# Gibt den Fabrikdateipfad, die geprüfte globale Bewertung und die geprüften Umgebungseinstellungen zurück.
def validate_training_context(
    context: Mapping,
    model_file: str | Path | None = None,
    env_config: Mapping | None = None,
) -> tuple[Path, GlobalSimulationEvaluation, dict]:
    """Prüft Dateihash, Features und Einstellungen eines gespeicherten Modells."""
    version = context.get("schema_version")
    if isinstance(version, bool) or version != 6:
        raise ValueError("Die Beobachtungskodierung verwendet Schema 6: Restanzahlen stehen nur noch je Route. Ältere Modelle bitte neu trainieren.")
    saved_schema = context.get("observation_schema")
    if not isinstance(saved_schema, dict):
        raise ValueError("Die gespeicherte Beschreibung der Netzeingaben fehlt oder ist kein Dictionary.")
    # Die Feldreihenfolge bestimmt die Reihenfolge der Zahlen in der Netzeingabe.
    if json.dumps(saved_schema, ensure_ascii=True) != json.dumps(observation_schema(), ensure_ascii=True):
        raise ValueError("Felder, Datentypen oder Feldreihenfolge des RL-Checkpoints weichen vom Quellcode ab.")
    try:
        saved_config = dict(context["environment"])
        # Ältere Manifeste bleiben ladbar, ohne ihr ehemaliges Entscheidungslimit zu reaktivieren.
        saved_config.pop("max_decisions", None)
        if set(saved_config) != set(_ENVIRONMENT_DEFAULTS):
            raise ValueError("Der Checkpoint-Kontext muss alle Environment-Einstellungen enthalten.")
        saved_config = _environment_config(saved_config)
        saved_model = context["model_file"]
        if not isinstance(saved_model, str) or not Path(saved_model).is_absolute():
            raise ValueError("Der Checkpoint-Kontext muss den aufgelösten absoluten Modellpfad enthalten.")
        selected_model = saved_model
        if model_file is not None:
            selected_model = model_file
        model_path = _resolve_model_path(selected_model)
    except (KeyError, TypeError) as error:
        raise ValueError("Die Modell-/Environment-Konfiguration des Checkpoints ist unvollständig.") from error
    if env_config is not None:
        requested_config = dict(saved_config)
        requested_config.update(env_config)
        if saved_config != _environment_config(requested_config):
            raise ValueError("Die RL-Checkpoint-Einstellungen weichen vom angeforderten Environment ab.")
    if hashlib.sha256(model_path.read_bytes()).hexdigest() != context.get("model_sha256"):
        raise ValueError("Der Modell-SHA256 des RL-Checkpoints weicht von der aktuellen Datei ab.")
    evaluation = evaluation_from_context(context)
    return model_path, evaluation, saved_config





class EpisodeSeedWrapper(gym.Wrapper):

    def __init__(
        self, env: gym.Env, seeds: Iterable[int], worker_number: int = 0,
        *, use_supplied_seed: bool = False,
    ):
        super().__init__(env)
        
        
        self.seeds = _validated_seeds(seeds)
        if isinstance(worker_number, bool) or not isinstance(worker_number, Integral) or worker_number < 0:
            raise ValueError("Die Worker-Nummer muss eine nichtnegative ganze Zahl sein.")
        self.worker_number = int(worker_number)
        self.episode_index = 0
        if not isinstance(use_supplied_seed, bool):
            raise ValueError("use_supplied_seed muss True oder False sein.")
        self.use_supplied_seed = use_supplied_seed

    # Wählt den nächsten Trainings-Seed zyklisch aus der Liste und startet damit über die innere RL-Umgebung eine neue Episode.
    # Beispiel: self.seeds = (10, 20, 30).
    # Worker 0: Episode 1 mit Seed 10, Episode 2 mit Seed 20, Episode 3 mit Seed 30, danach wieder 10.
    # Worker 1: Episode 1 mit Seed 20, Episode 2 mit Seed 30, Episode 3 mit Seed 10, danach wieder 20.
    # episode_index wird in step() am Episodenende erhöht, nicht hier in reset().
    def reset(self, *, seed=None, options=None):
        if self.use_supplied_seed and seed is not None:
            # Dreamer ordnet Seeds zentral den Episoden zu, unabhängig vom Worker-Tempo.
            episode_seed = _validated_seeds((seed,))[0]
        else:
            episode_seed = self.seeds[(self.worker_number + self.episode_index) % len(self.seeds)]
        
        
        observation, info = self.env.reset(seed=episode_seed, options=options)
        return observation, info

    # Leitet die Aktion weiter, zählt beendete Episoden und meldet Zeitlimitabbrüche für das Training als endgültig beendet.
    def step(self, action):
        
        
        observation, reward, terminated, truncated, info = self.env.step(action)
        
        
        if terminated or truncated:
            self.episode_index += 1
        
        
        if truncated:
            info = dict(info)
            info["training_limit_terminated"] = True
            terminated = True
            truncated = False
        return observation, reward, terminated, truncated, info


# Speichert Fabrikdatei, Bewertung, RL-Einstellungen, Trainings-Seeds und Worker-Nummer.
# Erst der Aufruf creator() über __call__() erzeugt SpineRLEnv und gibt einen EpisodeSeedWrapper zurück.
# Dieser Wrapper enthält die RL-Umgebung, die Seeds, die Worker-Nummer und den Episodenzähler.
# Eine Episode startet erst mit reset(); ein Worker-Prozess wird hier nicht gestartet.
@dataclass(frozen=True)
class EnvironmentCreator:
    """Erstellt eine Trainingsumgebung mit den gespeicherten Einstellungen."""

    model_file: str | Path
    evaluation_context: dict
    env_config: dict
    seeds: tuple[int, ...] = (1,)
    worker_number: int = 0
    compact_info: bool = True
    use_supplied_seed: bool = False

    def __call__(self):
        from .SpineRLEnv import SpineRLEnv

        model_path, evaluation, config = validate_training_context(
            self.evaluation_context, self.model_file, self.env_config,
        )
        environment = SpineRLEnv(
            model_path, evaluation, include_debug_info=not self.compact_info, **config,
        )
        environment = EpisodeSeedWrapper(
            environment,
            self.seeds,
            self.worker_number,
            use_supplied_seed=self.use_supplied_seed,
        )
        return environment
