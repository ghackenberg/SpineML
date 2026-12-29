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
from ....SimulationExecution.FactoryLoader import _resolve_model_path
from ....SimulationExecution.FactoryIdentity import model_file_matches
from .RLObservationEncoder import (
    CAPACITY_NAMES,
    observation_capacities,
    observation_schema,
)
from .RLReward import RLReward


_ENVIRONMENT_DEFAULTS = {
    # Fallback für direkte API-Nutzung/alte Kontexte; neue Trainings überschreiben ihn durch die Heuristikkalibrierung.
    "max_simulation_time": 10_000.0,
    "response_timeout": 120.0,  # Höchstens 120 reale Sekunden auf Nachricht oder Threadende warten; bei Erfolg sofort weiter.
    "cost_version": "production_v3",
    "training_wait_weight": None,
    "unfinished_job_weight": 20.0,
    "time_limit_penalty": 30.0,
}


for capacity_name in CAPACITY_NAMES:

    _ENVIRONMENT_DEFAULTS[capacity_name] = None


def load_app_configuration() -> dict:


    app_path = Path(__file__).resolve().parents[4] / "apps" / "web_app.py"


    configuration = runpy.run_path(str(app_path), run_name="__mp_main__")

    evaluation = configuration["_global_evaluation"]()


    return {
        # Dateiname der Fabrikkonfiguration, z. B. "example_5.py"; lädt die Fabrik hier noch nicht.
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


def _checked_limit_safety_factor(value) -> float:
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value <= 1):
        raise ValueError("Der Sicherheitsfaktor für die Zeitgrenze muss endlich und größer als 1 sein.")
    return float(value)


def calibrated_simulation_time_limit(run_statistics: Iterable[Mapping], *, safety_factor=2.0) -> dict:
    """Leitet aus vollständigen Heuristikläufen eine Zeitgrenze mit dokumentierter Reserve ab."""
    factor = _checked_limit_safety_factor(safety_factor)
    records = []
    for source in run_statistics:
        if not isinstance(source, Mapping):
            raise ValueError("Die Zeitkalibrierung benötigt Messdaten vollständiger Heuristikläufe.")
        seed = _validated_seeds((source.get("seed"),))[0]
        unfinished = source.get("unfinished_jobs")
        if (source.get("completed") is not True or isinstance(unfinished, bool)
                or not isinstance(unfinished, Integral) or unfinished != 0):
            raise ValueError("Unvollständige Heuristikläufe dürfen keine Zeitgrenze kalibrieren.")
        end_time = source.get("simulation_end_time")
        elapsed = source.get("elapsed_seconds")
        for name, value in (("simulation_end_time", end_time), ("elapsed_seconds", elapsed)):
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < 0):
                raise ValueError(f"Ungültiger Messwert {name} für die Zeitkalibrierung.")
        records.append({"seed": seed, "simulation_end_time": float(end_time),
                        "elapsed_seconds": float(elapsed), "completed": True, "unfinished_jobs": 0})
    seeds = []
    for record in records:
        seeds.append(record["seed"])
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("Die automatische Zeitgrenze benötigt mindestens zwei unterschiedliche Heuristik-Seeds.")
    end_times = []
    for record in records:
        end_times.append(record["simulation_end_time"])
    maximum = max(end_times)
    scaled_limit = maximum * factor
    if not math.isfinite(scaled_limit) or maximum <= 0:
        raise ValueError("Aus den Simulationsendzeiten kann keine endliche positive Zeitgrenze berechnet werden.")
    # env.run(till=...) erwartet einen absoluten Zeitpunkt; kein Mittelwert und keine Makespan-Dauer.
    limit = float(math.ceil(scaled_limit))
    return {
        "method": "ceil(max(simulation_end_time) * safety_factor)",
        "time_unit": "hours", "seeds": seeds, "sample_count": len(records),
        "safety_factor": factor, "observed_min_simulation_end_time": min(end_times),
        "observed_max_simulation_end_time": maximum, "max_simulation_time": limit,
        "run_statistics": records,
        "interpretation": "Empirische Sicherheitsgrenze mit Reserve, keine garantierte Laufzeitobergrenze.",
    }


# Berechnet Zeitreferenzen aus vollständigen Heuristikläufen und optional die Episodenzeitgrenze aus deren längster Endzeit plus Reserve.
def calibrate_references(
    model_file: str | Path,
    seeds: Iterable[int],
    *,
    global_evaluation: GlobalSimulationEvaluation | None = None,
    progress: Callable[[int], None] | None = None,
    limit_safety_factor: float | None = 2.0,
) -> tuple[GlobalSimulationEvaluation, dict]:


    from ...HeuristicPolicy.HeuristicPolicyFactory import HeuristicPolicyFactory
    from ....SimulationExecution.FactoryLoader import load_layout_and_scenario
    from ....SimulationExecution.SimulationRunner import SimulationRunner


    seeds = _validated_seeds(seeds)
    if len(set(seeds)) != len(seeds):
        raise ValueError("Heuristik-Seeds dürfen keine Duplikate enthalten.")
    if limit_safety_factor is not None:
        limit_safety_factor = _checked_limit_safety_factor(limit_safety_factor)
        if len(seeds) < 2:
            raise ValueError("Die automatische Zeitgrenze benötigt mindestens zwei unterschiedliche Heuristik-Seeds.")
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
    run_statistics = []

    for seed in seeds:
        if progress is not None:
            progress(seed)
        metrics_by_seed.append(runner.run_policy(policy_factory(seed), seed))
        run_statistics.append(dict(runner.last_run_statistics))


    references = evaluation.calculate_baseline_reference_values(metrics_by_seed)


    RLReward(evaluation)  # Dieselben positiven Referenzen wie im Environment prüfen.


    metric_reports = []
    for seed, metrics in zip(seeds, metrics_by_seed):
        metric_reports.append({"seed": seed, "metrics": asdict(metrics)})


    report = {
        "seeds": list(seeds),
        "reference_values": references,
        "global_weights": asdict(evaluation.weights),
        "heuristic_weights": asdict(policy_factory.weights),
        "metrics_by_seed": metric_reports,
        "elapsed_seconds": perf_counter() - started_at,
        "run_statistics": run_statistics,
    }
    if limit_safety_factor is not None:
        report["limit_calibration"] = calibrated_simulation_time_limit(
            run_statistics, safety_factor=limit_safety_factor,
        )
    return evaluation, report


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
        # Alte Modelle ohne Warteabzug bleiben ladbar; die frühere Strafregel gibt es nicht mehr.
        penalty = config.pop("voluntary_wait_penalty", 0.0)
        if isinstance(penalty, bool) or not isinstance(penalty, (int, float)) or penalty != 0:
            raise ValueError("Modelle mit freiwilligem Warteabzug werden nicht mehr unterstützt.")
        config.pop("voluntary_wait_penalty_mode", None)
        config.pop("voluntary_wait_penalty_cap", None)
        unknown = set(config) - set(values)
        if unknown:
            raise ValueError(f"Unbekannte RL-Environment-Einstellungen: {sorted(unknown)}")
        values.update(config)

    if values["cost_version"] == "legacy":
        raise ValueError("Die alte Reward-Version 'legacy' mit pauschalem Abbruchreward wurde entfernt.")
    if values["cost_version"] not in ("completion_v2", "production_v3"):
        raise ValueError("Unbekannte Kostenversion für das RL-Environment.")


    # 2. Prüft Kapazitäten: ganze Zahlen, kein True/False, Untergrenze einhalten.
    for name in CAPACITY_NAMES:
        value = values[name]
        # Kandidatenplätze mindestens 1; andere Kapazitäten dürfen 0 sein.
        if name == 'max_actions':
            minimum = 1
        else:
            minimum = 0
        if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
            raise ValueError(f"{name} muss eine ganze Zahl ab {minimum} sein.")
        values[name] = int(value)


    # 3. Prüft Zeitwerte: int/float, kein True/False, endlich und größer als 0.
    for name in ("max_simulation_time", "response_timeout"):
        value = values[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} muss endlich und positiv sein.")
        values[name] = float(value)

    for name in ("unfinished_job_weight", "time_limit_penalty"):
        value = values[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} muss endlich und nichtnegativ sein.")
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
        from ....SimulationExecution.FactoryLoader import load_layout_and_scenario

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
        # Nur die lokale Kopie ergänzen: alte signierte Kontexte bleiben unverändert.
        # Fehlende Version bezeichnet einen alten Lauf, nicht das heutige Kosten-Training.
        saved_config.setdefault("cost_version", "legacy")
        saved_config.setdefault("training_wait_weight", None)
        saved_config.setdefault("unfinished_job_weight", 20.0)
        saved_config.setdefault("time_limit_penalty", 30.0)
        legacy_fields = {"voluntary_wait_penalty", "voluntary_wait_penalty_mode", "voluntary_wait_penalty_cap"}
        if set(saved_config) - legacy_fields != set(_ENVIRONMENT_DEFAULTS):
            raise ValueError("Der Checkpoint-Kontext muss alle Environment-Einstellungen enthalten.")
        saved_config = _environment_config(saved_config)
        saved_model = context["model_file"]
        if not isinstance(saved_model, str) or not saved_model.strip() or "\x00" in saved_model:
            raise ValueError("Der Checkpoint-Kontext muss einen gültigen Modellpfad enthalten.")
        # Veröffentlichte Modelle können einen relativen, portablen Pfad enthalten.
        # Ein explizites --model wählt die lokale Datei; ihr SHA256 bleibt Pflicht.
        if model_file is None and not Path(saved_model).is_absolute():
            raise ValueError("Ein relativer gespeicherter Modellpfad benötigt eine explizite lokale Datei über --model.")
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
    if not model_file_matches(model_path, context.get("model_sha256")):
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
