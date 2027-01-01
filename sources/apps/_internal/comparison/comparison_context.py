"""Gemeinsame Vergleichsbedingungen ohne Abhängigkeit von einem Netzexport."""

from copy import deepcopy
from dataclasses import asdict, fields
import json
import math
from pathlib import Path

from SpineML.GlobalEvaluation.GlobalSimulationEvaluation import GlobalSimulationMetrics, GlobalSimulationWeights
from SpineML.SimulationExecution.FactoryIdentity import model_file_matches


REFERENCE_NAMES = ("makespan", "total_tardiness", "total_transport_time", "tool_change_time")


def default_comparison_settings():
    """Liest dieselben Vorgaben wie die Weboberfläche; startet keine Berechnung."""
    from apps import web_app

    return {
        "global_weights": asdict(web_app._global_evaluation().weights),
        "reference_seeds": list(web_app.SEEDS),
        "test_seeds": list(web_app.TEST_SEEDS),
        "max_simulation_time": float(web_app.MAX_SIMULATION_TIME),
    }


def _positive_number(value, name):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value <= 0):
        raise ValueError(f"{name} muss positiv und endlich sein.")
    return float(value)


def checked_context(value, factory, *, allow_pending=False):
    """Prüft Fabrikidentität, Kostengewichte, Referenzen und endliche Grenzen."""
    if not isinstance(value, dict):
        raise ValueError("Die gemeinsamen Bewertungsbedingungen fehlen.")
    try:
        result = json.loads(json.dumps(value, allow_nan=False))
    except (TypeError, ValueError) as error:
        raise ValueError("Die Bewertungsbedingungen müssen endliches JSON enthalten.") from error
    factory = Path(factory).resolve()
    if not factory.is_file() or not model_file_matches(factory, result.get("model_sha256")):
        raise ValueError("Die Bewertungsbedingungen gehören zu einer anderen Fabrik.")
    result["model_file"] = str(factory)
    weights = result.get("global_weights")
    names = {field.name for field in fields(GlobalSimulationWeights)}
    if not isinstance(weights, dict) or set(weights) != names:
        raise ValueError("Die globalen Bewertungsgewichte sind unvollständig.")
    for name, value in weights.items():
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value < 0):
            raise ValueError(f"Das globale Gewicht {name} muss endlich und nichtnegativ sein.")
    if not any(weights.values()):
        raise ValueError("Mindestens ein globales Bewertungsgewicht muss positiv sein.")
    references = result.get("baseline_reference_values")
    if references is None and allow_pending:
        pass
    elif not isinstance(references, dict) or set(references) != set(REFERENCE_NAMES):
        raise ValueError("Die vier gemeinsamen Zeitreferenzen fehlen.")
    else:
        for name in REFERENCE_NAMES:
            _positive_number(references[name], f"Zeitreferenz {name}")
    environment = result.get("environment")
    if not isinstance(environment, dict):
        raise ValueError("Die gemeinsamen Umgebungseinstellungen fehlen.")
    for name in ("max_simulation_time", "response_timeout"):
        _positive_number(environment.get(name), name)
    if environment.get("cost_version") not in ("production_v3", "completion_v2", "legacy"):
        raise ValueError("Das gemeinsame Kostenformat ist unbekannt.")
    return result


def independent_context(factory, model_sha256, *, provenance=None):
    """Erstellt nur Daten: gespeicherte Heuristikreferenzen oder offene Kalibrierung."""
    defaults = None
    if provenance is not None:
        configuration = provenance.get("configuration")
        if not isinstance(configuration, dict):
            raise ValueError("Für das Heuristikergebnis fehlen die Bewertungsbedingungen.")
        context = {
            "model_file": str(Path(factory).resolve()),
            "model_sha256": configuration.get("model_sha256"),
            "global_weights": deepcopy(configuration.get("global_weights")),
            "baseline_reference_values": deepcopy(provenance.get("baseline_reference_values")),
            "environment": {"max_simulation_time": configuration.get("max_simulation_time"),
                            "response_timeout": 120.0, "cost_version": "production_v3"},
        }
        context = checked_context(context, factory)
        seeds = configuration.get("test_seeds")
        if seeds is None:
            defaults = default_comparison_settings()
            seeds = defaults["test_seeds"]
        return context, list(seeds), None
    defaults = default_comparison_settings()
    context = {
        "model_file": str(Path(factory).resolve()), "model_sha256": model_sha256,
        "global_weights": deepcopy(defaults["global_weights"]),
        "baseline_reference_values": None,
        "environment": {"max_simulation_time": defaults["max_simulation_time"],
                        "response_timeout": 120.0, "cost_version": "production_v3"},
    }
    context = checked_context(context, factory, allow_pending=True)
    preparation = {"seeds": list(defaults["reference_seeds"]),
                   "max_simulation_time": context["environment"]["max_simulation_time"]}
    return context, list(defaults["test_seeds"]), preparation


def checked_reference_metrics(value, seeds):
    """Übernimmt nur vollständige, endliche Messungen der vorgesehenen Seeds."""
    if not isinstance(value, dict):
        raise ValueError("Die gespeicherten Vergleichsreferenzläufe sind ungültig.")
    allowed = {str(seed) for seed in seeds}
    if any(key not in allowed for key in value):
        raise ValueError("Die gespeicherten Referenzläufe enthalten unbekannte Seeds.")
    result = {}
    for seed, source in value.items():
        if not isinstance(source, dict):
            raise ValueError("Die gespeicherten Referenzkennzahlen sind ungültig.")
        try:
            metrics = GlobalSimulationMetrics(**source)
        except (TypeError, ValueError) as error:
            raise ValueError("Die gespeicherten Referenzkennzahlen sind ungültig.") from error
        for name, number in asdict(metrics).items():
            if (isinstance(number, bool) or not isinstance(number, (int, float))
                    or not math.isfinite(number) or number < 0):
                raise ValueError(f"Die Referenzkennzahl {name} ist ungültig.")
            if name not in REFERENCE_NAMES and type(number) is not int:
                raise ValueError(f"Die Referenzkennzahl {name} muss eine ganze Anzahl sein.")
        if (metrics.total_jobs < 1
                or metrics.unfinished_jobs != 0 or metrics.completed_jobs != metrics.total_jobs):
            raise ValueError("Nur vollständig beendete Fabrikläufe dürfen als Referenz übernommen werden.")
        result[seed] = asdict(metrics)
    return result
