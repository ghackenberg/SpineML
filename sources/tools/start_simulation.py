"""Startet eine Fabriksimulation mit Visualisierung und Standardheuristik."""

import argparse
import sys
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", default="example_5.py",
                        help="Fabrikdatei, z. B. example_1.py, example_2.py oder example_5.py.")
    args = parser.parse_args(argv)

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from SpineML.SimulationExecution.FactoryLoader import load_layout_and_scenario
    from SpineML.simulate import simulate

    try:
        layout, scenario = load_layout_and_scenario(args.model)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    print(f"Fabrikvisualisierung: {args.model}", flush=True)
    simulate(layout, scenario, animate=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
