"""Read-only local progress display for the progressive Monte Carlo run."""
import json
import os
from pathlib import Path
import time
import subprocess
import sys

root = Path(__file__).resolve().parent
def rows(name):
    file = run / name
    return [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()] if file.exists() else []


def show():
    global run, log
    two_head = "--two-head" in sys.argv
    logarithmic = "--logwait" in sys.argv
    baseline = logarithmic and (root / "rl_runs/mc_logwait_baseline_200/manifest.json").is_file()
    pilot = "--pilot" in sys.argv
    long_run = "--long-run" in sys.argv
    masked = "--masked" in sys.argv or pilot or long_run
    single_run = two_head or logarithmic or masked
    if masked:
        queue = {"index": 0, "log": "rl_runs/logs/masked", "state": "running",
                 "runs": [{"folder": "rl_runs/mc_masked_baseline_200", "target": 200, "penalty": 0}]}
        if long_run:
            queue["log"] = "rl_runs/logs/masked1000"
            queue["runs"][0].update(folder="rl_runs/mc_masked_baseline_1000", target=1000)
        elif pilot:
            queue["log"] = "rl_runs/logs/masked_pilot"
            queue["runs"][0]["target"] = 100
    elif logarithmic:
        queue = {"index": 0, "log": "rl_runs/logs/logwait", "state": "running",
                 "runs": [{"folder": "rl_runs/mc_logwait_200", "target": 200, "penalty": "0.00001"}]}
        if baseline:
            queue["log"] = "rl_runs/logs/logwait_baseline"
            queue["runs"][0]["folder"] = "rl_runs/mc_logwait_baseline_200"
    elif two_head:
        queue = {"index": 0, "log": "rl_runs/logs/twohead", "state": "running",
                 "runs": [{"folder": "rl_runs/mc_two_head_strong_200", "target": 200, "penalty": 1}]}
    else:
        queue = json.loads((root / "rl_runs/comparison.json").read_text())
    goal = sum(item["target"] for item in queue["runs"])
    index = queue["index"]
    run = root / queue["runs"][index]["folder"]
    log = root / queue["log"]
    lines = log.with_suffix('.log').read_text(encoding='utf-8', errors='replace').splitlines()
    errors = log.with_suffix('.err').read_text(encoding='utf-8', errors='replace').splitlines()
    episodes = rows("episodes.jsonl")
    collections = rows("collections.jsonl")
    n = len(episodes)
    target = queue["runs"][index]["target"]
    total = sum(r["target"] for r in queue["runs"][:index]) + n
    regular = sum(e['status'] == 'completed' for e in episodes)
    checks = len([p for p in run.glob('development_*.json') if '.partial.' not in p.name])
    expected_checks = 20 if long_run else 6 if pilot else 10 if masked else 8 if single_run else 4
    if baseline:
        config = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
        expected_checks = 2 * (target // config["training_settings"]["development_every"])
    if single_run:
        if (run / "training_report.json").exists() and n == target and checks == expected_checks:
            queue["state"] = "finished"
        elif any("Traceback (most recent call last)" in line for line in errors):
            queue["state"] = "stopped"
    gpu = subprocess.check_output(['nvidia-smi','--query-gpu=temperature.gpu,memory.free,utilization.gpu',
                                  '--format=csv,noheader'], text=True, creationflags=subprocess.CREATE_NO_WINDOW)
    os.system('cls')
    print('SpineML  |  Monte Carlo  |  ' + ('Action Masking | Baseline | keine Wartestrafe' if masked else 'Ein Kopf | logarithmische Wartebestrafung' if logarithmic else 'Zwei Köpfe' if two_head else 'Kostenreward'),time.strftime('%H:%M:%S'))
    seeds = [line.split()[-1] for line in lines if line.strip().startswith("Baseline-Seed ")]
    calibrated = (run / "manifest.json").exists() or any("Simulierte Zeitgrenze:" in line for line in lines)
    done = 10 if calibrated else max(0, len(seeds) - 1)
    print(f"Kalibrierung [{'#' * done}{'-' * (10-done)}]  {done}/10 Referenzläufe fertig")
    if queue["state"] == "running":
        if not calibrated and seeds:
            print(f"Referenzlauf {len(seeds)}/10 (Seed {seeds[-1]}). Training folgt automatisch.")
        elif not n:
            print("Erster Zählerstand nach zwei gemeinsam gelernten Episoden.")
    print()
    for i, item in enumerate(queue["runs"]):
        state = "fertig" if i < index or queue["state"] == "finished" else "geplant"
        if i == index and queue["state"] != "finished":
            state = "gestoppt" if queue["state"] == "stopped" else "aktueller Lauf"
        print(f"{'Neu' if single_run else 'ABC'[i]}   Wartegewicht {item['penalty']:<8}   {item['target']} Episoden   {state}")
    print(f'\nGesamt: {total}/{goal} ({100*total/goal:.1f} %)   Lauf: {n}/{target}   Offen gesamt: {goal-total}    Regulär: {regular}    Limit: {n-regular}')
    print(f'Sammlungen: {len(collections)}/{target//2}    Zwischenberichte: {checks}/{expected_checks}')
    if episodes and all(row.get("total_cost") is not None for row in episodes):
        avg = sum(row["total_cost"] for row in episodes) / n
        waits = sum(row["voluntary_wait_count"] for row in episodes) / n
        print(f"Erfolgsquote {regular/n:.1%}   Gesamtkosten Ø {avg:.5f}   Freiwilliges Warten Ø {waits:.1f}")
    if baseline or masked:
        transition = {"after_episode": 0} if masked else config["baseline_transition"]
        print(f"Return-Baseline ab Episode {transition['after_episode']+1}")
        if collections and "learning_signal" in collections[-1]:
            signal = collections[-1]["learning_signal"]
            print(f"Baseline {signal['baseline_used']:.6f}  Positive Gewichte {signal['positive']}  Negative {signal['negative']}")
    print('GPU Temperatur, freier Speicher, Auslastung:',gpu.strip())
    print('\nLetzte Meldungen')
    print('\n'.join([line.replace('/200 Episoden', f'/{target} Episoden').replace('Ziel 200', f'Ziel {target}').replace('Ziel 1000', f'Ziel {target}').replace('/1000 Episoden', f'/{target} Episoden') for line in lines[-5:]] + errors[-2:]))
    print('\nAktualisierung alle 5 Sekunden. Schließen beendet nur diese Anzeige.')


while True:
    try:
        show()
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print(error)
    time.sleep(5)

