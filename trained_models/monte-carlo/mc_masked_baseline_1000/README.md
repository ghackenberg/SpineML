# Monte Carlo mit Aktionsmaske und Return-Baseline

Das trainierte Netz liegt in `model.pt`. Die Datei `training_checkpoint.pt` enthält zusätzlich den Optimierungsstand und die Zufallszustände. Die zehn Checkpoints wurden alle 100 Episoden gespeichert. Die JSONL-Dateien enthalten 1.000 Episoden und 500 Lernschritte mit jeweils zwei Episoden.

Der Actor verwendet einen Kopf und schließt freiwilliges Warten aus. Erzwungenes Warten bleibt möglich. Beide Wartegewichte sind null. REINFORCE verwendet den mittleren Gesamtreturn der vorherigen Episoden als Baseline. Die Trainingsparameter stehen in `manifest.json`.

## Entwicklungsergebnisse nach 1.000 Episoden

| Auswahl | Seed 41 | Seed 42 | Mittlere Gesamtkosten |
|---|---|---|---|
| Deterministisch | 24/24 Jobs | 24/24 Jobs | 10,637 |
| Stochastisch (Policy-Seed 501) | 24/24 Jobs | 24/24 Jobs | 11,265 |

Die Seeds 91 bis 100 bleiben für den abschließenden Vergleich reserviert. Die Ergebnisse oben stammen von den Entwicklungs-Seeds.

## Prüfung auf einem anderen PC

Im Projektordner mit eingerichteter Python-Umgebung und CUDA ausführen. Die Originalprotokolle enthalten lokale Pfade des Trainingsrechners. Der Parameter `--model` gibt die lokale Fabrikdatei an.

```powershell
$env:PYTHONPATH = (Resolve-Path sources).Path
.venv/Scripts/python.exe sources/tools/evaluate_rl_policy.py --run-dir trained_models/monte-carlo/mc_masked_baseline_1000 --model sources/examples/normal/example-5.py --seeds 41 42 --mask-wait --skip-comparisons --output rl_runs/verify_masked_1000.json
```
