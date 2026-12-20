# Konsolenprotokoll vom 20.12.2026 um 12:45:13 MEZ

Die separate Fehlerdatei war leer.

```text
Tianshou 2.0.1: REINFORCE
Referenzen aus vollständigen Standardheuristik-Läufen berechnen ...
  Baseline-Seed 31
  Baseline-Seed 32
  Baseline-Seed 33
  Baseline-Seed 34
  Baseline-Seed 35
  Baseline-Seed 36
  Baseline-Seed 37
  Baseline-Seed 38
  Baseline-Seed 39
  Baseline-Seed 40
Simulierte Zeitgrenze: 1622 Stunden (automatisch kalibriert; empirische Reserve, keine Garantie).
Schemaorientierte Netzeingabe: context, entities und candidates.
Automatische Tabellenkapazitäten: {'max_actions': 37, 'max_entities': 43, 'max_stores': 35, 'max_operations': 12, 'max_products': 8, 'max_tools': 5, 'max_config_machines': 12, 'max_corridors': 3, 'max_layouts': 1, 'max_orders': 8, 'max_scenarios': 1, 'max_jobs': 24, 'max_routes': 3024, 'max_route_steps': 3}
Tianshou REINFORCE: Ziel 1000 Episoden, davon 0 gelernt; bis zu 2 Simulationsprozessen; nach jeweils höchstens 2 Episoden lernen. Kein Wiederverwenden älterer Trainingsphasen.
Netzberechnungen auf cuda; PyTorch 2.11.0+cu128.
Trainingsstand gesichert: 0/1000 Episoden (training_checkpoint.pt).
Trainingsstand gesichert: 2/1000 Episoden (training_checkpoint.pt).
Trainingsstand gesichert: 4/1000 Episoden (training_checkpoint.pt).
Trainingsstand gesichert: 6/1000 Episoden (training_checkpoint.pt).
Trainingsstand gesichert: 8/1000 Episoden (training_checkpoint.pt).
Trainingsstand gesichert: 10/1000 Episoden (training_checkpoint.pt).
Trainingsstand gesichert: 12/1000 Episoden (training_checkpoint.pt).
```

## Auszüge vom 20.12.2026 13:07:12 MEZ

Unter rl_runs/logs liegen mc1000_201.log und run201_resume_1306.log. Beide zugehörigen .err-Dateien waren leer.

```text
Trainingsstand gesichert: 14/1000 Episoden (training_checkpoint.pt).
Trainingsstand gesichert: 16/1000 Episoden (training_checkpoint.pt).
Trainingsstand gesichert: 18/1000 Episoden (training_checkpoint.pt).
Trainingsstand gesichert: 20/1000 Episoden (training_checkpoint.pt).
Trainingsstand gesichert: 22/1000 Episoden (training_checkpoint.pt).
Trainingsstand gesichert: 24/1000 Episoden (training_checkpoint.pt).
Trainingsstand gesichert: 26/1000 Episoden (training_checkpoint.pt).
Trainingsstand gesichert: 28/1000 Episoden (training_checkpoint.pt).
Trainingsstand gesichert: 30/1000 Episoden (training_checkpoint.pt).
Trainingsstand gesichert: 32/1000 Episoden (training_checkpoint.pt).
Trainingsstand gesichert: 34/1000 Episoden (training_checkpoint.pt).
Trainingsstand gesichert: 36/1000 Episoden (training_checkpoint.pt).
Trainingsstand gesichert: 38/1000 Episoden (training_checkpoint.pt).
Training unterbrochen; aktuellen Netzstand speichern ...
Tianshou 2.0.1: REINFORCE
Vorhandenen Trainingsstand fortsetzen; keine neuen Baseline-Läufe.
Tianshou REINFORCE: Ziel 1000 Episoden, davon 38 gelernt; bis zu 2 Simulationsprozessen; nach jeweils höchstens 2 Episoden lernen. Kein Wiederverwenden älterer Trainingsphasen.
Netzberechnungen auf cuda; PyTorch 2.11.0+cu128.
Trainingsstand gesichert: 38/1000 Episoden (training_checkpoint.pt).

```
