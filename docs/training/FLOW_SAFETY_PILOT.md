# Frischer Pilot nach der Pufferabsicherung

Dieser begrenzte Entwicklungslauf prüft, ob ein neu trainiertes Netz mit der
gemeinsamen [Pufferabsicherung](FLOW_SAFETY.md) produktiver entscheidet.
Die alten Netzgewichte werden nicht weitertrainiert oder überschrieben.

**Tatsächlicher lokaler Abschlussstand:** Der geplante 24er-Pilot wurde nicht
vollständig abgeschlossen, sondern auf Wunsch gestoppt. Der letzte dauerhafte
Checkpoint enthält 20 gelernte Episoden. Die lokalen Überwachungs- und
Fortsetzungsversuche sind kein Startrezept für einen anderen PC. Für den neuen
1.000er-Lauf gilt die [aktuelle Chat-Übergabe](NEXT_CHAT_MC1000.md).

## Festgelegter Ablauf

1. Standardheuristik mit den Simulations-Seeds 31 bis 40 neu ausführen.
2. Aus diesen vollständigen Läufen die vier Zeitreferenzen neu berechnen.
   Die Zeitgrenze ist `ceil(längste Simulationsendzeit × 2)`.
   Unvollständige Kalibrierläufe erlauben keinen Trainingsstart.
3. Ein frisches Actor-Netz mit Netz-Seed 201 trainieren: insgesamt 24 Episoden,
   zwei CPU-Worker, zwei vollständige Episoden je Sammlung, Minibatchgröße 64,
   Lernrate 0.0001, Gamma 1 und keine Return-Baseline.
4. Nach 8, 16 und 24 Trainingsepisoden deterministisch auf den
   **Entwicklungs-Seeds 41 und 42** auswerten. Während des Trainings bleibt die
   Aktionsauswahl stochastisch. Es gibt keine automatische Auswahl des besten
   Netzstands oder Erweiterung des Lernbudgets anhand dieser Ergebnisse.

Die progressive Warte-Strafe bleibt unverändert: Grundbetrag 0.0001,
Multiplikator höchstens 10. Warten bleibt ein gültiger Kandidat. Die
globalen Bewertungsgewichte und die Netzarchitektur werden nicht verändert.
Die Trainings-Seeds sind 1 bis 30; die endgültigen Test-Seeds 91 bis 100
werden in diesem Pilot nicht ausgeführt.

Die Änderungen von Generator und Referenzen bedeuten, dass dieser Lauf
**kein kontrollierter A/B-Vergleich mit historischen Netzberichten** ist.

## Sicherungen und Prüfungen

- Alle Python-Quellen unter `sources/`, die Fabrikdatei und geschützte alte
  Modelle werden mit Prüfsummen erfasst und während des Piloten kontrolliert.
- Die neu erstellten Referenzdaten und der Trainingskontext werden ebenfalls
  gegen spätere Änderungen geprüft.
- Nach jeder vollständig gelernten Sammlung wird ein fortsetzbarer
  `training_checkpoint.pt` innerhalb des neuen Pilotordners aktualisiert.
- Die Zwischenstände `pilot_ep_008.pt`, `pilot_ep_016.pt` und
  `pilot_ep_024.pt` sind separate Vorhersagenetze und werden nicht überschrieben.
- Jede Entwicklungsprüfung lädt eine solche Kopie in einem getrennten
  Prozess. Das Training pausiert dabei. Zufallszustände, Netzgewichte,
  Optimierer, Modus und Lernzähler des Trainings müssen danach unverändert sein.

Eine einzelne Entwicklungsprüfung hat einen realen Watchdog von 180 Sekunden
und einen Diagnose-Präfix von höchstens 2500 externen Entscheidungen.
Diese Grenzen sind **keine neuen Episodenlimits**. Wird die Diagnose vorher
gestoppt, bleibt das Ergebnis ausdrücklich unvollständig; es erhält weder
einen erfolgreichen Abschluss noch einen gültigen Kostenmittelwert.

Die Heuristikkalibrierung ist auf 900 reale Sekunden begrenzt, das Training
einschließlich Zwischenprüfungen auf 1800 Sekunden. Ein Phasenfehler oder
Phasen-Watchdog führt zu einem Fehlerbericht, nicht zur automatischen
Fortsetzung. Gestoppt werden nur die eigenen gestarteten Prozesse.

## Aufruf und Dateien

Der lokale Pilot wird mit dem vorhandenen Trainings-Python gestartet:

```powershell
.\.venv-reinforce\Scripts\python.exe sources/tools/run_flow_safety_pilot.py `
  --output rl_runs/experiments/NEUER_EINDEUTIGER_PILOTORDNER
```

Der Ordner muss neu sein. Dieser lokale Diagnose-Runner prüft auch die
vorhandenen historischen Dateien von `mc_201` und des bisherigen progressiven
Piloten; er ist deshalb kein allgemeiner Installationsbefehl für einen anderen PC.

Wichtige Dateien im Ergebnisordner:

| Datei | Inhalt |
| --- | --- |
| `pilot_plan.json` | Vorab festgelegtes Budget, Seeds, Einstellungen und Quelltext-Prüfsummen |
| `baseline_report.json` | Neue Heuristikmessungen, Referenzwerte und Zeitkalibrierung |
| `manifest.json` | Einstellungen des frischen Trainingslaufs |
| `training_episodes.jsonl` | Abschluss, Kennzahlen und freiwilliges Warten jeder Trainingsepisode |
| `collection_history.jsonl` | Verlustwert, Adam-Schritte und Sammelfortschritt |
| `development_ep…_seed….json` | Einzelne deterministische Entwicklungsprüfung |
| `evaluation_isolation_checks.jsonl` | Unveränderter Trainingszustand nach den Prüfungen |
| `pilot_report.json` | Zusammenfassung nach regulärem Ende des gesamten Piloten |
| `finished.json` / `failed.json` | Tatsächlicher Abschlussstatus des Supervisors |

Die Zwischenprüfungen müssen von abgeschlossenen Simulationen unterschieden
werden. Ein fertiger Trainingsprozess allein bedeutet noch nicht, dass die
deterministische Steuerung alle Jobs zuverlässig fertigstellt.
