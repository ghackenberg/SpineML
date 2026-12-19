# Kalibrierung der simulierten RL-Zeitgrenze

Für **neue Trainingsläufe** wird die Simulationszeitgrenze aus vollständigen
CPU-Läufen der Standardheuristik abgeleitet. Standard sind die zehn Baseline-Seeds
31–40. Die Referenzläufe erzeugen gleichzeitig die unveränderten Zeitreferenzen
für die globale Kostenbewertung; dafür sind keine neuronalen Netze und kein
Training erforderlich.

## Regel und Aussagegrenze

Die Grenze in simulierten Stunden ist:

```text
max_simulation_time = ceil(max(tatsächliche Simulationsendzeit je Seed) * Sicherheitsfaktor)
```

Der Standardfaktor `2.0` bedeutet **+100 % Reserve** gegenüber der längsten
beobachteten Endzeit. Er ist mit `--limit-safety-factor` konfigurierbar, muss aber
endlich und größer als 1 sein. Mindestens zwei verschiedene Seeds sind
erforderlich; doppelte Seeds werden abgelehnt. Zehn Läufe sind der Standard,
keine statistische Garantie für unbekannte Seeds oder andere Steuerungen.

Gemessen wird die tatsächliche Endzeit der Salabim-Umgebung (`env.now()`), nicht
die globale Kennzahl `makespan`. Bei unvollständiger Produktion kann `makespan`
lediglich den letzten bereits abgeschlossenen Job beschreiben. Für die
Kalibrierung werden nur vollständige, gültige Standardheuristik-Läufe verwendet;
fehlerhafte oder unvollständige Läufe liefern keinen erfolgreichen Bericht.

Die Regel ist eine nachvollziehbare Sicherheitsreserve, kein Beweis, dass jede
RL-Policy innerhalb dieser Zeit fertig wird. Eine unproduktive Policy kann auch
die kalibrierte Grenze erreichen. Es wird **keine feste Entscheidungsgrenze**
eingeführt; `decision_count` bleibt ein Zähler, keine Abbruchbedingung.

## Nur Referenzen und Bericht berechnen

Im Projektverzeichnis, beispielsweise mit der vorhandenen Python-Umgebung:

```powershell
.\.venv-reinforce\Scripts\python.exe sources/tools/calibrate_rl_limits.py --output rl_runs/limit_calibration_20261219.json
```

Optional können Fabrikkonfiguration, Seeds und Reserve ausdrücklich gewählt
werden. Ohne `--model` stammt die Fabrikkonfiguration aus
`load_app_configuration()`; die Baseline-Seeds bleiben standardmäßig 31–40.

```powershell
.\.venv-reinforce\Scripts\python.exe sources/tools/calibrate_rl_limits.py --model sources/examples/normal/example-5.py --baseline-seeds 31 32 33 34 35 36 37 38 39 40 --limit-safety-factor 2 --output rl_runs/limit_calibration_example5.json
```

Das Werkzeug führt ausschließlich CPU-Referenzläufe mit der Standardheuristik
aus: Es lädt kein trainiertes Netz, startet kein Netztraining und verwendet kein CUDA. Es
benötigt die Simulationspakete und Gymnasium (`pip install -e ".[rl]"`), nicht
PyTorch oder Tianshou. Pro Seed erscheint eine Fortschrittsmeldung, am Ende die
berechnete Grenze in simulierten Stunden.

`--output` muss eine **neue `.json`-Datei** außerhalb von `trained_models` sein.
Vorhandene Dateien, Verzeichnisse, Modelle und Manifeste werden nicht
überschrieben. Der Bericht wird erst nach erfolgreicher Kalibrierung exklusiv
angelegt; ein zwischenzeitlich entstandenes Ziel wird ebenfalls nicht ersetzt.

Der JSON-Bericht enthält `status = "finished"`, den absoluten Fabrikpfad samt
SHA-256-Dateihash, Aufruf und Erstellungszeit. Unter `baseline` stehen die
Bewertungs-/Heuristikgewichte, Zeitreferenzen und Kennzahlen je Seed sowie
`limit_calibration` mit Sicherheitsfaktor, Seeds, tatsächlichen Laufstatistiken
und der abgeleiteten `max_simulation_time`. Die Laufstatistiken sind die Belege
für die gewählte Grenze; der Fabrikhash ordnet sie der Konfiguration zu.

## Training, bestehende Modelle und reale Zeitlimits

Neue Trainingsläufe verwenden diese Kalibrierung automatisch, sofern nicht
`--max-simulation-time` ausdrücklich gesetzt wird. Eine explizite Angabe bleibt
eine manuelle Grenze in **simulierten Stunden** und hat Vorrang. Die
Baseline-Seeds neuer Trainings sind standardmäßig ebenfalls 31–40.

Das separate Berichtswerkzeug ändert keine Trainingskontexte, Manifeste oder
Gewichtsdateien. Bestehende Modelle, `--resume` und ihre Auswertungen behalten
die gespeicherte Simulationsgrenze; sie werden nicht nachträglich neu
kalibriert. Eine Änderung alter Grenzen benötigt eine getrennte Studie und
eine nachvollziehbare Auswertung, keine stille Anpassung vorhandener Daten.

Davon unabhängig bleibt die **120 reale Sekunden** betragende Antwortwartezeit
der RL-Umgebung. Das im bisherigen Pilot ausdrücklich konfigurierte
**1.800-Sekunden-Gesamtbudget** eines Evaluatorprozesses wird ebenfalls nicht
angepasst; es ist kein Standardwert für jeden Auswertungsaufruf. Ein solches
Prozessbudget gilt für den ganzen Evaluator einschließlich seiner Seeds und
Referenzsteuerungen, nicht je Seed. Die Kalibrierung der Simulationszeit leitet
keine realen Zeitbudgets ab und erhöht sie nicht.

## Tatsächlich ausgeführte Kalibrierung vom 19. Dezember 2026

Für `sources/examples/normal/example-5.py` wurden die zehn Seeds 31–40 neu
mit der Standardheuristik simuliert. Alle zehn Läufe schlossen sämtliche
24 Jobs ab; die Kalibrierung benötigte insgesamt rund 233,46 reale Sekunden.

| Messung | Ergebnis |
| --- | ---: |
| Kürzeste tatsächliche Simulationsendzeit | 715 h |
| Längste tatsächliche Simulationsendzeit | 811 h |
| Sicherheitsfaktor | 2,0 (+100 % Reserve) |
| Abgeleitete Grenze: `ceil(811 × 2)` | **1.622 simulierte Stunden** |

Die längste Produktionskennzahl `makespan` beträgt dagegen rund 809,07 h.
Maßgeblich für die Grenze ist die tatsächliche Endzeit 811 h, nicht diese
Kennzahl. Sämtliche Produktionskennzahlen je Seed stimmen innerhalb von
`1e-8` mit den gespeicherten Heuristik-Referenzen von `mc_101` überein.

Der vollständige lokale Messbericht liegt unter
`rl_runs/limit_calibration_20261219.json`. Sein SHA-256 lautet:

```text
f142ededbd1d02809f4a83c2ec2a150e1cd7eb378cd35c1b45d88d861aab8854
```

Die Übernahme in eine neue `EnvironmentCreator`-/`SpineRLEnv`-Instanz wurde
ohne Start einer Trainingsepisode geprüft: 1.622 h. Der gespeicherte Kontext
von `mc_101` bleibt bei 10.000 h. Alle 45 veröffentlichten Gewichtsdateien und
die alten Pilotbelege sind unverändert. Die vollständige Testsuite besteht
mit damals 99 Tests; für diese reine Kalibrierung wurde kein neues Netz trainiert.
Danach wurde der getrennte 50-Episoden-Pilot mit der kalibrierten Grenze
trainiert und [stochastisch ausgewertet](STOCHASTIC_VALIDATION_20261220.md).
Die [Übergabe für den anderen PC](NEW_PC_SETUP.md) beschreibt den noch nicht
gestarteten neuen 1000-Episoden-Lauf.
