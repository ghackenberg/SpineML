# Übergabe an den nächsten Chat: Monte Carlo mit 1.000 Episoden

Stand: 21. Dezember 2026. Branch: **Foroogh**.

## Dies dem anderen Chat geben

> Lies zuerst `docs/training/NEXT_CHAT_MC1000.md` und
> `docs/training/NEW_PC_SETUP.md`. Wir wollen auf diesem anderen PC ein
> **frisches Monte-Carlo-Training mit insgesamt 1.000 Episoden** starten.
> Generator, globale Gewichte, Netzaufbau und progressive Warte-Strafe sollen
> dabei unverändert bleiben. Prüfe Installation/GPU und die Tests.
> Ergänze und teste vor dem Langstart die unten ausdrücklich als fehlend
> gekennzeichnete strukturierte Protokollierung und die 100er-Zwischenprüfungen
> im normalen Trainingspfad. Verwende keine lokalen Pilot-/Fortsetzungsskripte.
> Danach den Lauf starten, überwachen und anhand der gespeicherten Daten
> beurteilen. Keine Erfolgsgarantie, Deadlockfreiheit oder optimale Strafhöhe
> behaupten. Keine alten Modelle oder Protokolle überschreiben.

## 1. Ziel und bisheriger tatsächlicher Stand

Das Ziel ist ein längerer Lernversuch, nicht der Nachweis, dass das Netz schon
gut steuert. Ein kurzer erfolgloser Test beweist umgekehrt auch nicht, dass
mehr Training nichts bringen kann.

- Verwendet wird **Tianshou REINFORCE / Monte Carlo**, nicht Dreamer.
- Ein gemeinsamer PyTorch-Actor bewertet die angebotenen Aktionskandidaten.
  Die Simulation bleibt Salabim auf der CPU; das Netz rechnet auf CUDA.
- Der letzte lokale Pilot wurde auf Wunsch gestoppt. Sein letzter dauerhaft
  gesicherter Stand enthält **20 gelernte Episoden / 10 Sammlungen / 246
  Adam-Schritte**. Das geplante 24-Episoden-Budget wurde **nicht** abgeschlossen.
- Der letzte vollständig beobachtete deterministische Prüflauf nach
  16 Episoden auf Simulations-Seed 41 gab alle Jobs frei, wählte danach aber
  1.570-mal `wait_main_robot`: **0/24 Jobs fertig**, Ende bei der simulierten
  Zeitgrenze. Das ist kein erfolgreicher Kostenvergleich.
- In diesem Lauf wurden tatsächlich 1,5655 Warte-Strafe abgezogen. Zusammen
  mit der Basis-Endbelohnung -1 ergab sich der Trainingsreturn -2,5655.
  Die Strafberechnung funktioniert; ihre optimale Einstellung und ein guter
  Lerneffekt sind damit nicht bewiesen.
- Ein früherer kurzer Kontrolllauf spielte 606 Entscheidungen unverändert
  nach und ersetzte dann nur fünf Hauptroboter-Wartewahlen durch angebotene
  Abholaktionen. Er schloss 24/24 Jobs ab. Das belegt die Ausführbarkeit in
  diesem Fall, ist aber keine neue trainierte Policy und kein Qualitätsnachweis.
- Lokale Pilotprozesse hatten zusätzlich technische Probleme in deren
  experimenteller Überwachung, unter anderem eine zu strikte Prüfung alter
  Prozessnummern. Diese Hilfsskripte gehören **nicht** in den Langzeitstart.

Die lokalen 20er-Gewichte, großen Laufdaten, `.venv` und privaten Word-Dateien
werden mit dieser Übergabe **nicht** übertragen. Die Übergabe sieht einen
neuen Lauf aus GitHub-Code vor. Das bereits veröffentlichte MC201 ist ein
anderer, historischer Modellstand, kein Ausgangscheckpoint dieses Versuchs.

## 2. Gemeinsame Pufferabsicherung und ihre Grenzen

Sie gilt für RL, Standardheuristik und Zufallssteuerung:

1. Der Generator bietet einen Roboter-Pick nur an, wenn der Roboter den Job
   im aktuellen Zustand anschließend regulär ablegen könnte.
2. Bereits zugesagte Place-/Process-Lieferungen reservieren freie Zielplätze,
   auch während Fahrt oder Bearbeitung. Weitere Auswahlen desselben
   Policy-Durchgangs berücksichtigen diese Zusagen ebenfalls.
3. Die Bridge prüft den gesamten Aktionssatz vor der Zustellung. Angekommene
   Jobs werden nicht als physische Belegung und Reservierung doppelt gezählt.

**Keine allgemeine Deadlockfreiheitsgarantie:** Eine hypothetische Ablage wird
beim Pick noch nicht als zukünftiges Ziel reserviert. Bis zur späteren
Place-Entscheidung kann sich die Kapazität ändern. Andere Blockadekreise
bleiben möglich. Siehe [Pufferabsicherung](FLOW_SAFETY.md).

## 3. Festzuhaltende Einstellungen

| Einstellung | Wert |
| --- | --- |
| Fabrik | `sources/examples/normal/example-5.py` |
| Gesamtziel | **1.000 Episoden insgesamt**, nicht pro Worker |
| Worker / Episoden je Sammlung | 2 / 2 insgesamt |
| Batchgröße / Lernrate | 64 / 0.0001 |
| Gamma / Return-Baseline | 1.0 / `none` |
| Netz- und Trainingszufall | Seed 201 |
| Trainings-Simulations-Seeds | 1–30, zyklisch und workerweise versetzt |
| Heuristik-/Kalibrierungs-Seeds | 31–40 |
| Entwicklungs-Seeds für Zwischenprüfungen | 41 und 42 |
| Stochastische Entwicklungsprüfung | Policy-Seed 501, beide Simulations-Seeds |
| Endgültige Test-Seeds | 91–100, **nicht** für Zwischenentscheidungen verwenden |
| Warte-Strafe | Grundbetrag 0.0001, Modus `progressive`, Obergrenze 10 |
| Zeitgrenze | Automatisch aus vollständigen Heuristikläufen, Reservefaktor 2 |

Die Strafe gilt nur für gewähltes `wait_*` trotz mindestens einer gültigen
Nicht-Warten-Alternative. Wiederholungen desselben Objekts kosten
`0.0001 * min(Wartefolge, 10)`, also höchstens 0.001 je solcher Entscheidung.
Nicht-Warten und Episodenreset setzen die Folge zurück; Entscheidungen anderer
Objekte nicht. Erzwungenes Warten bleibt straffrei. Die Strafe ist **kein
Aktionsverbot** und verändert bei der Auswertung nicht unmittelbar die Gewichte.
Details: [progressive Warte-Strafe](PROGRESSIVE_WAIT_PENALTY.md).

Keine feste Entscheidungsgrenze einführen. Keine alte Zeitgrenze von Hand
übernehmen. Historisch waren es 1622 h, nach der neuen lokalen Kalibrierung
1570 h. Auf dem anderen PC wird sie neu als
`ceil(max(Simulationsendzeiten der Heuristik) * 2)` berechnet.
Unvollständige Heuristikläufe dürfen dafür nicht verwendet werden.

## 4. Was der normale Trainingspfad kann – und was noch fehlt

**Bereits implementiert:**

- CLI-Parameter für den obigen 1.000er-Lauf und die progressive Strafe.
- Automatische Heuristikkalibrierung, vollständige On-Policy-Sammlungen und
  mitwachsender RAM-Puffer für die jeweils aktuelle Sammlung.
- Atomare vollständige Trainingssicherung nach gelernten Sammlungen.
- Manifest, abschließender Trainingsbericht sowie separate Auswertungs- und
  begrenzte Aktionsdiagnose-Werkzeuge.
- `--resume` mit unverändertem CLI-Gesamtziel, Seeds und Einstellungen.

**Noch nicht automatisch im normalen `train_rl_policy.py` vorhanden:**

- Ein dauerhaftes strukturiertes Protokoll **jeder** Trainingsepisode.
- Eine Sammlungshistorie mit Lernverlust und Adam-Schritten je Lernphase.
- Unveränderliche archivierte Zwischenstände alle 100 Episoden.
- Automatische deterministische **und** stochastische Entwicklungsprüfungen
  alle 100 Episoden einschließlich Wiederaufnahme ohne doppelte Prüfungen.
- Vollständige Aktionsprotokolle aller Trainingsschritte und Objekte.

`--checkpoint-every 1` zählt **Sammlungen**, hier jeweils zwei Episoden.
Es aktualisiert eine rollierende `training_checkpoint.pt`. Es erzeugt nicht
automatisch 100er-Archive oder Auswertungen. `--checkpoint-every 100` wäre
hier eine Sicherung alle 200 Episoden und ist **nicht** der vereinbarte Plan.
Auch `Tee-Object` allein liefert noch keine vollständigen Episodenkennzahlen.

### Arbeitsauftrag vor dem protokollierten Langstart

Die vier fehlenden Kernpunkte (Episoden-JSONL, Sammlungshistorie, 100er-Archive,
100er-Auswertungen) im **normalen** Trainingspfad ergänzen und mit kleinen
Tests prüfen. Vorhandene Methoden weiterverwenden:

- `MonteCarloModel._record_episode(...)`: Abschlussinfos und tatsächlich
  gelernte Rewards der Episode.
- `MonteCarloModel.learn(..., checkpoint_callback=...)`: Aufruf bei Episode 0
  und nach einer vollständig gelernten Sammlung.
- `tools/training_checkpoints.py`: atomare, fortsetzbare Sicherungen.
- `tools/evaluate_rl_policy.py`: eigenständige Auswertung; Standard argmax,
  mit `--stochastic` zufällige Auswahl aus der Actor-Verteilung.

Eine Zwischenprüfung soll einen unveränderlichen Netzstand laden und während
einer Trainingspause in einem eigenen Prozess laufen. Gewichte, Adam-Zustand,
Zufallszustände, Modus und Zähler des Trainings müssen danach unverändert sein.
Keine Prüfung anhand eines gerade halb gelernten Minibatches.
Nicht nach jedem Schritt historische rohe Prozessnummern als Identität prüfen.
Eigene Prozesse sauber verwalten; fremde Prozesse niemals ungefragt beenden.

Pro Trainingsepisode mindestens: Nummer, Worker, Simulations-Seed, regulärer
Abschluss/Zeitlimit/Fehler, fertige und unfertige Jobs, simulierte Endzeit,
reale Laufzeit, globale Kosten (unvollständige klar kennzeichnen),
Basis-Endbelohnung, freiwillige Warteanzahl, Straf-Einheiten, Warteabzug und
Summe der tatsächlich verwendeten Rewards. Pro Sammlung: Episodenstand,
Loss, Adam-Schritte, Checkpoint und Laufzeit.

Detaillierte Kandidaten-/Logit-/Objektprotokolle nur für auffällige begrenzte
Prüfverläufe aufzeichnen, nicht wahllos sämtliche riesigen Beobachtungsarrays.
Der vorhandene Diagnose-Trace ist ein Präfix, kein vollständiger Kostenlauf.

## 5. Vorbereitung und Startbefehl

Zuerst [NEW_PC_SETUP.md](NEW_PC_SETUP.md) für Installation, echten CUDA-Test,
`pip check`, Testsuite und kleinen Funktionstest befolgen. Die getestete
Kombination enthält Python 3.12 und CUDA-PyTorch 2.8.0+cu126; sie ist keine
Kompatibilitätszusage für jede NVIDIA-Karte. Kernpakete nicht stillschweigend
austauschen. Keine virtuelle Umgebung vom alten PC kopieren.

**Der folgende Befehl startet tatsächlich ein neues Training.** Für den
vereinbarten vollständig protokollierten Ablauf zuerst Abschnitt 4 erledigen.
Der neue Ausgabeordner darf noch keine Notizen oder anderen Dateien enthalten.

```powershell
New-Item -ItemType Directory -Force rl_runs/logs | Out-Null
$freshRun = 'rl_runs/monte_carlo_progressive_1000_NEW_PC'
$freshLog = "rl_runs/logs/mc_progressive_1000_$(Get-Date -Format 'yyyyMMdd_HHmmss').log"
.\.venv-reinforce\Scripts\python.exe -u sources/tools/train_rl_policy.py `
  --algorithm monte-carlo --device cuda `
  --model sources/examples/normal/example-5.py --output $freshRun `
  --episodes 1000 --workers 2 --episodes-per-update 2 `
  --train-seeds (1..30) --baseline-seeds (31..40) `
  --evaluation-seeds (91..100) --seed 201 `
  --batch-size 64 --learning-rate 0.0001 --gamma 1 --baseline-mode none `
  --voluntary-wait-penalty 0.0001 --voluntary-wait-penalty-mode progressive `
  --voluntary-wait-penalty-cap 10 --limit-safety-factor 2 --checkpoint-every 1 `
  2>&1 | Tee-Object -FilePath $freshLog
```

Auf neue optionale Logging-/Monitor-Parameter erst nach deren Implementierung
verweisen; der aktuelle Befehl enthält keine erfundenen Flags.
GPU/RAM/Kühlung/Plattenplatz und Standby auf diesem PC prüfen. Nicht gleichzeitig
einen zweiten Trainings- oder Auswertungsprozess auf derselben GPU starten.
Keine pauschale Echtzeitgrenze von 30 Minuten für das 1.000er-Training übernehmen.
Die 120 Sekunden `response_timeout` begrenzen eine Nachrichtenwartezeit,
nicht die gesamte Episode oder das Training.

## 6. Wiederaufnahme und Zwischenprüfungen

Nach kontrollierter Unterbrechung erst alle eigenen Worker beenden lassen,
dann auf **demselben PC mit derselben Installation** unverändert fortsetzen:

```powershell
.\.venv-reinforce\Scripts\python.exe -u sources/tools/train_rl_policy.py --resume $freshRun
```

Die CLI übernimmt das ursprüngliche Gesamtziel 1000; sie erlaubt dabei kein
neues Episodenziel oder geänderte Parameter. Den lokalen 20er- oder einen
alten 24er-Pilot deshalb nicht mit bearbeitetem Manifest in den neuen Lauf
umwandeln. Ein `model.pt` ist kein vollständiger Ersatz für Netz, Adam,
Lernzähler und Zufallszustände in `training_checkpoint.pt`.

Für eine manuelle Entwicklungsprüfung bei **gestopptem** Trainer ist der
vollständige Checkpoint als Quelle möglich. Eindeutige neue Berichtsdateien
verwenden und vorhandene Ergebnisse nicht überschreiben:

```powershell
$devReport = "$freshRun/development_deterministic_UNIQUE.json"
if (Test-Path $devReport) { throw 'Bericht existiert bereits.' }
.\.venv-reinforce\Scripts\python.exe -u sources/tools/evaluate_rl_policy.py `
  --run-dir $freshRun --checkpoint training_checkpoint.pt `
  --model sources/examples/normal/example-5.py --seeds 41 42 `
  --skip-comparisons --output $devReport
```

Stochastisch: dieselbe feste Zwischenstandskopie, eigene Ergebnisdatei und
zusätzlich `--stochastic --policy-seeds 501`. Tatsächlichen Episodenstand und
Checkpoint-Prüfsumme protokollieren. Nicht einen rollierenden Checkpoint als
unveränderlichen 100er-Stand ausgeben. Das bestehende Trace-CLI hat keinen
`--checkpoint`-Parameter; seinen Standardexport `model.pt` nicht mit einer
garantiert aktuellen rollierenden Sicherung verwechseln.

## 7. Auswertung und Schlussfolgerung

Alle 100 Episoden auf denselben Entwicklungsfällen vergleichen: Abschlussquote,
fertige Jobs, freiwillige Wartefolgen, Zeitlimit-Anteil, Produktionskennzahlen
und globale Kosten. Modi getrennt halten. Ein unvollständiger Diagnosepräfix
oder realer Watchdog ist kein erfolgreicher Episodenabschluss. Kostenmittel
nur aus vollständig abgeschlossenen vorab geplanten Vergleichsgruppen bilden.

Erst nach dem Lernversuch die endgültigen Seeds 91–100 verwenden; für die
stochastische Abschlussprüfung sind Policy-Seeds 501–503 vorgesehen.
Diese Ergebnisse nicht zur Nachjustierung verwenden und anschließend noch
als unberührten Abschlusstest bezeichnen.

Bei ausbleibendem Fortschritt zuerst anhand der Protokolle unterscheiden:
technischer Fehler, physische Blockade, nur Warten angeboten oder freiwillige
Wartewahl trotz ausführbarer Alternativen. Eine höhere Strafe oder mehr
Training allein ist keine garantierte Lösung. Keine Einstellungen während
dieses Lernversuchs stillschweigend verändern.

## 8. Was nach dem Lauf zurückgebracht werden soll

Git-Commit, Fabrik-/Konfigurations-Prüfsummen, GPU/OS/Python/Paketversionen,
vollständiges Manifest und Kalibrierung, Episoden- und Sammlungsprotokolle,
100er-Zwischenstände, Entwicklungsberichte, Abschlussbericht und vollständiger
Trainingscheckpoint. Große Netz- und Laufdateien separat sichern; sie gehören
nicht ungefragt in normale Git-Uploads. Private Word-Dateien bleiben lokal.

In einer isoliert exportierten Kopie des zur Veröffentlichung vorgesehenen
Trainingsstands bestanden am 21. Dezember 2026 alle 394 automatischen Tests.
Dabei wurden keine neuen Trainingsepisoden gestartet. Das ist ein
Implementierungscheck, kein Nachweis optimaler Steuerung, allgemeiner
Deadlockfreiheit oder einer optimalen Warte-Strafe.
