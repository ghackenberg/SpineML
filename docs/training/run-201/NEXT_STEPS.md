# Konkrete Prüfliste für das Langzeittraining mit Seed 201

Stand: 20. Dezember 2026. Grundlage sind die fünf Dateien dieses Ordners im
[Stand a9e37f3](https://github.com/ghackenberg/SpineML/tree/a9e37f309c1f949aa7a8e7a0b2172e321ffd7d48/docs/training/run-201).
Sie zeigen zum 20.12.2026, 12:45:13 MEZ Sicherungen bis 12/1000 Episoden.
Das ist kein Nachweis des jetzigen Live-Status und kein vollständiges Ergebnis.

**Auftrag an den betreuenden Agenten bzw. Bediener:** Die folgenden Punkte auf
dem tatsächlichen Trainings-PC prüfen, fehlende Nachweise ergänzen und nur
belegte Probleme korrigieren. Erledigte Punkte mit Zeitpunkt und Ergebnis
dokumentieren. Fehlende Informationen nicht als bereits geprüft ausgeben.

## 1. Den bestehenden Lauf eindeutig identifizieren

- [ ] Tatsächlichen Startaufruf, Trainingsordner, verwendete Python-EXE und
  aktuelle stdout-/stderr-Dateien feststellen und in `TRAINING_CONFIG.md`
  beziehungsweise `SYSTEM_INFO.md` ergänzen.
- [ ] Prüfen, ob der Lauf noch aktiv, kontrolliert unterbrochen, fehlgeschlagen
  oder bereits vollständig beendet ist. Aus einer alten Markdown-Datei darf
  kein aktueller Prozesszustand abgeleitet werden.

In einem zweiten PowerShell-Terminal im Projektordner zunächst nur lesen:

```powershell
Get-CimInstance Win32_Process |
  Where-Object { $_.Name -like '*python*' -and $_.CommandLine -match 'train_rl_policy\.py' } |
  Select-Object ProcessId, ParentProcessId, CreationDate, CommandLine
```

Ein venv-Launcher, der eigentliche Python-Prozess und die Simulations-Worker
sind normal; mehrere Python-Prozesse bedeuten nicht automatisch mehrere
Trainingsläufe. Die Worker über ihre Elternprozesse zuordnen.

Für die weiteren Befehle die Platzhalter durch **wirklich vorhandene Pfade aus
diesem Lauf** ersetzen. Nicht allein aus Seed 201 einen Ordnernamen ableiten:

```powershell
$runPython = 'PFAD_ZUR_TATSAECHLICH_BENUTZTEN_PYTHON.EXE'
$runDirectory = 'PFAD_ZUM_BESTEHENDEN_TRAININGSORDNER'
$runLog = 'PFAD_ZUM_AKTUELLEN_KONSOLENPROTOKOLL'
if (-not (Test-Path -LiteralPath $runPython -PathType Leaf)) { throw 'Python-Pfad prüfen.' }
if (-not (Test-Path -LiteralPath (Join-Path $runDirectory 'manifest.json') -PathType Leaf)) { throw 'Vorhandenen Laufordner prüfen; keinen neuen anlegen.' }
$runManifest = Get-Content -LiteralPath (Join-Path $runDirectory 'manifest.json') -Raw | ConvertFrom-Json
if ($runManifest.training_settings.seed -ne 201 -or $runManifest.training_settings.episodes -ne 1000) { throw 'Das ist nicht der dokumentierte Lauf 201 mit Ziel 1000.' }
```

## 2. Kontrolliert beenden und sichern, falls eine vollständige Prüfung nötig ist

Eine kontrollierte Unterbrechung ist erlaubt. Ein gesunder Lauf muss aber nicht
allein wegen dieser Dokumentation oder anderer Paketversionen beendet werden.
Für Paket-/Quellcodeänderungen, umfassende Tests und die Checkpoint-Inhaltsprüfung
zuerst kontrolliert unterbrechen oder den normalen Abschluss abwarten.

1. Im ursprünglichen Trainingsterminal einmal `Strg+C` drücken und die
   Speicher-/Abschlussmeldungen abwarten. Nicht sofort das Fenster schließen.
2. Prüfen, dass der eigene Trainer und seine Worker beendet sind. Nicht pauschal
   alle `python.exe`-Prozesse des Rechners abschießen.
3. Den gesamten Laufordner und die externen Konsolenlogs in einen getrennten,
   neuen Sicherungsordner kopieren. Nichts aus dem Original löschen oder
   umbenennen. Eine Kopie während aktiver Schreibvorgänge ist nicht dieselbe
   verlässliche Sicherung wie eine Kopie nach Prozessende.
4. Vorhandene Fehlerberichte, Teilberichte und Logs erhalten. Ein `model.pt`
   vom Unterbrechen ersetzt nicht den vollständigen Trainingscheckpoint.

Maßgeblich zum Fortsetzen sind `manifest.json` und der letzte atomar gespeicherte
`training_checkpoint.pt` desselben Laufs. Eine noch nicht fertig gelernte
Sammlung kann beim Unterbrechen verloren gehen und später erneut gesammelt werden.
Das ist keine Berechtigung, ihre Episoden schon als gelernt mitzuzählen.

## 3. Umgebung und Ressourcen nachvollziehbar dokumentieren

- [ ] CPU-Modell, Windows-Version, Gesamt-RAM, freien RAM, GPU-Modell, gesamten
  und belegten VRAM, NVIDIA-Treiber und freien Plattenplatz mit Zeitpunkt notieren.
- [ ] Tatsächliche Python- und Paketversionen samt vorhandenen Testausgaben
  sichern. Aktuell dokumentiert sind Python 3.11.18 und PyTorch 2.11.0+cu128;
  das ist nicht die frühere getestete Kombination Python 3.12/PyTorch 2.8+cu126.
- [ ] Nicht automatisch auf die ältere Kombination zurückwechseln. Die
  dokumentierten GPU-/Paket-/146 Tests waren laut Prüfbericht erfolgreich.
  Das ist ein positiver Befund, aber noch kein vollständiges Langzeitergebnis.
- [ ] Netzbetrieb, Kühlung und Windows-Standby prüfen. Ein gesperrter Bildschirm
  ist nicht dasselbe wie Standby. Das Trainingsprogramm verhindert Standby nicht
  selbst und startet nach einem Windows-Neustart nicht automatisch wieder.

Lesende Befehle, keine Paketinstallation:

```powershell
& $runPython --version
& $runPython -m pip --version
& $runPython -m pip check
& $runPython -m pip freeze --all
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used,temperature.gpu --format=csv
Get-CimInstance Win32_Processor | Select-Object Name, NumberOfCores, NumberOfLogicalProcessors
Get-CimInstance Win32_OperatingSystem | Select-Object Caption, Version, TotalVisibleMemorySize, FreePhysicalMemory
Get-PSDrive -PSProvider FileSystem | Select-Object Name, Used, Free
```

Die RAM-Angaben von `Win32_OperatingSystem` sind in KiB. `pip freeze` ist eine
Umgebungsaufnahme, keine Garantie für bitweise Reproduzierbarkeit oder eine
vollständige portable Lockdatei. Vorhandene Testprotokolle nicht nachträglich
erfinden. Falls GPU-/Regressionstests erneut nötig sind, erst nach dem Ende der
Trainingsprozesse dieselbe Umgebung verwenden; keine parallele zweite GPU-Last.

Für eine erneute vollständige Testsuite im Projektordner:

```powershell
$env:PYTHONPATH = (Resolve-Path .\sources).Path
& $runPython -m unittest discover -s tests -p 'test_*.py' -q
```

Bei einem Fehler Ausgabe sichern und dessen Ursache prüfen. Nicht Tests
deaktivieren oder während des laufenden Trainings blind Pakete aktualisieren.

## 4. Manifest und Kalibrierung prüfen, nicht umschreiben

- [ ] Ziel 1000, Seed 201, zwei Worker, zwei Episoden je Lernphase, Batchgröße 64,
  Lernrate 0.0001, `checkpoint_every=1` und CUDA bestätigen.
- [ ] Trainings-Seeds 1–30, Baseline-Seeds 31–40, Test-Seeds 91–100 bestätigen.
- [ ] Fabrik-Prüfsumme, globale Bewertungsgewichte und Zeitreferenzen aus dem
  vollständigen Manifest erhalten; nicht an Testergebnisse anpassen.
- [ ] Den bisher verkürzten Konfigurationsbericht um die **vorhandenen**
  Kalibrierungsnachweise ergänzen: automatischer Modus, Regel, Sicherheitsfaktor,
  tatsächliche Heuristik-Endzeiten und vollständige Abschlüsse je Baseline-Seed.
  Nicht nur die bereits aufgelöste Zahl `1622` als Beweis der Methode verwenden.

Die Einträge stehen insbesondere unter `baseline.limit_calibration` und
`baseline.simulation_time_limit`. Im dokumentierten Plan ist der Faktor 2;
1622 h entsprechen bei maximal 811 h der Regel `ceil(811 * 2)`.
Die tatsächlichen Werte dieses Laufs prüfen, nicht aus alten Berichten kopieren.

Die Grenze sind simulierte Stunden je Episode. `response_timeout=120` betrifft
reale Wartezeit auf Nachrichten/Threadende, nicht die gesamte Trainingsdauer.
Es gibt kein aktuelles Entscheidungslimit. Kein zusätzliches pauschales
30-Minuten-Prozesslimit nachträglich auf dieses Langtraining anwenden.

Bei Abweichungen nicht das Manifest oder dessen Signatur passend machen,
sondern den tatsächlichen Lauf und seine Herkunft klären.

## 5. Checkpoint-Inhalt nach Prozessende auf der CPU prüfen

**Nur bei beendeten Trainingsprozessen und nur mit einer eigenen,
vertrauenswürdigen Sicherung ausführen.** Während des Trainings lediglich
Dateigröße, Änderungszeit und die vorhandene Konsole beobachten; keinen
zweiten CUDA-Modellladevorgang starten und die aktiv ersetzte Sicherung nicht
für umfassende Inhaltsprüfungen öffnen.

Dieser Test rekonstruiert kein Netz, startet keine Simulation, lernt nicht und
ändert keine Datei. Er prüft die gespeicherte Identität sowie zentrale Zähler
und liest die Tensoren ausdrücklich auf die CPU:

```powershell
$checkpointCheck = @'
import hashlib, io, json, math, sys
from datetime import datetime, timezone
from pathlib import Path
import torch
from tools.training_checkpoints import checkpoint_path, training_signature
folder = Path(sys.argv[1]).resolve()
manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
settings = manifest["training_settings"]
expected = {"episodes": 1000, "workers": 2, "episodes_per_update": 2, "batch_size": 64, "learning_rate": 0.0001, "seed": 201, "checkpoint_every": 1, "max_simulation_time": 1622.0, "device": "cuda"}
assert all(settings.get(name) == value for name, value in expected.items()), "Andere Trainingseinstellungen: untersuchen, nicht umschreiben."
assert settings["train_seeds"] == list(range(1, 31))
assert settings["baseline_seeds"] == list(range(31, 41))
assert settings["evaluation_seeds"] == list(range(91, 101))
raw = checkpoint_path(folder, manifest).read_bytes()
data = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
assert data["checkpoint_type"] == "monte_carlo_training" and data["checkpoint_version"] == 1
assert data["format_version"] == 6 and data["algorithm"] == "TianshouREINFORCE"
assert data["training_run_id"] == manifest["training_run_id"], "Laufkennung stimmt nicht."
assert data["training_signature"] == training_signature(manifest), "Manifest/Sicherung stimmen nicht zusammen."
stats = data["statistics"]
for name in ("total_episodes", "episodes_collected", "completed_episodes", "collections_completed", "gradient_updates"):
    assert type(stats[name]) is int and stats[name] >= 0
n = stats["episodes_collected"]
assert stats["total_episodes"] == 1000 and 2 <= n <= 1000
assert 0 <= stats["completed_episodes"] <= n
assert len(stats["worker_episode_counts"]) == 2 and sum(stats["worker_episode_counts"]) == n
assert all(type(count) is int and count >= 0 for count in stats["worker_episode_counts"])
assert stats["collections_completed"] * 2 == n
assert stats["gradient_updates"] > 0 and math.isfinite(stats["last_loss"])
assert data["policy_state"] and all(torch.isfinite(value).all().item() for value in data["policy_state"].values() if torch.is_tensor(value) and value.is_floating_point())
print(json.dumps({"checked_at_utc": datetime.now(timezone.utc).isoformat(), "checkpoint_sha256": hashlib.sha256(raw).hexdigest(), "episodes": n, "regular_episodes": stats["completed_episodes"], "limit_episodes": n - stats["completed_episodes"], "collections_completed": stats["collections_completed"], "gradient_updates": stats["gradient_updates"], "last_loss": stats["last_loss"]}, indent=2, allow_nan=False))
'@
& $runPython -c $checkpointCheck $runDirectory
```

Bei einem Assertion-/Ladefehler nicht durch Entfernen der Prüfung fortfahren.
Originaldateien und Fehlermeldung sichern und untersuchen. Für eine nur initiale
0-Episoden-Sicherung ist dieser Lernfortschrittsnachweis bewusst nicht erfüllt.
Ein erfolgreicher Test bedeutet technische Konsistenz, keine gute Policy.

## 6. Den gleichen Lauf mit Resume fortsetzen

Wenn unterbrochen wurde, Tests und Sicherungsprüfung erfolgreich waren und
keine zugehörigen Trainingsprozesse mehr laufen, im Projektordner ausführen:

```powershell
New-Item -ItemType Directory -Force rl_runs/logs | Out-Null
$resumeLog = "rl_runs/logs/run201_resume_$(Get-Date -Format 'yyyyMMdd_HHmmss').log"
& $runPython -u sources/tools/train_rl_policy.py --resume $runDirectory 2>&1 | Tee-Object -FilePath $resumeLog
```

Kein neues `--output`, keine neuen Worker-/Seed-/Lernparameter und kein neues
Episodenziel ergänzen. Das Ziel bleibt **1000 insgesamt**, nicht weitere 1000.
Es werden keine neuen Baselines kalibriert. Eine erneute Meldung mit demselben
gesicherten Zähler zu Beginn ist normal; die folgenden Sicherungen müssen dann
weiterzählen. Nicht ohne `--resume` neu bei null anfangen oder einen benutzten
Laufordner löschen, um einen Neustart zu erzwingen.

Auch der ursprüngliche absolute Fabrikdateipfad und die für PyTorch sichtbare
Anzahl CUDA-GPUs müssen bei dieser Wiederaufnahme erhalten bleiben. Ein
unverändert weiterbenutzter Lauf auf demselben PC erfüllt das normalerweise;
ein anderer Benutzer-/Projektpfad wird nicht durch manuelles Umschreiben des
Manifests repariert.

Wenn eine echte notwendige Änderung der Workerzahl, Lernparameter oder Grenzen
festgestellt wird, ist das ein geändertes Experiment. Original sichern und
getrennt neu planen; nicht unbemerkt als identische Fortsetzung dokumentieren.

Während des weiteren Laufs:

- [ ] RAM/VRAM, Platte, Kühlung und Konsole regelmäßig beobachten.
- [ ] stdout/stderr erhalten. Bei starkem Speicherdruck oder echten Fehlern
  rechtzeitig kontrolliert unterbrechen statt das Betriebssystem auszulasten.
- [ ] Keine gleichzeitige zweite GPU-Auswertung und keine Paket-/Quellcodewechsel.
- [ ] Aus länger unveränderter Checkpoint-Zeit allein keinen Stillstand ableiten:
  eine laufende Sammlung kann länger dauern. Konsole und Prozessaktivität mitprüfen.

Die bekannten 16er-Prüfblöcke vermeiden eine bestimmte RAM-Kopierspitze;
sie sind kein allgemeiner Schutz gegen jeden späteren Speicherfehler.
Ein normaler Trainingsaufruf hat keinen automatisch mitgelieferten RAM-Wächter.

## 7. Abschluss bestätigen, dann erst die reservierten Seeds auswerten

Zuerst Prozessende und einen frisch geschriebenen Abschlussbericht prüfen:

- [ ] `status="finished"`, `requested_episodes=1000`, `episodes=1000`.
- [ ] `completed_episodes + limit_episodes = 1000`; beide Anzahlen nennen.
- [ ] Letzter Checkpoint hat 1000 gelernte Episoden und 500 Sammlungen,
  positive Adam-Updatezahl und endlichen Loss; Laufkennung/Signatur stimmen.
- [ ] `model.pt`, Manifest, Trainingscheckpoint, Bericht und Logs sichern.
  Einen Fehler-/Unterbrechungsbericht nicht als erfolgreichen Abschluss ausgeben.

Für **diesen** Lauf die vorher festgelegte stochastische Auswertung verwenden,
nicht ein älteres argmax-/10.000-Stunden-Vergleichsbeispiel übernehmen:

```powershell
$evaluationReport = Join-Path $runDirectory 'evaluation_stochastic_91_100.json'
if (Test-Path -LiteralPath $evaluationReport) { throw 'Bericht existiert bereits; keinen Teilbericht überschreiben.' }
& $runPython -u sources/tools/evaluate_rl_policy.py `
  --run-dir $runDirectory --model sources/examples/normal/example-5.py `
  --seeds (91..100) --stochastic --policy-seeds 501 502 503 `
  --output $evaluationReport
```

Das sind 30 Netzläufe und je zehn Random-/Heuristikläufe, insgesamt 50
sequenzielle Läufe. Gewichte, Zeitgrenze und Bewertung bleiben unverändert.
Zuerst die drei Netz-Zufallsfolgen je Simulations-Seed mitteln, dann gleich
gewichtet über zehn Simulations-Seeds. Es sind zehn Umweltfälle, nicht 30
unabhängige Fabrikfälle. Die Referenzen haben nur eine Zufallsfolge je Fall.

Abbrüche, Fehler und fehlende Fälle nicht wegfiltern; für unvollständige Gruppen
keinen günstigen Restmittelwert bilden. Intakte Produkte, Ausschuss und
Herabstufung zusätzlich zu Kosten/Abschlussquote berichten. Die reservierten
Seeds nicht schon zwischendurch zur Auswahl eines günstigsten Checkpoints nutzen.

## 8. Diese GitHub-Dokumentation vervollständigen

- [ ] `SYSTEM_INFO.md`: Ressourcen/Driver/Umgebungsaufnahme und Zeitpunkte ergänzen.
- [ ] `TRAINING_CONFIG.md`: echten Aufruf, Laufpfad und Kalibrierungsbelege ergänzen.
- [ ] `TRAINING_LOG.md`: datierte Ausschnitte aus den wirklichen Logs und Fehlern;
  vollständige Originale lokal behalten, alte Ereignisse nicht wegschreiben.
- [ ] `TRAINING_STATUS.md`: neue Momentaufnahme mit Datum, gelerntem Zähler,
  regulären/Limit-Episoden und Belegquelle. Unbekannte Werte als unbekannt lassen.
- [ ] `TRAINING_REVIEW.md`: zwischen selbst geprüften Artefakten und bloßen
  Angaben aus anderen Dokumenten unterscheiden; offene Punkte erst nach Beleg abhaken.

Zusatznotizen und externe Logs nicht vor dem Start in einen neuen Trainingsordner
legen. Keine Passwörter oder Zugriffstoken veröffentlichen; private Pfadanteile
bei Dokumentation gegebenenfalls ausdrücklich anonymisieren, niemals im echten
Trainingsmanifest verändern.

Historische Modelle/Prüfberichte wurden in Commit `408af09` aus dem aktuellen
Baum entfernt. Das ändert den Trainingscode nicht. Benötigte frühere Belege
liegen noch im [älteren Stand 3e13ad2](https://github.com/ghackenberg/SpineML/tree/3e13ad2cf2c22c3847567f9ef7afa94118a2b211).
Sie bei Bedarf getrennt archivieren; nicht in den aktiven Lauf hineinmischen.

Diese Anleitung allein führt keine der Prüfungen aus und stoppt keinen Prozess.
Zum Lesen kann sie direkt auf GitHub geöffnet werden. Für Änderungen am
aktiven Quell-/Paketstand erst Schritt 2 durchführen und lokale Änderungen
sichern; kein `git reset --hard`, kein Force-Push und kein Überschreiben des
laufenden Trainingsordners als vermeintliche Reparatur.
