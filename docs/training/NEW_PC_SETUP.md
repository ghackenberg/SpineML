# Training auf einem anderen PC starten

Stand: 20. Dezember 2026. Diese Anleitung ist für einen **neuen Trainingslauf**,
nicht für die Übernahme eines alten Trainingsordners. Alle Befehle werden in
PowerShell im heruntergeladenen Projektordner ausgeführt.

**Der besprochene 1000-Episoden-Lauf wurde hier nicht gestartet.** Er soll später
auf dem anderen PC beginnen. Abschnitt 6 enthält den vollständigen Startbefehl.

## 1. Den aktuellen Projektstand holen

Der aktuelle Entwicklungsstand liegt auf dem Branch **`Foroogh`**. Nicht
versehentlich den älteren Branch `main` herunterladen.

Mit Git:

```powershell
git clone --branch Foroogh --single-branch https://github.com/ghackenberg/SpineML.git
cd SpineML
```

Ohne Git auf GitHub zuerst `Foroogh` auswählen, dann **Code → Download ZIP**.
ZIP entpacken und den entpackten Ordner in VS Code öffnen.

Das Repository enthält Code, Fabrikbeispiele, Dokumentation, Tests und die
[fünf trainierten Monte-Carlo-Netze](../../trained_models/monte-carlo/README.md).
Lokale
Python-Umgebungen, private Word-Dokumente und der Ordner `rl_runs` mit unseren
bisherigen Netzgewichten und Episodendaten werden nicht mitgeliefert.
Für neues Training werden diese alten Ergebnisse nicht benötigt. Zusammenfassungen
der aktuellen Prüfung werden unter `docs/training` mitgeliefert; das lokale
50-Episoden-Pilotnetz wird dadurch nicht zum heruntergeladenen Trainingsstartwert.

Die [Ladeanleitung](TEST_WEIGHTS.md) beschreibt das optionale Monte-Carlo-Paket für Vorhersagen.

## 2. Voraussetzungen

- Ein aktuelles Windows-System und Python **3.12, 64 Bit**; nicht Windows 7.
- Eine vom CUDA-PyTorch-Paket unterstützte NVIDIA-GPU und ein passender Treiber.
- Genügend freier RAM, GPU-Speicher und Festplattenplatz. Die benötigten
  Ressourcen hängen von der Workerzahl und der Batchgröße ab.

Als bereits getestete Hardware dienten ein i7-13700H, 32 GB RAM und eine
RTX A1000 Laptop mit 6 GB VRAM. Das ist eine Beobachtung, keine allgemeine
Mindestanforderung oder Zusage für jede NVIDIA-Karte. Zuerst Abschnitt 4 und 5
auf dem anderen PC erfolgreich durchführen.

VS Code ist der Editor, ersetzt aber weder Python noch die Trainingspakete.
Für gemeinsame Arbeit kann zusätzlich die offizielle Codex-Erweiterung verwendet
werden. Ein neuer Chat kann diese Datei als Übergabe lesen.

## 3. Python-Umgebung frisch erstellen

Eine virtuelle Umgebung nicht vom alten PC kopieren. Die Tabelle zeigt den
getesteten Paketstand für Monte Carlo.

| Paket | Getesteter Stand |
| --- | --- |
| Python | 3.12.10 |
| PyTorch | 2.8.0+cu126 |
| Tianshou | 2.0.1 |
| Gymnasium | 1.4.0 |
| Salabim | 26.0.9 |
| NumPy | 2.5.4 |
| Greenlet | 3.5.6 |
| Cloudpickle | 3.1.2 |

```powershell
py -3.12 -m venv .venv-reinforce
.\.venv-reinforce\Scripts\python.exe -m pip install --upgrade pip
.\.venv-reinforce\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
.\.venv-reinforce\Scripts\python.exe -m pip install -c docs/training/constraints-monte-carlo-tested.txt -e ".[rl-training]"
```

Die CUDA-Variante entspricht der
[offiziellen PyTorch-2.8-Installationsanleitung](https://pytorch.org/get-started/previous-versions/#v280).
Torchvision und Torchaudio werden für unsere Netze nicht benötigt. Der
Paketstand ist eine getestete Kombination. Die mitgelieferte Constraints-Datei
fixiert diese Kernpakete, ist aber keine vollständige Sperrdatei aller
indirekten Abhängigkeiten. TorchRL und Dreamer-Pakete werden für diesen
Monte-Carlo-Pfad nicht benötigt. Bei Installationsfehlern nicht blind Pakete austauschen,
sondern Fehlermeldung und GPU-Modell prüfen.

## 4. GPU und Installation prüfen

```powershell
nvidia-smi
.\.venv-reinforce\Scripts\python.exe -c "import torch; print(torch.__version__); assert torch.cuda.is_available(), 'CUDA ist nicht verfügbar'; print(torch.cuda.get_device_name()); x=torch.ones(1, device='cuda'); torch.cuda.synchronize(); print(x)"
.\.venv-reinforce\Scripts\python.exe -m pip check
```

Der zweite Befehl erzeugt tatsächlich einen kleinen CUDA-Tensor und wartet auf
die GPU. Nur die Anzeige einer NVIDIA-GPU im Task-Manager reicht nicht als Test.
Ein separat installiertes vollständiges CUDA-Entwicklungskit ersetzt diesen
PyTorch-Funktionstest nicht.

Danach die automatisierten Tests ausführen:

```powershell
$env:PYTHONPATH = (Resolve-Path .\sources).Path
.\.venv-reinforce\Scripts\python.exe -m unittest discover -s tests -p 'test_*.py' -q
```

Die Tests prüfen unter anderem Speicherung und Wiederaufnahme und
ersetzen keinen echten GPU-/Salabim-Funktionstest auf dem neuen PC.

## 5. Zuerst kleine echte Funktionstests

Die Ausgabeordner müssen neu oder leer sein. Jeder Befehl startet bewusst ein
Training. Die kleinen Simulationszeitgrenzen führen zu abgebrochenen
Produktionsläufen; das ist hier ein Techniktest, kein Beleg für eine gute Policy.
Zusätzlich werden vollständige Baseline-Läufe zur Berechnung der Zeitreferenzen
ausgeführt. Diese sind nicht durch `--max-simulation-time` begrenzt und können
länger dauern als die kurzen RL-Episoden.

Monte Carlo:

```powershell
.\.venv-reinforce\Scripts\python.exe sources/tools/train_rl_policy.py --algorithm monte-carlo --model sources/examples/normal/example-5.py --output rl_runs/new_pc_mc_check --episodes 2 --workers 1 --episodes-per-update 1 --batch-size 8 --max-simulation-time 1 --train-seeds 31 32 --baseline-seeds 1 --evaluation-seeds 51 52 --seed 17
```

Der Techniktest ist nur bestanden, wenn der Prozess erfolgreich endet und
`training_report.json` den Status `finished` und zwei verarbeitete Episoden
meldet. Limit-Episoden sind bei dieser absichtlich kurzen Grenze erwartbar.
Vorhersageexport `model.pt` und Trainingssicherung `training_checkpoint.pt`
müssen vorhanden sein. Er ersetzt nicht die Beobachtung des längeren Starts.

## 6. Den neuen längeren Lauf starten

Dieses Budget ist **1000 Episoden insgesamt**, nicht pro Worker und nicht eine
festgelegte Anzahl Tage. Das Netz wird neu initialisiert. Der alte 50-Episoden-
Pilot und die fünf veröffentlichten Netze bleiben unverändert. Zwei Worker
sammeln zusammen höchstens zwei vollständige Episoden vor jeder Lernphase.

| Einstellung | Festlegung |
| --- | --- |
| Fabrik | `sources/examples/normal/example-5.py` |
| Trainingsbudget / Worker | 1000 Episoden / 2 Prozesse |
| Episoden pro Sammlung | 2 insgesamt |
| Lern-Minibatch / Lernrate | 64 Einträge / 0.0001 |
| Trainings-Simulations-Seeds | 1–30, zyklisch verwendet |
| Heuristik-/Kalibrierungs-Seeds | 31–40 |
| Reservierte Test-Simulations-Seeds | 91–100; beim Training nicht ausgeführt |
| Trainingszufall | Seed 201 für Netzinitialisierung, Auswahl und Mischen |
| Checkpoint | Nach jeder vollständig gelernten Sammlung |

Der Ausgabeordner muss neu oder leer bleiben. **Nicht vorher eine Anleitung,
ein Protokoll oder andere Dateien hineinlegen.** Die Konsole wird deshalb
nebenan unter `rl_runs/logs` gespeichert. Der Datumsanteil im Ordnernamen ist
nur eine Laufbezeichnung und darf vor dem ersten Start anders gewählt werden;
dann auch die Resume- und Auswertungsbefehle entsprechend anpassen.

Erst nach erfolgreichem GPU-Test, Testsuite und Techniktest ausführen:

```powershell
New-Item -ItemType Directory -Force rl_runs/logs | Out-Null
$longTrainingLog = "rl_runs/logs/mc1000_$(Get-Date -Format 'yyyyMMdd_HHmmss').log"
.\.venv-reinforce\Scripts\python.exe -u sources/tools/train_rl_policy.py `
  --algorithm monte-carlo --device cuda `
  --model sources/examples/normal/example-5.py `
  --output rl_runs/monte_carlo_1000_20261220 `
  --episodes 1000 --workers 2 --episodes-per-update 2 `
  --train-seeds (1..30) --baseline-seeds (31..40) `
  --evaluation-seeds (91..100) --seed 201 `
  --batch-size 64 --learning-rate 0.0001 `
  --checkpoint-every 1 2>&1 | Tee-Object -FilePath $longTrainingLog
```

Die Datei protokolliert die Konsole; das Terminal muss offen bleiben. Nicht
parallel einen zweiten Trainings-/Auswertungslauf auf derselben GPU starten.
Ein Chat muss für das lokale Training nicht geöffnet bleiben.

Ohne explizite `--max-simulation-time` berechnet ein neues Training seine
Simulationszeitgrenze aus zehn vollständigen Standardheuristik-Läufen
(Baseline-Seeds 31–40): längste tatsächliche Endzeit × `--limit-safety-factor`
(Standard 2, also 100 % Reserve), auf volle Stunden aufgerundet. Seeds und
Reserve werden im Trainingsmanifest festgehalten. Dies ist eine empirische
Sicherheitsgrenze, keine Erfolgsgarantie für eine noch unerfahrene Policy.
Details und eine reine CPU-Kalibrierung ohne Netztraining:
[Heuristikbasierte Zeitgrenze](LIMIT_CALIBRATION.md).

Die früher gemessenen **1622 h** waren das Kalibrierungsergebnis auf diesem
Rechner. Sie werden im neuen Befehl nicht manuell erzwungen. Während des
Starts erscheinen zunächst zehn Baseline-Meldungen, dann die neu abgeleitete
Grenze und die Netz-/Worker-Konfiguration. In dieser Vorbereitungszeit laufen
noch keine RL-Trainingsepisoden.

Beim längeren Start zunächst dabeibleiben: Eine Meldung
`Trainingsstand gesichert: 0/1000` ist nur die Initialisierung. Erst die
Sicherung nach mindestens **2/1000** und einer abgeschlossenen Lernphase
bestätigt den ersten gespeicherten Lernfortschritt. Bei Fehlern nicht einfach
einen zweiten Prozess starten, sondern Konsole und letzte Sicherung prüfen.

- Lernbudget und Workerzahl anhand einer Messung auf **diesem PC** wählen.
  Mehr Worker sind nicht automatisch schneller und benötigen zusätzlichen RAM.
- Bei Monte Carlo zusätzlich `episodes_per_update` begrenzen: Die aktuelle
  Sammlung liegt im RAM. Nach dem Lernen werden die Einträge logisch geleert;
  die höchste erreichte Pufferkapazität bleibt bestehen. 1000 Episoden werden
  nicht gemeinsam als alter Replay-Verlauf gesammelt. Trotzdem sind kurzfristige
  RAM-Spitzen durch Wachstum und Kopien möglich. Die blockweise Nullwertprüfung
  behebt eine konkrete Kopierspitze, ist keine allgemeine OOM-Garantie.
- Netzbetrieb, Kühlung, Windows-Energiesparmodus und genügend freien Speicher
  sicherstellen. Das Verhindern von Standby startet nach einem Neustart kein
  Training automatisch erneut.
- Ressourcen überwachen und eine kontrollierte Abbruchmöglichkeit vorsehen.
  Unser bisheriger RAM-Wächter und frühere externe Prozesszeitlimits gehörten
  zu lokalen Testskripten unter `rl_runs`. **Sie sind nicht automatisch Teil
  eines normalen `train_rl_policy.py`-Aufrufs und nicht in diesem Download.**
- Erst einen überwachten längeren Pilotlauf durchführen, dann das Budget erhöhen.

Auf dem anderen PC ist der Start zunächst zu beobachten: Task-Manager für RAM,
GPU-Speicher und Auslastung, genügend freien Plattenplatz und die neue Konsole
prüfen. Bei stark sinkendem freien RAM rechtzeitig mit `Strg+C` unterbrechen.
Zwei Worker sind ein vorsichtiger Startwert, keine garantierte optimale Zahl.
Das aktuelle Programm verhindert Standby nicht selbst, startet nach einem
Neustart nicht automatisch und verschickt keine automatischen Warnungen.

`--max-simulation-time` begrenzt simulierte Stunden **pro RL-Episode**, nicht die
echte Laufzeit des Trainings. Die früheren 30 Minuten waren eine externe
Testgrenze. Das Programm lernt für das konfigurierte Episoden-/Updatebudget;
es trainiert nicht allein durch das Offenlassen des Chats länger.
Die zusätzlich gespeicherten `response_timeout: 120` sind höchstens 120 reale
Sekunden Wartezeit auf eine Simulationsnachricht beziehungsweise das Threadende,
nicht ein 120-Sekunden-Limit für Episode oder Gesamttraining.

## 7. Speichern, unterbrechen und auf demselben PC fortsetzen

Standardmäßig wird nach jeder vollständig gelernten Monte-Carlo-Sammlung
gespeichert. `Strg+C` fordert eine Unterbrechung an; vor dem erneuten Start
warten, bis der Prozess und seine Worker beendet sind. Bei einem harten Absturz
bleibt als Ausgangspunkt die letzte vollständige Sicherung. Die gerade laufende
Sammlung kann verloren gehen und wird beim Fortsetzen neu gesammelt.

```powershell
$longResumeLog = "rl_runs/logs/mc1000_resume_$(Get-Date -Format 'yyyyMMdd_HHmmss').log"
.\.venv-reinforce\Scripts\python.exe -u sources/tools/train_rl_policy.py --resume rl_runs/monte_carlo_1000_20261220 2>&1 | Tee-Object -FilePath $longResumeLog
```

Der Befehl übernimmt das ursprüngliche Gesamtziel **1000**, nicht 1000 zusätzliche
Episoden, sowie Workerzahl, Seeds, Lernparameter und Zeitgrenze. Nicht mit neuen
Parametern kombinieren und das Manifest nicht manuell ändern. Ein fertig
abgeschlossener Zwei- oder 50-Episoden-Lauf wird mit `--resume` nicht verlängert.
Für die Wiederaufnahme braucht man `training_checkpoint.pt` **und**
`manifest.json` desselben Laufs. Darin sind neben Netzgewichten auch Optimierer,
Zähler und Zufallszustände gesichert. `model.pt` ist der Vorhersageexport und
kein Ersatz für den vollständigen Trainingscheckpoint.

Vorhandene Trainingsordner nicht gleichzeitig von zwei Prozessen beschreiben.
Für einen Transfer alter Läufe gelten zusätzliche Grenzen: Die Trainings-CLI
verlangt derzeit denselben absoluten Fabrikdateipfad und dieselbe Anzahl für
PyTorch sichtbarer CUDA-GPUs. Das ist bei einem **neuen** Lauf auf dem anderen PC
kein Hindernis. Ein alter Lauf wird aber nicht allein durch das Kopieren einer
Netzdatei portabel; Manifeste nicht manuell umschreiben.

## 8. Nach dem Training stochastisch auswerten

Erst auswerten, wenn der Trainingsprozess samt Workern beendet ist und der
frisch geschriebene `training_report.json` **`status: finished` und
`episodes: 1000`** ausweist. Prüfen, wie viele Episoden regulär abschlossen und
wie viele die Simulationszeitgrenze erreichten. Es werden bei diesem Befehl
keine weiteren Gewichte trainiert.

Für diese neue Prüfung werden vorab die Simulations-Seeds 91–100 und die drei
Policy-Seeds 501–503 festgelegt. Nicht nachträglich nur günstige Seeds oder
einen günstigsten Checkpoint auswählen. Training verwendet bereits zufällige
Auswahl aus der Actor-Verteilung; die Auswertungs-CLI muss diesen Modus
hingegen **ausdrücklich mit `--stochastic`** aktivieren. Ihr Standard bleibt
argmax und ist eine andere Steuerungsregel.

```powershell
$longEvaluationReport = "rl_runs/monte_carlo_1000_20261220/evaluation_stochastic.json"
if (Test-Path $longEvaluationReport) { throw "Bericht existiert bereits; nicht überschreiben." }
.\.venv-reinforce\Scripts\python.exe -u sources/tools/evaluate_rl_policy.py `
  --run-dir rl_runs/monte_carlo_1000_20261220 `
  --model sources/examples/normal/example-5.py `
  --seeds (91..100) --stochastic --policy-seeds 501 502 503 `
  --output $longEvaluationReport
```

Das sind 30 Netzläufe und je zehn Random-/Heuristikläufe, **50 Läufe insgesamt**,
sequenziell ausgeführt. Zusätzliche Policy-Seeds vervielfachen nur die Netzläufe,
nicht die Referenzen. Zuerst die drei Netz-Zufallsfolgen pro Simulations-Seed
mitteln, dann gleich gewichtet über die zehn Simulations-Seeds. Das sind zehn
Umweltfälle, nicht 30 unabhängige Fabrikfälle. Die Referenzen haben hier nur
eine Policy-Zufallsfolge pro Fall; ihre Auswahlvarianz wird nicht separat geprüft.

Fehlende, fehlerhafte und begrenzte Läufe vollständig berichten; kein
Kostenmittel nur aus günstigen Restläufen. Kosten, Abschlüsse und Produktqualität
(intakt, Ausschuss, Herabstufung) getrennt betrachten. Keine Gewichte oder
Zeitgrenzen anhand dieser Testergebnisse nachjustieren und dieselben Ergebnisse
danach als unberührten Abschlusstest bezeichnen.

## 9. Ergebnisse und Übergabe sichern

Den ganzen Trainingsordner sichern, nicht nur `model.pt`: Manifest,
Trainingscheckpoint, Vorhersageexport, Abschlussbericht und Auswertung.
Zusätzlich die Konsolenlogs und die Umgebung dokumentieren:

```powershell
git rev-parse HEAD
.\.venv-reinforce\Scripts\python.exe -m pip freeze
nvidia-smi
```

Die Ausgaben zusammen mit GPU-Modell, Betriebssystem und Python-Version beim
Lauf aufbewahren. In einem neuen Chat diese Anleitung und die aktuelle
Konsole/Fehlermeldung nennen. Die `.venv-reinforce` niemals auf einen anderen
PC kopieren. Eigene oder vertrauenswürdige Checkpoints laden, keine unbekannten
PyTorch-Dateien. Lokal erstellte Laufdaten bleiben durch `.gitignore` außerhalb
normaler Git-Uploads; für einen späteren Transfer separat sichern.

## 10. Bisher tatsächlich geprüft

- **50-Episoden-Pilot:** 50 reguläre Abschlüsse, keine Limit-Episode,
  41.553 Entscheidungen, 636 Adam-Updates und 25 abgeschlossene Sammlungen.
  Der Lauf wurde nach einer behobenen speicherintensiven Nullwertprüfung aus
  dem sicheren Checkpoint fortgesetzt; nicht als ununterbrochener Lauf ausgegeben.
- **Folgeprüfung:** 15/15 stochastische Netzläufe und je 5/5 Random-/Heuristikläufe
  regulär abgeschlossen. Mittlere Kosten: Netz 16,499; Random 15,290; Heuristik
  12,046. Das Netz ist bei diesen Kosten noch nicht besser als die Referenzen.
  Gegenüber der Heuristik entstanden mehr intakte Produkte.
- **Codeprüfung:** 146 automatisierte Tests bestanden. `pip check` meldete
  keine defekten Paketabhängigkeiten. Diese lokale Prüfung ersetzt keinen
  Hardware-/Funktionstest auf dem anderen PC.
- **Neuer Langlauf:** Noch nicht gestartet und noch kein 1000-Episoden-Ergebnis.

Details: [Stochastische Folgeprüfung](STOCHASTIC_VALIDATION_20261220.md) und
[Aktionsauswahl-Diagnose](ACTION_SELECTION_DIAGNOSIS.md). Fünf Simulationsfälle
belegen keine allgemeine Zuverlässigkeit. Mehr Training ist ein zu prüfender
Versuch, keine Garantie für bessere Qualität oder geringere Kosten.
