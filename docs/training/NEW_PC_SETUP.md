# Training auf einem anderen PC starten

Stand: 15. Dezember 2026. Diese Anleitung ist für einen **neuen Trainingslauf**,
nicht für die Übernahme eines alten Trainingsordners. Alle Befehle werden in
PowerShell im heruntergeladenen Projektordner ausgeführt.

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

Das Repository enthält Code, Fabrikbeispiele, Dokumentation und Tests. Lokale
Python-Umgebungen, private Word-Dokumente und der Ordner `rl_runs` mit unseren
bisherigen Netzgewichten und Episodendaten werden nicht mitgeliefert.
Für neues Training werden diese alten Ergebnisse nicht benötigt.
Wer die bereits gespeicherten Testgewichte laden möchte, kann sie separat aus
dem [GitHub-Release herunterladen](https://github.com/ghackenberg/SpineML/releases/tag/rl-test-weights-2026-12-15).
Die [Ladeanleitung](TEST_WEIGHTS.md) erklärt diese optionalen Vorhersagepakete;
vollständige alte Trainingsordner zum Fortsetzen sind darin nicht enthalten.

## 2. Voraussetzungen

- Ein aktuelles Windows-System und Python **3.12, 64 Bit**; nicht Windows 7.
- Eine vom CUDA-PyTorch-Paket unterstützte NVIDIA-GPU und ein passender Treiber.
- Genügend freier RAM, GPU-Speicher und Festplattenplatz. Die hier beschriebenen
  Tests sind keine Garantie, dass beliebige Worker- und Batchgrößen passen.
- Den Projekt- und Trainingsordner auf einem lokalen **NTFS-Laufwerk** anlegen.
  Die neue Episodenspeicherung verwendet Hardlinks zum sicheren Veröffentlichen
  fertiger Dateien; andere Dateisysteme sind damit nicht automatisch kompatibel.

VS Code ist der Editor, ersetzt aber weder Python noch die Trainingspakete.
Für gemeinsame Arbeit kann zusätzlich die offizielle Codex-Erweiterung verwendet
werden. Ein neuer Chat kann diese Datei als Übergabe lesen.

## 3. Python-Umgebung frisch erstellen

Eine virtuelle Umgebung nicht vom alten PC kopieren. Der getestete gemeinsame
Paketstand für beide Verfahren war:

| Paket | Getesteter Stand |
| --- | --- |
| Python | 3.12.10 |
| PyTorch | 2.8.0+cu126 |
| Tianshou | 2.0.1 |
| Stable-Baselines3 | 2.9.2 |
| TorchRL | 0.14.1 |
| TensorDict | 0.14.3 |
| Gymnasium | 1.4.0 |
| Salabim | 26.0.9 |

```powershell
py -3.12 -m venv .venv-reinforce
.\.venv-reinforce\Scripts\python.exe -m pip install --upgrade pip
.\.venv-reinforce\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
.\.venv-reinforce\Scripts\python.exe -m pip install -e ".[rl-training,rl-dreamer]"
```

Die CUDA-Variante entspricht der
[offiziellen PyTorch-2.8-Installationsanleitung](https://pytorch.org/get-started/previous-versions/#v280).
Torchvision und Torchaudio werden für unsere Netze nicht benötigt. Der
Paketstand ist eine getestete Kombination, keine vollständige Sperrdatei aller
indirekten Abhängigkeiten. Bei Installationsfehlern nicht blind Pakete austauschen,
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

Im überprüften Projektstand bestanden **109 Tests**. Diese testen unter anderem
Speicherung, Wiederaufnahme und die dateibasierte Dreamer-Verarbeitung; sie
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
.\.venv-reinforce\Scripts\python.exe sources/tools/train_rl_policy.py --algorithm monte-carlo --model example-5.py --output rl_runs/new_pc_mc_check --episodes 2 --workers 1 --episodes-per-update 1 --batch-size 8 --max-simulation-time 1 --train-seeds 31 32 --baseline-seeds 1 --evaluation-seeds 51 52 --seed 17
```

Dreamer:

```powershell
.\.venv-reinforce\Scripts\python.exe sources/tools/train_rl_policy.py --algorithm dreamer --model example-5.py --output rl_runs/new_pc_dreamer_check --episodes 2 --episodes-per-round 1 --workers 1 --batch-size 1 --sequence-length 4 --imagination-horizon 3 --world-model-updates 1 --imagination-updates 1 --max-simulation-time 0.01 --train-seeds 31 32 --baseline-seeds 1 --validation-seeds 41 42 --evaluation-seeds 51 52 --seed 17
```

Dreamer führt dabei zwei Lern-Episoden, zwei Weltmodell-Prüfepisoden und je zwei
Tests des Anfangs- und End-Actors aus: acht echte Episoden zusätzlich zur Baseline.
Ein Fensterbatch von 1 und ein Update pro Lernphase sind absichtlich kleine
Prüfwerte, keine Empfehlung für das spätere mehrtägige Lernbudget.

## 6. Was vor einem mehrtägigen Lauf noch festzulegen ist

- Lernbudget und Workerzahl anhand einer Messung auf **diesem PC** wählen.
  Mehr Worker sind nicht automatisch schneller und benötigen zusätzlichen RAM.
- Bei Monte Carlo zusätzlich `episodes_per_update` begrenzen: Die aktuelle
  Sammlung liegt im RAM. Bei Dreamer bleiben die großen Beobachtungsfolgen
  neuer Episoden auf Festplatte; kleine Übergangsspalten und Dateipositionen
  bleiben trotzdem im RAM.
- Netzbetrieb, Kühlung, Windows-Energiesparmodus und genügend freien Speicher
  sicherstellen. Das Verhindern von Standby startet nach einem Neustart kein
  Training automatisch erneut.
- Ressourcen überwachen und eine kontrollierte Abbruchmöglichkeit vorsehen.
  Unsere bisherigen RAM-, Platten-, Temperatur- und 30-Minuten-Wächter gehörten
  zu lokalen Testskripten unter `rl_runs`. **Sie sind nicht automatisch Teil
  eines normalen `train_rl_policy.py`-Aufrufs und nicht in diesem Download.**
- Erst einen überwachten längeren Pilotlauf durchführen, dann das Budget erhöhen.
  Ein mehrtägiger unbeaufsichtigter Dauertest wurde noch nicht durchgeführt.

`--max-simulation-time` begrenzt simulierte Stunden **pro RL-Episode**, nicht die
echte Laufzeit des Trainings. Die früheren 30 Minuten waren eine externe
Testgrenze. Das Programm lernt für das konfigurierte Episoden-/Updatebudget;
es trainiert nicht allein durch das Offenlassen des Chats länger.

## 7. Speichern und später auf demselben PC fortsetzen

Standardmäßig wird nach jeder vollständigen Monte-Carlo-Sammlung bzw.
Dreamer-Lernrunde ein Trainingsstand gesichert. Eine laufende Simulation wird
nicht eingefroren; bei einem Abbruch muss die noch ungesicherte Sammlung oder
Runde wiederholt werden. Dreamers erste Sicherung entsteht erst nach den
Vorbereitungs- und Anfangstests.

```powershell
.\.venv-reinforce\Scripts\python.exe sources/tools/train_rl_policy.py --resume rl_runs/new_pc_mc_check
.\.venv-reinforce\Scripts\python.exe sources/tools/train_rl_policy.py --resume rl_runs/new_pc_dreamer_check
```

Diese Befehle übernehmen das ursprüngliche Budget und die gespeicherten
Einstellungen; sie fügen einem bereits fertigen Lauf kein neues Lernbudget hinzu.
`model.pt` und `model.zip` sind die Vorhersageexporte. Zum Fortsetzen braucht man
`training_checkpoint.pt` bzw. `training_checkpoint.zip` und das Manifest; bei
Dreamer zusätzlich die referenzierten Dateien in `world_model_data`.

Vorhandene Trainingsordner nicht gleichzeitig von zwei Prozessen beschreiben.
Für einen Transfer alter Läufe gelten zusätzliche Grenzen: Die Trainings-CLI
verlangt derzeit denselben absoluten Fabrikdateipfad und dieselbe Anzahl für
PyTorch sichtbarer CUDA-GPUs. Das ist bei einem **neuen** Lauf auf dem anderen PC
kein Hindernis. Ein alter Lauf wird aber nicht allein durch das Kopieren einer
Netzdatei portabel; Manifeste nicht manuell umschreiben.

## 8. Bisher tatsächlich geprüft

- **Monte Carlo:** Zwei regulär beendete Lern-Episoden, 1.562 Entscheidungen,
  194 Adam-Schritte; Vorhersageexport und Trainingscheckpoint gespeichert.
- **Dreamer, kurzer Techniktest:** Zwei Lernrunden einschließlich Abschluss-
  tests und Export vollständig durchgelaufen; die Produktionsläufe waren durch
  die absichtlich kurze simulierte Zeit begrenzt.
- **Dreamer, längerer Test:** Zwei regulär beendete Lern-Episoden mit zusammen
  1.476 Entscheidungen; je zwei Weltmodell- und Actor-/Critic-Updates. Der
  Trainingscheckpoint ließ sich erneut auf CUDA laden; alle Netzwerte waren
  endlich. Mindestens rund 8,8 GiB System-RAM blieben frei. Der externe
  30-Minuten-Wächter stoppte erst während der Abschlusstests; diese sind für
  diesen Lauf noch nicht vollständig.
- Der frühere große RAM-Anstieg beim Sammeln ganzer Dreamer-Episoden trat mit
  der neuen dateibasierten Speicherung im längeren Test nicht erneut auf.

Das sind Funktions- und Ressourcenprüfungen, keine Zusicherung einer guten
Produktionssteuerung, höherer Geschwindigkeit oder stabilen Betriebs mit jedem
Lernbudget. Die vollständigen alten Trainingsordner sind nicht im Quellcode-
Download enthalten; ausgewählte Testgewichte gibt es separat im genannten Release.
Aktuell wird FP32 verwendet; eine gezielte TF32-/Mixed-Precision-Optimierung
wurde noch nicht eingebaut oder vermessen.

Für den nächsten Codex-Chat: Diese Datei lesen, zuerst GPU-Modell, Treiber und
CUDA-Funktionstest auf dem neuen PC prüfen und **keinen mehrtägigen Lauf ohne
vorherige Abstimmung des Budgets und der Überwachung starten**.
