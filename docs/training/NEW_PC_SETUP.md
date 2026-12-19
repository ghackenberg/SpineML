# Training auf einem anderen PC starten

Stand: 19. Dezember 2026. Diese Anleitung ist für einen **neuen Trainingslauf**,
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

Das Repository enthält Code, Fabrikbeispiele, Dokumentation, Tests und die
[fünf trainierten Monte-Carlo-Netze](../../trained_models/monte-carlo/README.md).
Lokale
Python-Umgebungen, private Word-Dokumente und der Ordner `rl_runs` mit unseren
bisherigen Netzgewichten und Episodendaten werden nicht mitgeliefert.
Für neues Training werden diese alten Ergebnisse nicht benötigt.

Die [Ladeanleitung](TEST_WEIGHTS.md) beschreibt das optionale Monte-Carlo-Paket für Vorhersagen.

## 2. Voraussetzungen

- Ein aktuelles Windows-System und Python **3.12, 64 Bit**; nicht Windows 7.
- Eine vom CUDA-PyTorch-Paket unterstützte NVIDIA-GPU und ein passender Treiber.
- Genügend freier RAM, GPU-Speicher und Festplattenplatz. Die benötigten
  Ressourcen hängen von der Workerzahl und der Batchgröße ab.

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

```powershell
py -3.12 -m venv .venv-reinforce
.\.venv-reinforce\Scripts\python.exe -m pip install --upgrade pip
.\.venv-reinforce\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
.\.venv-reinforce\Scripts\python.exe -m pip install -e ".[rl-training]"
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
.\.venv-reinforce\Scripts\python.exe sources/tools/train_rl_policy.py --algorithm monte-carlo --model example-5.py --output rl_runs/new_pc_mc_check --episodes 2 --workers 1 --episodes-per-update 1 --batch-size 8 --max-simulation-time 1 --train-seeds 31 32 --baseline-seeds 1 --evaluation-seeds 51 52 --seed 17
```

## 6. Was vor einem mehrtägigen Lauf noch festzulegen ist

- Lernbudget und Workerzahl anhand einer Messung auf **diesem PC** wählen.
  Mehr Worker sind nicht automatisch schneller und benötigen zusätzlichen RAM.
- Bei Monte Carlo zusätzlich `episodes_per_update` begrenzen: Die aktuelle
  Sammlung liegt im RAM.
- Netzbetrieb, Kühlung, Windows-Energiesparmodus und genügend freien Speicher
  sicherstellen. Das Verhindern von Standby startet nach einem Neustart kein
  Training automatisch erneut.
- Ressourcen überwachen und eine kontrollierte Abbruchmöglichkeit vorsehen.
  Unsere bisherigen RAM-, Platten-, Temperatur- und 30-Minuten-Wächter gehörten
  zu lokalen Testskripten unter `rl_runs`. **Sie sind nicht automatisch Teil
  eines normalen `train_rl_policy.py`-Aufrufs und nicht in diesem Download.**
- Erst einen überwachten längeren Pilotlauf durchführen, dann das Budget erhöhen.

`--max-simulation-time` begrenzt simulierte Stunden **pro RL-Episode**, nicht die
echte Laufzeit des Trainings. Die früheren 30 Minuten waren eine externe
Testgrenze. Das Programm lernt für das konfigurierte Episoden-/Updatebudget;
es trainiert nicht allein durch das Offenlassen des Chats länger.

## 7. Speichern und später auf demselben PC fortsetzen

Standardmäßig wird nach jeder vollständigen Monte-Carlo-Sammlung gespeichert.

```powershell
.\.venv-reinforce\Scripts\python.exe sources/tools/train_rl_policy.py --resume rl_runs/new_pc_mc_check
```

Der Befehl übernimmt das ursprüngliche Budget und die gespeicherten Einstellungen.
Für die Wiederaufnahme braucht man `training_checkpoint.pt` und das Manifest.
Der Export `model.pt` dient der Vorhersage.

Vorhandene Trainingsordner nicht gleichzeitig von zwei Prozessen beschreiben.
Für einen Transfer alter Läufe gelten zusätzliche Grenzen: Die Trainings-CLI
verlangt derzeit denselben absoluten Fabrikdateipfad und dieselbe Anzahl für
PyTorch sichtbarer CUDA-GPUs. Das ist bei einem **neuen** Lauf auf dem anderen PC
kein Hindernis. Ein alter Lauf wird aber nicht allein durch das Kopieren einer
Netzdatei portabel; Manifeste nicht manuell umschreiben.

## 8. Bisher tatsächlich geprüft

- **Monte Carlo:** Zwei regulär beendete Lern-Episoden, 1.562 Entscheidungen,
  194 Adam-Schritte; Vorhersageexport und Trainingscheckpoint gespeichert.
