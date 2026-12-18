# Gespeicherte Testgewichte herunterladen und laden

Die Gewichte beider Verfahren gibt es im
[Release `rl-test-weights-2026-12-15`](https://github.com/ghackenberg/SpineML/releases/tag/rl-test-weights-2026-12-15).
Sie sind separate Release-Anhänge, nicht Bestandteil von **Code → Download ZIP**.
Monte-Carlo-Gewichte können mit dem aktuellen Branch `Foroogh` verwendet werden.

**Achtung bei Dreamer:** Das veröffentlichte Paket vom 15. Dezember 2026
verwendet die alte Architektur mit Kandidaten- und Maskenvorhersage. Es ist
**nicht mit der neuen Dreamer-Architekturversion 3 mit fester `RLReward`
kompatibel** und wird dort nicht stillschweigend geladen oder fortgesetzt.
Zum Auswerten dieser historischen Gewichte den dazu passenden
[Quellstand `5ab24d6`](https://github.com/ghackenberg/SpineML/tree/5ab24d65faff6a505d547c84a8491461f7c12be8)
in einem getrennten Projektordner verwenden. Die unten gezeigten
Dreamer-Ladebefehle gelten für diesen historischen Stand, nicht für das neue
Weltmodell. Für Architekturversion 3 ist ein neues passendes Training nötig.
Auch Gewichte aus Architekturversion 2 mit gelerntem Belohnungs- und
Fortsetzungskopf können nicht unverändert weiterverwendet werden.
Die Download-Dateien und Release-Anhänge bleiben unverändert erhalten.

## Downloads und bisheriger Lernumfang

- [Monte-Carlo-Paket](https://github.com/ghackenberg/SpineML/releases/download/rl-test-weights-2026-12-15/monte-carlo-testgewichte-20261215.zip):
  ungefähr 1,1 MB; zwei regulär beendete Lern-Episoden, 1.562 Entscheidungen,
  194 Adam-Schritte. Enthält den unveränderten Vorhersageexport `model.pt`.
- [Dreamer-Paket](https://github.com/ghackenberg/SpineML/releases/download/rl-test-weights-2026-12-15/dreamer-testgewichte-20261215.zip):
  ungefähr 900 MB; zwei regulär beendete Lern-Episoden, 1.476 Entscheidungen,
  zwei Weltmodell- und zwei Actor-/Critic-Updates. Enthält den unveränderten
  `training_checkpoint.zip` des längeren Testlaufs, nicht den kurzen Smoke-Test.
- [SHA-256-Prüfsummen](https://github.com/ghackenberg/SpineML/releases/download/rl-test-weights-2026-12-15/SHA256SUMS.txt)
  zum Prüfen der Downloads, z. B. mit `Get-FileHash -Algorithm SHA256`.

Dies sind tatsächlich gelernte Gewichte aus kleinen Tests. Eine gute
Produktionssteuerung ist damit nicht nachgewiesen. Beim längeren Dreamer-Lauf
wurden die abschließenden Actor-Tests durch die externe 30-Minuten-Grenze
unterbrochen; sein vollständiger Anfangs-/Endvergleich steht noch aus.

## Auf dem anderen Windows-PC vorbereiten

Zuerst den Projektstand und die CUDA-Pakete gemäß
[NEW_PC_SETUP.md](NEW_PC_SETUP.md) installieren. Diese Verteilung richtet sich
an Windows und benötigt eine unterstützte NVIDIA-GPU. Es gibt keinen CPU-Fallback.

Die äußeren Download-ZIPs in den Projektordner unter
`rl_runs/downloaded_weights` entpacken. Jedes ZIP enthält einen eigenen Ordner:

```text
rl_runs/downloaded_weights/
├── monte-carlo-testgewichte-20261215/
│   ├── model.pt
│   ├── manifest.json
│   └── README.md
└── dreamer-testgewichte-20261215/
    ├── training_checkpoint.zip
    ├── manifest.json
    └── README.md
```

Dreamers innere Datei `training_checkpoint.zip` nicht weiter entpacken und nicht
umbenennen. Das beigefügte Manifest verweist bereits auf diesen Dateinamen.
Für Vorhersagen liest der normale Modell-Lader die Netze aus dem Checkpoint,
ohne alte Episodendateien zu öffnen.

Die Verteilungsmanifeste enthalten statt eines persönlichen Rechnerpfads den
neutralen absoluten Windows-Platzhalter
`C:/SpineML/sources/examples/normal/example-5.py`. Beim Laden daher immer den
tatsächlichen Fabrikpfad mit `--model` übergeben. Die vorhandene SHA-256-Prüfung
der Fabrikdatei sowie Schema- und Netzgrößenprüfungen bleiben wirksam.

## Eine echte Auswertung starten

Die folgenden Befehle im **Projektordner** ausführen. Sie starten echte
Salabim-Läufe, nicht nur einen Dateiladetest. Die Auswertung kann länger dauern;
Ressourcen und Überwachung vorher prüfen. Der normale Befehl enthält keine
automatische reale 30-Minuten-Grenze.

```powershell
.\.venv-reinforce\Scripts\python.exe sources/tools/evaluate_rl_policy.py --run-dir rl_runs/downloaded_weights/monte-carlo-testgewichte-20261215 --model sources/examples/normal/example-5.py --seeds 51 52 --skip-comparisons
```

Nur mit dem oben genannten historischen Dreamer-Quellstand:

```powershell
.\.venv-reinforce\Scripts\python.exe sources/tools/evaluate_rl_policy.py --run-dir rl_runs/downloaded_weights/dreamer-testgewichte-20261215 --model sources/examples/normal/example-5.py --seeds 51 52 --skip-comparisons
```

Ohne `--stochastic` wird jeweils der am höchsten bewertete gültige Kandidat
gewählt. `--skip-comparisons` führt nur das Netz aus, ohne zusätzliche Zufalls-
und Heuristikläufe. Die reservierten Seeds 51 und 52 sind von Lern-, Prüf- und
Baseline-Seeds getrennt. Das Ergebnis wird als `evaluation.json` im jeweiligen
Paketordner gespeichert.

## Diese Pakete sind keine vollständigen Resume-Sicherungen

Die mitgelieferten Manifeste sind ausdrücklich Verteilungskopien für
**Vorhersagen und Auswertung**. Persönliche Dateipfade und Trainings-Resume-
Metadaten wurden daraus entfernt; die originalen Gewichtsdateien wurden nicht
verändert. Die ursprünglichen lokalen Manifeste bleiben unverändert erhalten.

`train_rl_policy.py --resume` benötigt den vollständigen ursprünglichen
Trainingsordner: Originalmanifest und Trainingscheckpoint, bei Dreamer zusätzlich
die referenzierten Lern- und Prüfepisoden. Diese Daten werden hier nicht
mitgeliefert. Dass Dreamers Gewichtsdatei auch Optimiererzustände enthält,
macht das Download-Paket ohne Episodendaten nicht zu einem vollständigen
Resume-Paket. Die bestehenden Pfad-/GPU-Bedingungen gelten weiterhin.

Nur eigene oder vertrauenswürdige PyTorch-/ZIP-Dateien laden. Das Herunterladen
oder Laden führt kein weiteres Training aus. Ein neuer Trainingslauf kann
unabhängig von diesen Testgewichten aus dem Quellcode gestartet werden.
