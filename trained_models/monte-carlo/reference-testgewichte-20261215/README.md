# Monte-Carlo-Testgewichte

`model.pt` stammt aus zwei abgeschlossenen Lern-Episoden mit 1.562 Entscheidungen
und 194 Adam-Schritten. Das ist ein getesteter kleiner Lernlauf, kein Nachweis
einer guten Produktionssteuerung. Die Gewichtsdatei wurde nicht verändert.

1. Den aktuellen Branch `Foroogh` des SpineML-Projekts herunterladen.
2. Python 3.12 und die CUDA-Pakete wie in `docs/training/NEW_PC_SETUP.md` einrichten.
3. Dieses Paket z. B. nach `rl_runs/downloaded_weights` entpacken.
4. Die Befehle im **Projektordner** ausführen. Der Pfad unter `--run-dir` muss auf
   den Ordner zeigen, der `manifest.json` und `model.pt` enthält.

```powershell
.\.venv-reinforce\Scripts\python.exe sources/tools/evaluate_rl_policy.py --run-dir rl_runs/downloaded_weights/monte-carlo-testgewichte-20261215 --model sources/examples/normal/example-5.py --seeds 51 52 --skip-comparisons
```

Dieser Befehl startet echte Salabim-Auswertungen; sie können länger dauern und
werden nicht automatisch nach einer bestimmten realen Zeit beendet. Zuerst GPU,
Ressourcenüberwachung und Ausgabeordner prüfen. Die Seeds 51 und 52 waren für die
Auswertung reserviert; die Auswertungen gehören nicht zum abgeschlossenen Training.

Das Manifest ist eine **Verteilungskopie für Vorhersagen**. Es enthält statt eines
persönlichen Rechnerpfads den Windows-Platzhalter
`C:/SpineML/sources/examples/normal/example-5.py`. Deshalb den tatsächlichen Pfad
mit `--model` übergeben. Die Fabrikdatei muss inhaltlich unverändert sein.

Dieses Paket ist nicht für `train_rl_policy.py --resume` vorgesehen. Dafür wären
das ursprüngliche Manifest und `training_checkpoint.pt` nötig. Nur eigene oder
vertrauenswürdige PyTorch-Dateien laden.
