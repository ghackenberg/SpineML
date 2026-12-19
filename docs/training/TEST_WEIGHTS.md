# Gespeicherte Testgewichte herunterladen und laden

Die Monte-Carlo-Testgewichte gibt es im
[Release `rl-test-weights-2026-12-15`](https://github.com/ghackenberg/SpineML/releases/tag/rl-test-weights-2026-12-15).
Sie sind separate Release-Anhänge, nicht Bestandteil von **Code → Download ZIP**.
Der passende Quellcode liegt auf dem Branch `Foroogh`, mindestens Commit `e52a591`.

## Downloads und bisheriger Lernumfang

- [Monte-Carlo-Paket](https://github.com/ghackenberg/SpineML/releases/download/rl-test-weights-2026-12-15/monte-carlo-testgewichte-20261215.zip):
  ungefähr 1,1 MB; zwei regulär beendete Lern-Episoden, 1.562 Entscheidungen,
  194 Adam-Schritte. Enthält den unveränderten Vorhersageexport `model.pt`.
- [SHA-256-Prüfsummen](https://github.com/ghackenberg/SpineML/releases/download/rl-test-weights-2026-12-15/SHA256SUMS.txt)
  zum Prüfen der Downloads, z. B. mit `Get-FileHash -Algorithm SHA256`.

Das Paket enthält Gewichte für Vorhersagen. Entpacke es unter `rl_runs/downloaded_weights`.
Für den Test mit der lokalen Fabrikdatei dient folgender Befehl im Projektordner.

```powershell
.\.venv-reinforce\Scripts\python.exe sources/tools/evaluate_rl_policy.py --run-dir rl_runs/downloaded_weights/monte-carlo-testgewichte-20261215 --model sources/examples/normal/example-5.py --seeds 49 50 --skip-comparisons
```

Der Befehl führt Salabim aus und speichert `evaluation.json` im Paketordner.
Das Paket enthält keinen vollständigen Trainingsstand für `--resume`.
Nur vertrauenswürdige Gewichte laden.
