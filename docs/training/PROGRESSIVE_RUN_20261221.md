# Fortschritt des frischen Monte-Carlo-Laufs am 21.12.2026

Ausgangspunkt ist Commit 0751ca750497d84e95c5145bce0a252bb0f90ae2 auf Foroogh mit der neuen Pufferprüfung und progressiven Warte-Strafe. Der lokale Trainingspfad ergänzt die [Übergabe](NEXT_CHAT_MC1000.md) um --development-every 100. Der Parameter wird mit den Trainingseinstellungen gespeichert. Das Intervall muss ein Vielfaches der Sammlungsgröße sein und erfordert --checkpoint-every 1.

## Dateien

- rl_runs/logs enthält den Aufruf, den GPU- und Paketstand sowie getrennte Konsolen- und Fehlerausgaben.
- rl_runs/monte_carlo_progressive_1000_NEW_PC enthält nach der Kalibrierung das Manifest und die rollierende Trainingssicherung.
- episodes.jsonl enthält die Episoden nach Lernphasen in Empfangsreihenfolge. Für unvollständige Episoden ist cost_complete falsch. Bei technischen Fehlern ohne Abschlussmeldung gibt es keine gelernte Episode. Fehler stehen im Fehlerprotokoll und gegebenenfalls im Fehlerbericht.
- collections.jsonl enthält Loss, Adam-Schritte je Sammlung, Gesamtzähler und Dauer ohne Entwicklungsprüfung.
- checkpoint_0100.pt bis checkpoint_1000.pt sind separate Archivdateien. development_0100_deterministic.json und development_0100_stochastic.json sind Beispiele für die zugehörigen Berichte mit SHA-256. Dateien mit .partial.json sind vorläufig.
- Für Zwischenprüfungen gelten Simulations-Seeds 41 und 42, stochastisch jeweils Policy-Seed 501. Erst nach Trainingsende sind die Seeds 91 bis 100 für den Abschlussvergleich vorgesehen.

## Unterbrechung

Nur bei beendetem Trainer und nach Sicherung des gesamten Laufordners im Projektstamm fortsetzen. Der Checkpoint ist maßgeblich. Bei einem Abbruch zwischen dem Schreiben der Protokolle und der Sicherung werden vorauseilende Zeilen beim Fortsetzen zurückgenommen. Bereits abgeschlossene Prüfberichte bleiben erhalten.

```powershell
.\.venv\Scripts\python.exe -u sources/tools/train_rl_policy.py --resume rl_runs/monte_carlo_progressive_1000_NEW_PC
```

Training-Live.cmd liest das Protokoll des ersten Starts. Bei manueller Fortsetzung die neue Konsole beobachten.
