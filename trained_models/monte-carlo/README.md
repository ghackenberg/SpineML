# Monte Carlo für Example 5

Die fünf Ordner mc_101 bis mc_105 enthalten jeweils einen unabhängigen Trainingslauf mit Tianshou REINFORCE über 1.000 Episoden. Die Nummer ist der Trainingsseed. Alle Läufe verwenden sources/examples/normal/example-5.py. Die Trainingsszenarien verwenden Seeds 1 bis 30, die Baseline 31 bis 40.

- model.pt und manifest.json gehören zusammen. Zum Auswerten den gesamten Laufordner angeben.
- training_report.json unterscheidet regulär abgeschlossene Episoden und Episoden am Limit. Bei fortgesetzten Läufen beziehen sich Zeitangaben auf den letzten Aufruf.
- training_checkpoint.pt, snapshot_*.pt und die beiden Backups in mc_101 enthalten Trainingsstände. Für weitere Trainings zuerst eine Arbeitskopie unter rl_runs anlegen.
- SHA256SUMS enthält die Prüfsummen aller 45 Gewichtsdateien inklusive Referenzmodell relativ zu diesem Ordner.

## Auswertung

Im Projektstamm mit aktivierter Python-Umgebung ausführen. Für einen fairen Vergleich dieselben Testseeds für alle fünf Netze und die Heuristik verwenden. Der Aufruf kann Berichte im Laufordner schreiben.

```powershell
python sources/tools/evaluate_rl_policy.py --run-dir trained_models/monte-carlo/mc_101 --model sources/examples/normal/example-5.py --seeds 49 50
```

## Begleitdaten

pilot_mc enthält einen separaten Vorversuch über zehn Episoden. reference-testgewichte-20261215 enthält die älteren Testgewichte samt Manifest und Auswertung. Diese Ergebnisse gehören zu keinem der fünf Hauptläufe. Die Protokolle enthalten auch frühere Abbrüche und Neustarts. Lokale Benutzerpfade wurden entfernt.

scripts archiviert die Windows-Hilfsskripte des Experiments. Sie setzen den Projektstamm als Ablageort, eine lokale .venv und für den Referenzlauf die alten Testgewichte unter rl_runs/downloaded_weights voraus. Für die Referenz den Ordner reference-testgewichte-20261215 nach rl_runs/downloaded_weights/monte-carlo-testgewichte-20261215 kopieren. study.py setzt SPINEML_WAIT_SECONDS auf 900. Bei einer verzögerten Simulationsantwort protokolliert die Umgebung nach dem regulären Timeout den Aufrufstapel und wartet die verbleibende Zeit ab. Ohne diese Variable gilt der reguläre Timeout.

Die Skripte werden zum Laden der Modelle nicht benötigt.