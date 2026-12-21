# Monte Carlo für Example 5 · Seed 201

Der Lauf endete am 21.12.2026 um 01:53 MEZ mit 1.000 Episoden. 993 Produktionsläufe endeten regulär, 7 erreichten die Zeitgrenze. Das sind Trainingsdaten. Der Vergleich mit der Heuristik auf den reservierten Seeds 91–100 steht noch aus.

Für die Vorhersage model.pt und manifest.json gemeinsam verwenden. Befehle mit dem Projektstamm als Arbeitsverzeichnis ausführen. [Trainingsparameter](../../../docs/training/run-201/TRAINING_CONFIG.md) und [Abschlussbericht](training_report.json).

Das Vorhersagemodell ist bytegleich mit dem Original. Die Veröffentlichungskopie des Manifests verwendet sources/examples/normal/example-5.py als relativen Pfad. Im Trainingscheckpoint wurde nur der dazugehörige Wert training_signature neu berechnet. Alle anderen gespeicherten Werte wurden nach dem Laden verglichen. SHA256SUMS gilt für die veröffentlichten Dateien.

Die beiden Protokolle enthalten Start und Fortsetzung. Die Laufzeitangabe im Abschlussbericht gilt nur für den letzten Aufruf.