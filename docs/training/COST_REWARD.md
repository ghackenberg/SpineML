# Training mit kostenbasierter Endbelohnung

Die drei separaten Läufe mc_cost_reward_strong_200, mc_cost_reward_weak_200 und mc_cost_reward_control_200 starten mit Seed 201 und frischen Gewichten. Jeder Lauf umfasst 200 Episoden. Der übergebene Parameter --training-wait-weight aktiviert das neue Verfahren. Für alte Checkpoints ohne diesen Parameter bleiben die bisherigen Rewards erhalten.

K = P + 20 × U/N + b × W/D + 30 × A

P sind die sieben gewichteten Produktionskennzahlen. U/N ist der Anteil unfertiger Jobs, W/D der Anteil freiwilliger Warteentscheidungen an den Entscheidungen mit Auswahl (bei null Entscheidungen null). A ist 1 bei Zeitlimit und sonst 0. Die Gewichte sind Versuchseinstellungen. Die Formel garantiert keinen Vorrang erfolgreicher Episoden bei beliebig hohen Produktionskosten.

Der Trainingswert b ist 1, 0,1 beziehungsweise 0. Für die Vergleichskennzahl total_cost ist b für alle Steuerungen 1. training_cost verwendet das jeweilige Trainingsgewicht. Alle Zwischenrewards sind null. Der Endreward ist 1/(1+training_cost), auch bei Zeitlimit. Der Diagnosewert wait_penalty ist die Differenz zur Belohnung ohne Wartekosten. Es gibt keinen zusätzlichen progressiven Abzug.

Bei Gamma 1 wird für die Gewichtsanpassung der Mittelwert der Returns früherer Sammlungen abgezogen (past-episode-mean). Die erste Sammlung verwendet 0. Das Verfahren bleibt Monte Carlo REINFORCE. Die abgezogene Baseline ist unabhängig von der Heuristikkalibrierung.

Die Entwicklungstests laufen bei 100 und 200 Episoden mit den Seeds 41 und 42. Die reservierten Testseeds 91 bis 100 bleiben davon getrennt. Für Vergleiche zwischen den Netzen werden total_cost und Erfolgsquote gemeinsam berichtet. Ein einzelner Trainingsseed pro Einstellung erlaubt nur einen ersten Vergleich.
