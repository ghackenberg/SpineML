# Stochastische Folgeprüfung vom 19./20. Dezember 2026

Die vorab festgelegten **25 Läufe sind vollständig abgeschlossen**: keine
fehlenden oder doppelten Kombinationen, keine Fehler und kein Zeitlimit.
Das vorhandene Netz wurde nur ausgewertet, nicht weitertrainiert.

## Prüfplan

- Ein eingefrorenes Netz nach 50 Trainingsepisoden, aus
  `rl_runs/calibrated_pilot_20261219/training/model.pt`.
- Fabrik `sources/examples/normal/example-5.py`; unveränderte Bewertung und
  kalibrierte Grenze von 1622 Simulationsstunden, kein Entscheidungslimit.
- Simulations-Seeds 83–87; jeder mit den Policy-Seeds 501, 502 und 503:
  15 stochastische Netzläufe.
- Random und Standardheuristik je einmal auf denselben fünf Simulations-Seeds;
  ihre bisherige Policy-Seed-Regel bleibt unverändert (Policy-Seed = Simulations-Seed).
- Netzmittel: zuerst drei Zufallsfolgen innerhalb eines Simulations-Seeds,
  anschließend gleich gewichtet über die fünf Simulations-Seeds.

## Ergebnis

Niedrigere gewichtete Kosten sind günstiger. Produktqualität wird zusätzlich
getrennt berichtet; ein abgeschlossener Job muss kein intaktes Produkt sein.

| Steuerung | Vollständige Läufe | Mittlere Kosten | Intakte Produkte je 24 Jobs | Ausschuss | Herabgestuft |
| --- | ---: | ---: | ---: | ---: | ---: |
| Netz, stochastisch | 15/15 | 16,499 | 20,07 | 3,07 | 0,87 |
| Random | 5/5 | 15,290 | 20,80 | 2,40 | 0,80 |
| Standardheuristik | 5/5 | 12,046 | 15,00 | 4,40 | 4,60 |

In jedem der fünf Simulationsfälle liegen die mittleren Netzkosten über beiden
Referenzen. Damit zeigt dieser Pilot **keine Verbesserung der globalen Kosten
durch das Netz**. Gegenüber der Heuristik entstehen allerdings mehr intakte
Produkte. Die niedrigen Heuristikkosten bedeuten deshalb nicht, dass sie bei
jeder einzelnen Qualitätskennzahl besser ist.

Die stochastische Steuerung beendet hier alle Episoden innerhalb der
unveränderten Zeitgrenze. Das passt zur vorherigen
[Diagnose des argmax-Stillstands](ACTION_SELECTION_DIAGNOSIS.md), beweist aber
keine allgemeine Zuverlässigkeit auf anderen Fabriken oder Seeds.

## Aussagegrenzen und Nachweise

Ein [numerischer Auszug mit allen 25 unveränderten Laufdatensätzen](results/stochastic_validation_20261220.json)
ist im Repository enthalten. Er enthält außerdem Bewertungsgewichte,
Zeitreferenzen, Eingabe-Prüfsummen und die gruppierten Auswertungen; lokale
absolute Pfade, das vollständige Eingabeschema und Netzgewichte sind ausgelassen.

Es sind **fünf Umweltfälle**, nicht 15 unabhängige Fabrikfälle. Die Referenzen
haben nur eine Policy-Zufallsfolge pro Fall; ihre Auswahlvarianz wird nicht
separat geschätzt. Es gibt keine nachträgliche Auswahl günstiger Seeds oder
eines besseren Checkpoints. Die Seeds 83–87 sind nun ausgewertete Fälle und
keine noch unberührten Testfälle für spätere Modellauswahl.

Die vollständigen lokalen Daten liegen unter
`rl_runs/stochastic_validation_20261219/`: `PLAN.md`, `evaluation.json`,
`analysis.json`, `RESULT.md` und beide Konsolenlogs. Der Rohbericht hat SHA-256
`f7eebb0cde9702bf340d30b022b7eea1b275fb1e9ecada77fc6d891ec999538c`.
Die berichtete Auswertungszeit beträgt rund 31 Minuten 46 Sekunden.

Netz-, Manifest- und Fabrik-Prüfsummen wurden bestätigt. Auch alle 45 alten
Modell-/Sicherungsdateien stimmen weiterhin mit `trained_models/monte-carlo/SHA256SUMS`
überein. Vor dem Lauf bestanden 146 Tests, darunter elf neue Tests für die
getrennten Seeds, die vollständige Kombinationstabelle und Fehlerfälle.

Globale Auswahlstandards bleiben unverändert. Stochastische Verwendung wird
ausdrücklich mit `--stochastic` beziehungsweise `deterministic=False` gewählt.
