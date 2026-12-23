# Gesamtkosten für den Vergleich der drei neuen Läufe

Für production_v3 gilt K = P + 20 × U/N + W/D + 30 × A. Kleinere Werte sind besser.

- P ist die bisherige Produktionsbewertung global_cost mit unveränderten Gewichten und Referenzwerten. Bei einem Abbruch beziehen sich die Messwerte auf den bis dahin simulierten Zeitraum.
- U ist die Zahl unfertiger Jobs, N die Summe fertiger und unfertiger Jobs.
- W zählt freiwillige Warteentscheidungen. D zählt Entscheidungen mit Auswahl. Ohne Auswahl ist der Quotient null. Der Beitrag liegt zwischen null und eins.
- A ist eins beim Zeitlimit, sonst null. Im Mittel entspricht der letzte Beitrag 30 × (1 − Erfolgsquote). Ein technischer Fehler liefert keinen gültigen Gruppenmittelwert.

Die Gewichte 20, 1 und 30 sind für diesen Versuch gesetzt. Sie garantieren keinen Vorrang erfolgreicher Läufe bei beliebig hohen Produktionskosten. Daher Erfolgsquote und Produktionskennzahlen immer mitberichten.

Die gemeinsame Bewertung total_cost wird für Auswertungen und Episodenprotokolle berechnet. Der Lernreturn bleibt für Gamma 1 die Basisbelohnung abzüglich der jeweiligen progressiven Warte-Strafe. Bei regulärem Abschluss ist die Basisbelohnung 1/(1+P), bei Zeitlimit −0,5 − 0,5 × U/N. Das Netz ohne Warte-Strafe erhält keinen Abzug. Die Zwischenprüfungen erfolgen bei 100 und 200 Episoden auf den Seeds 41 und 42.
