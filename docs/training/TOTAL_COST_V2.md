# Vergleich der drei Warte-Strafen mit completion_v2

Der Produktionswert P bleibt in global_cost erhalten. Das ermöglicht die Auswertung der bisherigen sieben Kennzahlen und Gewichte. Für den Vergleich ist mean_total_cost maßgeblich. Kleinere Werte sind besser.

Bei vollständiger Produktion ist die Basisbelohnung B = 1/(1+P). Bei Zeitlimit ist B = −0,5 − 0,5 × Anteil unfertiger Jobs. Damit kann eine fast leere Fabrik ihre künstlich niedrigen Teilkosten bei Abbruch nicht als Erfolg verbuchen.

Gesamtkosten pro Episode sind 1 − B + 0,0001 × freiwillige Warteentscheidungen. Die drei Netze und die Vergleichssteuerungen verwenden denselben Tarif. Der Mittelwert enthält dadurch 0,5 × (1 − Erfolgsquote) für Abbrüche sowie den anteiligen Zuschlag für offene Jobs. Es gibt keinen zweiten Abzug für dieselben Abbrüche. Für fehlende oder technisch fehlerhafte Auswertungsläufe wird kein Gruppenmittel gebildet.

Der Lernreturn bei Gamma 1 ist B minus der tatsächlichen progressiven Warte-Strafe. Der einheitliche Vergleichstarif wird beim Lernen nicht zusätzlich abgezogen. So bleibt der Kontrolllauf ohne Warte-Strafe. Für alle drei Läufe gelten je 200 Episoden und Prüfungen bei 100 und 200. Die beiden Faktoren 0,5 und der gemeinsame Tarif sind Versuchsentscheidungen, keine empirisch optimierten Gewichte.
