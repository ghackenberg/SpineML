# Wiederholtes freiwilliges Warten zunehmend bestrafen

Diese Regel ergänzt den bisherigen konstanten Warteabzug. Der Grundbetrag
wird nicht pauschal für alle Entscheidungen erhöht: Wiederholte freiwillige
Wartewahlen **desselben Objekts** werden schrittweise teurer, bis zu einer
festgelegten Obergrenze.

```text
--voluntary-wait-penalty 0.0001
--voluntary-wait-penalty-mode progressive
--voluntary-wait-penalty-cap 10
```

## Die genaue Strafbedingung

Der gewählte Kandidat ist `wait_*` und mindestens ein maskengültiger
Nicht-Warten-Kandidat wurde ebenfalls angeboten. Nur dann entsteht ein
Warteabzug. Sind nur Warteaktionen gültig, bleibt die Auswahl straffrei.
Die Kandidatenliste und ihre Maske werden weder verändert noch eingeschränkt.

Die Umgebung merkt sich je `current_object_id` die bisherige Wartefolge.
Es zählen die aufeinanderfolgenden externen Netzentscheidungen für dieses
Objekt, nicht alle Entscheidungen anderer Objekte dazwischen:

| Netzentscheidung für Roboter A | Multiplikator bei Obergrenze 10 | Abzug bei Grundbetrag 0.0001 |
| --- | ---: | ---: |
| Erste freiwillige Wartewahl | 1 | 0.0001 |
| Zweite freiwillige Wartewahl | 2 | 0.0002 |
| Dritte freiwillige Wartewahl | 3 | 0.0003 |
| Zehnte freiwillige Wartewahl | 10 | 0.0010 |
| Weitere freiwillige Wartewahl ohne Unterbrechung | 10 | 0.0010 |
| Nicht-Warten wählen | 0, Folge zurückgesetzt | 0 |
| Nur Warteaktionen gültig | 0, Folge zurückgesetzt, sofern extern angefragt | 0 |
| Nach der Rücksetzung erneut freiwillig warten | 1 | 0.0001 |

Eine Entscheidung für Roboter B setzt die Folge von Roboter A nicht zurück
und erhöht sie auch nicht. Bei einer neuen Episode werden alle Folgen
gelöscht. Ungültige Aktionen, Simulationsfehler und Kommunikationsfehler
erhöhen die neuen Strafzähler nicht.

Einzelkandidaten übernimmt `RLSimulationPolicy` normalerweise automatisch.
Sie sind keine externen Netzentscheidungen und erhalten diesen Abzug nicht.
Die Umgebung kennt deshalb nur die Entscheidungen, die ihr tatsächlich
übermittelt wurden. Die Regel ist insbesondere kein zusätzlicher Nachweis,
dass in der gesamten Fabrik zwischenzeitlich nichts Produktives passiert ist.

## Was tatsächlich gelernt wird

```text
Abzug = Grundbetrag * min(Wartefolge dieses Objekts, Obergrenze)
Reward dieses Schritts = Basisreward - Abzug
```

Bei drei aufeinanderfolgenden freiwilligen Wartewahlen summiert sich der
Abzug auf `0.0001 + 0.0002 + 0.0003 = 0.0006`, nicht auf `0.0003`.
Nach jedem Schritt summiert `episode_wait_penalty_units` die verwendeten
Multiplikatoren. Bei Gamma 1 gilt daher:

```text
Gesamter Trainingsreturn
  = Basis-Endbelohnung - Grundbetrag * episode_wait_penalty_units
```

REINFORCE verwendet je Eintrag weiterhin die tatsächlich noch folgenden
Rewards. Globale Produktionskosten, ihre Gewichte, Zeitreferenzen und die
Basis-Endbelohnung aus `RLReward` ändern sich nicht. Auch beim letzten
Episodenschritt kann zusätzlich ein Warteabzug anfallen.

Der Actor erhält keine neue Eingabespalte; der Zähler wird von der Umgebung
verwaltet und in `info` protokolliert. Das Reward-Signal hängt damit zusätzlich
von früheren Entscheidungen ab. Die Architektur und die bisherigen Gewichte
werden nicht heimlich umgebaut.

## Obergrenze und Risiken

Die Obergrenze begrenzt den **Multiplikator pro Entscheidung**, nicht den
gesamten Episodenabzug und nicht die Anzahl erlaubter Warteaktionen.
Bei Grundbetrag `0.0001` und Obergrenze 10 kostet eine einzelne Wartewahl
höchstens `0.001`. Sehr viele solche Entscheidungen können insgesamt
trotzdem mehr kosten als die positive Endbelohnung beträgt.

Warten kann trotz gültiger Alternative sinnvoll sein. Die Regel ist eine
bewusste zusätzliche Trainingspräferenz, keine garantierte Verbesserung.
Auch frühere produktive Entscheidungen erhalten spätere Warteabzüge in
ihrem Return. Deshalb werden Wartezahl, reale Transport-/Maschinenaktionen,
erledigte Jobs und unveränderte globale Kosten getrennt betrachtet.

## Kompatibilität und Protokoll

Der normale Grundbetrag bleibt `0.0` und damit deaktiviert. Der Modus
`constant` bleibt die kompatible Voreinstellung. Alte Kontexte ohne die
neuen Felder werden lokal als `constant` mit Obergrenze 10 interpretiert;
ihre gespeicherten Signaturen werden nicht geändert. Modus und Obergrenze
werden in neuen Kontexten, Manifesten und Checkpoints gebunden und dürfen
beim Fortsetzen nicht gewechselt werden. Für den neuen Vergleich wird
frisch trainiert.

Zusätzlich zu Basisreward, aktuellem und aufsummiertem Abzug werden
`voluntary_wait_streak`, `wait_penalty_multiplier` und
`episode_wait_penalty_units` gespeichert. `voluntary_wait_count` bleibt die
Anzahl qualifizierter Wahlen, ist im progressiven Modus aber nicht gleich
der Summe der Multiplikatoren. Die derzeitige terminale Return-Lernbaseline
bleibt mit positivem Warteabzug inkompatibel (`--baseline-mode none`).

Die zwischenzeitlich besprochene Erhöhung auf zwei feste Strafsätze mit je
50 Episoden wurde verworfen und **nie gestartet**. Stattdessen wird die
begrenzte progressive Regel zunächst geprüft und in einem kurzen separaten
Pilot mit dem bereits vorhandenen konstanten Versuch verglichen.

## Ergebnis des ersten kurzen Piloten

Der lokale Versuch `rl_runs/experiments/progressive_wait_20261221_1140` ist
abgeschlossen. 208 ausgewählte Tests und die Kontrollphase bestehen. Der
progressive Pilot beendet alle zwölf Trainingsepisoden regulär.

Deterministisch werden zunächst tatsächlich Jobs transportiert und Maschinen
gestartet, statt schon bei der ersten Hauptroboterwahl endlos zu warten.
Bei verlängerter Prüfung scheitern aber beide Läufe am bestehenden Zeitlimit:
Seed 41 beendet neun von 24 Jobs und gerät später wieder in eine lange
freiwillige Wartefolge; Seed 42 beendet keinen Job und erreicht das Limit
bereits nach 143 aktiven Entscheidungen ohne freiwillige Wartewahl.
Die Umsetzung ist also geprüft, die Steuerung noch nicht zuverlässig gelöst.

Stochastisch enden beide Prüfläufe regulär. Ihre mittleren globalen Kosten
sinken gegenüber dem konstanten Pilot auf denselben zwei Entwicklungs-Seeds
von 17.260220 auf 14.988773 (13.16 Prozent). Das ist kein allgemeiner
Qualitätsnachweis und hebt die deterministischen Fehlschläge nicht auf.
Es wurde kein mehrtägiger Trainingslauf gestartet. Der ausführliche lokale
Bericht steht im Versuchsordner unter `FINDINGS.md`.
