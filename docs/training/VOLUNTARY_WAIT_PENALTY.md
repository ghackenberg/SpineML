# Optionaler Reward-Abzug bei freiwilligem Warten

Es gibt den bisherigen Modus `constant` und zusätzlich den
[begrenzt progressiven Modus](PROGRESSIVE_WAIT_PENALTY.md), der wiederholtes
freiwilliges Warten desselben Objekts zunehmend bestraft. Die folgenden
Berechnungen und der abgeschlossene Zwölf-Episoden-Pilot beschreiben
ausdrücklich den konstanten Modus.

Mit `--voluntary-wait-penalty 0.0001` erhält die gewählte Warteaktion einen
kleinen negativen Zwischenreward, **wenn zugleich mindestens ein gültiger
Nicht-Warten-Kandidat angeboten wurde**. Sind nur Warteaktionen möglich,
entsteht kein Abzug. Ungültige, maskierte Alternativen zählen nicht.

Die Aktion bleibt auswählbar. Der ActionGenerator und die Aktionsmaske werden
nicht verändert. Automatisch übernommene Einzelkandidaten sind keine externe
Netzentscheidung und erhalten diesen Abzug nicht.

## Was lernt das Netz daraus?

Der Abzug ist eine feste Vorgabe, keine mit der Trainingsdauer wachsende
Strafe. Im Laufe des Trainings kann das Netz daraus lernen, solche
Warteentscheidungen seltener zu wählen. Das ist keine Erfolgsgarantie.
Auch Warten mit einer anderen gültigen Alternative kann sinnvoll sein;
der Abzug bevorzugt bewusst die Nicht-Warten-Auswahl.

Die globale Kostenformel, ihre Gewichte und die Basis-Endbelohnung aus
`RLReward` bleiben unverändert:

```text
Zwischenschritt ohne freiwilliges Warten:  0
Zwischenschritt mit freiwilligem Warten:  -0.0001
Reguläres Ende:                           1 / (1 + global_cost)
Simulationszeitlimit:                    -1
```

Auch beim letzten Schritt wird ein dort fälliger Warteabzug zusätzlich
abgezogen. Bei Gamma 1 ist der gesamte Trainingsreturn deshalb:

```text
Basis-Endbelohnung - Anzahl freiwilliger Wartewahlen * Strafsatz
```

Beispiel: Endbelohnung `0.06` und 100 solche Wartewahlen ergeben bei
Strafsatz `0.0001` einen Trainingsreturn von `0.05`. REINFORCE verwendet
für jeden Eintrag die Summe seiner noch folgenden Rewards, nicht einfach
denselben gesamten Episodenreturn für alle Einträge. Damit können sich
die Lernsignale innerhalb einer Episode unterscheiden.

Diese Ergänzung **ändert das Trainingsziel**. Für den Steuerungsvergleich
bleiben die gemeinsamen Produktionskosten maßgeblich; ein kleinerer
Trainingsreturn allein beweist weder eine bessere noch eine schlechtere
Steuerung. Der Strafsatz ist ein Versuchsparameter, kein erwiesenes Optimum.

## Konfiguration und Protokoll

Standard ist `0.0`, also ausgeschaltet. Bestehende Modelle und Kontexte ohne
diesen Eintrag verwenden weiterhin `0.0`; ihre gespeicherten Signaturen
werden nicht nachträglich verändert. Beim Fortsetzen eines Trainings darf
der Strafsatz nicht geändert werden. Für den Vergleich wird frisch trainiert.

Die derzeitige `past-episode-mean`-Lernbaseline unterstützt ausschließlich
terminale Rewards. Deshalb wird der Warteversuch mit `--baseline-mode none`
ausgeführt; eine Kombination mit positivem Warteabzug wird abgelehnt.

`info` trennt die Werte ausdrücklich:

| Feld | Bedeutung |
| --- | --- |
| `base_reward` | Reward dieses Schritts vor dem Warteabzug. Am Ende die Basis-Endbelohnung. |
| `wait_penalty` | Positiver Betrag des aktuellen Abzugs. |
| `voluntary_wait_chosen` | Ob diese Wahl die Wartebedingung erfüllt. |
| `voluntary_wait_count` | Anzahl solcher Wahlen seit Episodenstart, auch bei Strafsatz 0. |
| `episode_wait_penalty` | Summe der bisher abgezogenen Beträge. |
| `episode_training_return` | Summe der tatsächlich zurückgegebenen Rewards. |
| `voluntary_wait_streak` | Aktuelle freiwillige Wartefolge des entscheidenden Objekts. |
| `wait_penalty_multiplier` | Verwendeter Multiplikator: konstant 1 oder progressiv bis zur Obergrenze; bei nicht qualifizierender Wahl 0. |
| `episode_wait_penalty_units` | Summe der verwendeten Multiplikatoren; für den progressiven Gesamtbetrag maßgeblich. |

## Kurzer kontrollierter Pilot

`sources/tools/run_wait_penalty_experiment.py` verwendet den abgeschlossenen
Zwölf-Episoden-Lauf ohne Lernbaseline als historische Kontrolle. Er trainiert
zunächst zwei neue Episoden ohne Strafe und prüft Anfangsgewichte,
Zufallszustände, erste Aktionen und Produktionskosten sowie die Gewichte nach
der ersten Lernphase auf Gleichheit mit dieser Kontrolle. Erst wenn das
passt, startet ein frisches Netz mit Warteabzug für zwölf Episoden.

Beide Vergleichsnetze verwenden Gamma 1, Netz-Seed 201, zwei Worker, zwei
Episoden pro Sammlung, Batchgröße 64 und Lernrate 0.0001. Nach dem Training
werden vollständige stochastische Läufe auf den Entwicklungs-Seeds 41/42
und kurze deterministische sowie stochastische Aktionsdiagnosen verglichen.
Die ursprünglichen MC201-Gewichte bleiben unverändert.

Eine Startdiagnose mit 200 Entscheidungen ist keine vollständige Auswertung.
Entscheidend ist nicht nur weniger Warten: Wir prüfen Freigaben, erledigte
Jobs, mögliche neue Stillstände und die unveränderten Produktionskosten.
Ein Netz-Seed und zwölf Episoden erlauben noch kein Urteil über mehrtägiges
Training. Die Entwicklungs-Seeds sind kein unangetasteter Abschlusstest.

Vorab festgelegte Auswertung: Ein Wechsel von `wait_job` zu einem späteren
dauerhaften `wait_main_robot` zählt nicht als gelöstes Warteproblem. Wir
vergleichen auf beiden Seeds dieselben ersten 200 Entscheidungen und nennen
erledigte Jobs sowie wiederholte Wartewahlen trotz Alternativen. Vollständige
stochastische Produktionskosten werden separat verglichen. Ein bloßer
Rückgang der Trainings-Wartezahl oder ein anderer Loss genügt nicht.

## Ergebnis des Piloten vom 21.12.2026

Der lokale Versuch `rl_runs/experiments/wait_penalty_20261221_1059` ist
abgeschlossen. Die Gleichheitsprüfung ohne Strafe und die Kontrolle der
tatsächlich gelernten Rewards bestehen. Beide Vergleichsnetze beenden ihre
zwölf Trainingsepisoden regulär.

Auf beiden Entwicklungs-Seeds wählt die Kontrolle deterministisch 200-mal
`wait_job`. Das Strafnetz gibt stattdessen 24 Jobs frei, wählt danach aber
176-mal hintereinander `wait_main_robot`, obwohl Abholaktionen gültig sind.
Im letzten beobachteten Zustand ist weiterhin kein Job erledigt. Das ist
ein verschobener Stillstand, keine vollständige Lösung.

Die vollständigen stochastischen Läufe beenden bei beiden Netzen alle
Jobprozesse. Ihre mittleren globalen Kosten betragen ohne Strafe 16.044357,
mit Strafe 17.260220 (in diesen zwei Fällen 7.58 Prozent höher). Ein Seed
verbessert sich knapp, der andere verschlechtert sich deutlich. Der kleine
Versuch belegt weder einen Gesamtvorteil noch generelle Wirkungslosigkeit.
Die Option bleibt standardmäßig ausgeschaltet; kein langer Lauf wurde gestartet.

Der spezielle Versuchsrunner benötigt die lokalen historischen Kontrolldateien.
Er ist keine allgemeine Startanleitung für andere PCs. Die normale
Trainingsoption funktioniert unabhängig von diesen Pilotdateien.

Der zwischenzeitlich besprochene feste 50-Episoden-Vergleich wurde nicht
gestartet und nach der Präzisierung des Nutzers verworfen. Die gewünschte
Änderung ist stattdessen [begrenzt zunehmendes Warten pro Objekt](PROGRESSIVE_WAIT_PENALTY.md),
nicht bloß ein höherer konstanter Strafsatz.
