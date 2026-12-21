# Pufferabsicherung für alle Steuerungen

## Warum wurde der Generator geändert?

Im untersuchten deterministischen Lauf mit Simulations-Seed 42 trat eine
Produktionsblockade auf. Ein Seitenroboter nahm einen neuen Job auf, obwohl
dessen festgelegter Maschinen-Eingang bereits voll war. Gleichzeitig war der
Maschinen-Ausgang voll. Der beladene Roboter konnte weder seinen Job ablegen
noch den Ausgang leeren.

Zusätzlich sagten zwei Roboter nacheinander Lieferungen an denselben letzten
freien Pufferplatz zu. Während der Fahrt war der Platz physisch noch leer und
wurde deshalb zuvor nochmals angeboten.

Das waren Probleme der gemeinsamen Aktionserzeugung und Kapazitätszusagen,
nicht allein ein Zeichen für zu wenig Warte-Strafe.

## Die beiden Schutzregeln

1. **Vor einer Roboteraufnahme das aktuelle Ablageziel prüfen.**
   `SpineActionGenerator` betrachtet den Roboter probeweise mit dem angebotenen
   Job. Die vorhandene Place-Erzeugung muss mindestens eine gültige
   Nicht-Warten-Aktion liefern. Andernfalls entfällt dieser Pick-Kandidat.
   Vorhandene Routenentscheidungen werden nicht geändert. Reihenfolge und
   Payload der verbleibenden Kandidaten bleiben erhalten; Warten bleibt möglich.

2. **Zugesagte Zielplätze reservieren.**
   `place_main_robot`, `place_corridor_arm_robot` und `process_machine_job`
   benötigen je einen freien Platz im tatsächlichen Zielpuffer. Die Bridge
   reserviert diese Plätze vor dem Zustellen der Aktionen. Eine Maschine hält
   ihre Zusage für den Ausgang also auch während der Bearbeitung.

Die Reservierung endet, sobald der erwartete Job physisch im Ziel liegt.
Fordert das ausführende Objekt seine nächste Aktion an, wird eine gegebenenfalls
noch vorhandene eigene Reservierung ebenfalls entfernt. Eine beliebige
Zustandsmeldung allein gibt den Platz nicht frei.

## Mehrere Auswahlen im selben Snapshot

RL-, Heuristik- und Zufallssteuerung arbeiten auf einer eigenen Kopie der
dynamischen Zustände. Nach einer ausgewählten Place-/Process-Aktion wird der
freie Zielplatz darin sofort abgezogen. Spätere Objekte desselben
Entscheidungsdurchgangs sehen deshalb die schon vorgemerkten Zusagen.
Der ursprüngliche Snapshot bleibt unverändert.

Die Bridge prüft den gesamten Aktionssatz nochmals gegen die echten Puffer
und bestehende Zusagen. Eine ungültige Zusage wird als Fehler abgelehnt,
bevor Aktionen zugestellt werden; sie wird nicht heimlich durch Warten oder
eine andere Route ersetzt.

## Was bedeuten die Pufferwerte jetzt?

- `count`: tatsächlich im Puffer liegende Jobs.
- `capacity`: unveränderte physische Gesamtkapazität.
- `available_capacity`: noch freie Plätze **nach Abzug zugesagter Lieferungen**.
- `has_capacity`: ob danach noch ein freier Platz bleibt.

Alle Ansichten desselben Puffers erhalten dieselbe Korrektur. Es kommen keine
neuen Encoderfelder hinzu. Angekommene Lieferungen werden nicht gleichzeitig
als physische Belegung und Reservierung gezählt.

## Was bleibt unverändert, und was ist nicht garantiert?

Netzgewichte, Netzaufbau, globale Bewertungsgewichte, Reward und Warte-Strafe
werden durch diese Änderung nicht angepasst. Physische Puffer werden nicht
vergrößert. Die Regeln gelten gemeinsam für alle drei Steuerungen.

Die Pick-Prüfung untersucht nur die **aktuelle** Ablagemöglichkeit. Sie reserviert
noch kein zukünftiges Ziel für einen gerade erst aufgenommenen Job. Bis zur
späteren Place-Auswahl können andere Vorgänge Kapazität belegen. Andere
Blockadekreise bleiben ebenfalls möglich; dies ist keine allgemeine
Deadlockfreiheitsgarantie.

Ein altes Netz kann weiterhin geladen werden, bekommt aber veränderte
Kandidatenlisten und freie Kapazitätswerte. Bessere Ergebnisse danach wären
deshalb nicht allein auf bessere Netzgewichte zurückzuführen. Für neue lange
Trainingsläufe sind neue Referenz-/Kalibrierläufe mit diesem Code und ein
erneuter Pilot notwendig. Alte Experimente und ihre Berichte bleiben erhalten;
sie dürfen nicht als unter identischen Umgebungsregeln fortgesetzt gelten.

## Prüfung

Die Regressionstests prüfen unter anderem die problematische Aufnahme,
weiterhin erlaubtes Leeren des Ausgangs, gleichzeitige Zusagen, Zusagen während
der Fahrt, Ankunft ohne Doppelzählung und unveränderte ursprüngliche Snapshots.
Die vollständige Testsammlung bestand nach der Umsetzung mit 458 Tests.

Die erneuten Simulationsläufe mit unverändertem Pilotnetz und unveränderter
Zeitgrenze von 1622 Simulationsstunden sind separat protokolliert:
`rl_runs/diagnostics/flow_safety_20261221_1240/`.

| Kontrolle | Fertige Jobs | Ergebnis |
| --- | ---: | --- |
| Pilotnetz, deterministisch, Seed 42 | 21/24 | Zeitlimit; zuvor untersuchter Lauf: 0/24 |
| Pilotnetz, deterministisch, Seed 41 | 21/24 | Zeitlimit |
| Standardheuristik, Seed 42 | 24/24 | Regulär beendet bei Simulationszeit 774 |
| Zufallssteuerung, Seed 42, Policy-Seed 501 | 24/24 | Regulär beendet bei Simulationszeit 964 |

In beiden Netzläufen ist der Hauptroboter am Ende leer und wählt Warten,
obwohl gültige Abholaktionen angeboten werden. Kein Roboter steckt dort in
einem physischen Einlagervorgang fest; es gibt keine aktiven Zielreservierungen.
Die ursprüngliche Blockade tritt in diesen Läufen nicht wieder auf. Das
Warteverhalten des unveränderten Netzes ist damit aber noch nicht behoben.
Die unvollständigen Läufe ergeben keinen gültigen Kostenvergleich mit den
vollständigen Vergleichsläufen.

Der gespeicherte Originalzustand vor Entscheidung 133 wurde zusätzlich
erneut geprüft: Von neun Kandidaten verbleiben genau die beiden möglichen
Ausgangs-Abholungen und Warten. Die sechs aktuell nicht ablegbaren
Eingangs-Abholungen entfallen; die verbleibenden Payloads bleiben unverändert.

Die Vergleichsläufe nutzen die bestehende Abschlussdefinition der Simulation:
`mark_finished()` erfolgt vor der letzten Einlagerungswartezeit am Endpuffer.
Beim globalen Simulationsstopp kann deshalb die letzte Endlieferung noch
reserviert und der letzte Job noch am Hauptroboter sein. Das ist keine
vorzeitige Freigabe einer Reservierung und wurde hier nicht umdefiniert.

Dies sind begrenzte Entwicklungskontrollen, keine allgemeine Freigabe für
mehrtägiges Training. Ein Diagnose-Stopp nach 2000 externen Entscheidungen
wäre kein Episodenlimit und kein erfolgreicher Abschluss; in den beiden
Netzläufen wurde tatsächlich das bestehende Simulationszeitlimit erreicht.

Der anschließend festgelegte frische Trainingspilot ist unter
[Pilot nach der Pufferabsicherung](FLOW_SAFETY_PILOT.md) beschrieben.
