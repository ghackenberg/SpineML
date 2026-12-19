# Abschlussvergleich: Monte Carlo und Vergleichssteuerungen

Aktueller Stand: [Zwischenbericht zu mc_101 vom 19. Dezember 2026](MC101_INTERIM_20261219.md).
Der Pilot wurde unvollständig beendet; der folgende größere Vergleich ist nicht durchgeführt.

## Ziel und unveränderte Eingaben

Geprüft wird die Produktionssteuerung in der echten Salabim-Simulation,
nicht der Trainings-Loss. Während der Auswertung wird kein Netz trainiert
und kein Gewichtssatz an die Testergebnisse angepasst.

- Fabrik: `sources/examples/normal/example-5.py`.
- Fünf feste Netzstände: `trained_models/monte-carlo/mc_101` bis `mc_105`.
- Gemeinsame globale Gewichte und Zeitreferenzen aus den identischen
  `artifact_context`-Einträgen ihrer Manifeste.
- Trainings-Seeds: 1–30; Referenz-Seeds: 31–40.
- Simulierte Zeitgrenze: 10.000 Stunden, unverändert aus dem Trainingskontext.
- Alle Modelle, Manifeste und Fabrikdateien werden vorab über ihre
  Konfiguration beziehungsweise SHA-256-Prüfsummen geprüft.

## Vergleichssteuerungen

Die Netze wählen jeweils den gültigen Kandidaten mit dem höchsten Actor-Wert.
Zufallssteuerung und Standardheuristik werden einmal pro Test-Seed als
gemeinsame Referenzen ausgeführt, nicht fünfmal mitgezählt.

Die Zufallssteuerung bevorzugt Nicht-Warteaktionen. Die Standardheuristik
enthält ihre dokumentierte begrenzte Exploration unter fast gleich guten
Aktionen. Beide erhalten einen eigenen, vom Simulationszufall getrennten
Policy-Zufallsgenerator. Der Vergleich untersucht diese implementierten
Steuerungen, nicht identische Aktionsauswahlregeln.

Eine optimierte Heuristik darf nur zusätzlich teilnehmen, wenn ein tatsächlich
gespeicherter optimierter Gewichtssatz samt Herkunft vorliegt. Ein Satz mit
Standardgewichten wird nicht als optimierte Heuristik bezeichnet.
Beim Vorbereiten dieses Vergleichs wurde kein solcher optimierter Satz gefunden.

## Zuerst ein Pilot, anschließend ein festgelegter Hauptvergleich

Der Pilot verwendet die Seeds **61 und 62**. Sie sind von den Trainings- und
Referenz-Seeds getrennt; die älteren Referenztests auf 49 und 50 werden nicht
wiederverwendet. Er prüft Datenpfade, Modellkompatibilität, Abschlussstatus
und Berichte. Zwei Seeds reichen nicht für eine belastbare Rangfolge.

Während des Piloten wurde der Umfang auf Wunsch des Benutzers begrenzt:
**Nach der laufenden Auswertung von `mc_101` wird zunächst ein Zwischenbericht
erstellt.** Die vier anderen Netze werden dabei nicht als getestete Modelle
ausgegeben. Auch fehlende Referenzläufe oder ein technisches Zeitlimit müssen
im Zwischenbericht sichtbar bleiben. Der untenstehende Fünf-Modell-Aufruf
beschreibt das ursprünglich geplante vollständige Pilotprotokoll.

Für einen späteren Hauptvergleich ist das Testset **61–80** vorgesehen.
Alle fünf Modelle bleiben dabei unverändert und werden vollständig berichtet.
Die Entscheidung für dieses Testset wird vor Betrachtung der Pilot-Ergebnisse
festgehalten. Der Pilot startet diesen größeren Vergleich nicht automatisch.

Ursprünglicher Pilotaufruf im Projektstamm (bereits ausgeführt, nicht vollständig
abgeschlossen). Ein erneuter Aufruf benötigt einen anderen neuen oder leeren
Ausgabeordner; vorhandene Ergebnisse werden nicht überschrieben:

```powershell
.\.venv-reinforce\Scripts\python.exe sources/tools/compare_rl_policies.py --run-dirs trained_models/monte-carlo/mc_101 trained_models/monte-carlo/mc_102 trained_models/monte-carlo/mc_103 trained_models/monte-carlo/mc_104 trained_models/monte-carlo/mc_105 --model sources/examples/normal/example-5.py --seeds 61 62 --phase pilot --output-dir rl_runs/final_comparison_20261219/pilot_v2 --wall-timeout-seconds 1800
```

## Auswertung und Grenzen

Berichtet werden pro Steuerung und Seed der Abschlussstatus, globale Kosten,
Produktionskennzahlen und reale Laufzeit. Dazu kommen Mittelwert und
Streuung über die Test-Seeds, soweit alle angeforderten Läufe abgeschlossen
sind. Die fünf Trainingsläufe werden einzeln dargestellt; es wird nicht nur
das günstigste Netz ausgewählt.

Bei mindestens einem Simulationszeitlimit, Fehler oder fehlenden Ergebnis
wird kein scheinbar günstiger Kostenmittelwert aus den übrigen Läufen gebildet.
Abschlussquote, einzelne vorhandene Kennzahlen und Fehlerdiagnosen bleiben
sichtbar. Ein Überwachungsabbruch nach 1.800 realen Sekunden ist ein technischer
Auswertungsabbruch und kein reguläres Simulationszeitlimit.
Das Prozesslimit gilt für einen vollständigen Evaluatoraufruf: beide RL-Seeds
und beim ersten Netz zusätzlich alle Referenzläufe zusammen, nicht je Einzellauf.
Für künftige längere Auswertungen muss dieses Budget vorab passend festgelegt werden.

Bei einem realen Timeout beendet der aktuelle Vergleichsaufruf zunächst den
eigenen Evaluator-Prozessbaum. Unter Windows ist dies eine bestmögliche
Bereinigung über dessen konkrete Prozess-ID, keine garantierte Isolation.
Ist die Bereinigung nicht bestätigt, wird kein weiterer Evaluator gestartet.

Die gemessene reale Laufzeit umfasst den jeweiligen Steuerungsweg einschließlich
Beobachtungskodierung und CPU/GPU-Transfers. Sie misst nicht allein die
Geschwindigkeit des neuronalen Netzes. Gleiche Simulations-Seeds bedeuten
gemeinsame Zufallsstartwerte, nicht identische Abläufe bei verschiedenen Aktionen.

Der Ausgabeordner enthält Einzelberichte, Protokolle und eine gemeinsame
Zusammenfassung. Ursprüngliche Gewichte und Trainingsberichte werden nicht
überschrieben. Die Dateien unter `rl_runs` sind lokale Auswertungsergebnisse.

## Technischer Neustart des Piloten

Der erste Anlauf unter `pilot` wurde am 19. Dezember 2026 vor dem ersten
abgeschlossenen Seed technisch gestoppt. Er ist kein abgeschlossenes
Vergleichsergebnis. Die Auswertung kopierte unnötig rohe Debug-Snapshots;
diese zusätzlichen Kopien sind im Neustart `pilot_v2` deaktiviert, wie auch
im Training. Ein Regressionstest vergleicht die tatsächlichen Beobachtungen,
Belohnungen und Endflags mit und ohne diese Debugkopien.
Fortschrittsmeldungen zeigen nun alle 250 Entscheidungen die Simulationszeit.
Netzgewichte, Test-Seeds, Aktionsauswahl, Bewertung und Simulationslimit
bleiben unverändert. Ergebnisse des ersten Anlaufs werden nicht ausgewählt
oder mit den Laufzeitmessungen des Neustarts vermischt.
