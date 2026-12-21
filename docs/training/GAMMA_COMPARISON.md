# Gamma kontrolliert vergleichen

Dieser Vorversuch untersucht `gamma=1.0` gegen `gamma=0.999`. Er verändert
weder die Belohnungsformel noch die Kandidaten, Architektur oder
Simulationszeitgrenze. Das vorhandene Modell `mc_201` bleibt unverändert.

## Was wird gestartet?

```powershell
.\.venv-reinforce\Scripts\python.exe -u sources/tools/run_gamma_experiment.py `
  --output rl_runs/experiments/gamma_ab_NEUER_NAME `
  --episodes 4 --development-seeds 41 42 --trace-decisions 200
```

Der Ausgabeordner muss neu sein. Die zwei Varianten laufen nacheinander in
getrennten Prozessen, jeweils mit zwei parallelen Simulationsworkern.
Beide Netze werden frisch mit Netz-Seed 201 initialisiert, nicht aus den
fertigen MC201-Gewichten weitertrainiert. Sie verwenden dieselbe Lernrate,
Batchgröße, Seedliste und gespeicherte Fabrik-/Bewertungskonfiguration.
Die Baseline wird nicht erneut berechnet.

Vier Episoden je Variante bedeuten zwei Sammlungen mit je zwei vollständigen
Episoden und anschließendem Lernen. Die zyklische Seedliste beginnt bei
Worker 0 mit 1, 2 und bei Worker 1 mit 2, 3. Der kleine Vorversuch deckt
deshalb noch nicht alle 30 konfigurierten Trainings-Seeds ab.

Die integrierte Prozessüberwachung erlaubt standardmäßig höchstens 900
Sekunden je Variante einschließlich ihrer Diagnosen. Ein solcher betrieblicher
Abbruch ist kein reguläres Episodenende und kein gemessener Modell-Zeitlimitfall.
Er ist insbesondere kein zusätzliches Entscheidungslimit für die Simulation.

## Was wird protokolliert?

- `experiment.json`: vorher festgelegte Einstellungen und Laufstatus.
- Je Variante `initial_state.json`: Fingerabdrücke der Anfangsgewichte und
  Zufallszustände, Wahrscheinlichkeiten der ersten Entscheidung.
- `episodes.jsonl`: tatsächliche Trainings-Seeds, Aktionsfolgen-Fingerabdruck,
  Abschluss, Kosten und Endbelohnung jeder erfassten Trainingsepisode.
- `collection_history.jsonl`: nach jeder Lernrunde Kosten/Abschlüsse,
  Adam-Schritte, Loss sowie Freigabe-/Wartewahrscheinlichkeiten auf denselben
  vorab erfassten Startbeobachtungen der Entwicklungs-Seeds 41 und 42.
- `development_sampling.json`: vollständige stochastische Entwicklungsläufe
  nach dem Lernen mit festem, unabhängigem Policy-Seed 501.
- `prefix_argmax_seed*.jsonl` und `prefix_sampling_seed*.jsonl`: die ersten
  höchstens 200 Entscheidungen nach dem Lernen, jeweils mit Wahrscheinlichkeiten.
- `comparison.json`: Gegenüberstellung nach erfolgreichem Abschluss beider
  Varianten und bestandener Vergleichbarkeitsprüfung.

Außerdem bleiben Anfangsnetz, fertiges Netz und vollständiger Trainingscheckpoint
je Variante im eigenen Versuchsordner erhalten. Die zusätzlichen Proben starten
keine Trainingsworker-Episoden und verändern nicht deren Seedfolge. Zufallszustände
und Trainingsmodus werden um die Diagnosen gesichert und wiederhergestellt.

Vor einer Ergebnisinterpretation prüft das Werkzeug identische Anfangsgewichte,
identische anfängliche Zufallszustände und identische erste Trainingsepisoden
einschließlich der gewählten Indizes. Diese ersten Episoden liegen vor dem
ersten Gewichtsupdate; spätere Verläufe dürfen sich durch das Lernen unterscheiden.

## Wie werden die Ergebnisse gelesen?

Deterministische und stochastische Auswahl sind verschiedene Steuerungsregeln.
Argmax nimmt immer den höchsten Netzscore; stochastische Auswahl zieht nach den
berechneten Wahrscheinlichkeiten. Eine kleine Wartepräferenz kann bei Argmax
einen Stillstand erzeugen, obwohl stochastische Auswahl andere Aktionen zulässt.
Deshalb sind beide Startdiagnosen wichtig. Deterministischer Stillstand allein
beweist aber nicht, dass Gamma seine Ursache ist.

Ein nicht bis zum Episodenende gelaufenes Diagnosepräfix liefert keine vollständigen
Kosten und keine Erfolgsquote. Vollständige Kosten stehen separat bei den
Entwicklungsläufen. Unvollständige Läufe werden nicht mit günstig erscheinenden
Teilkosten in einen fairen Kostenmittelwert aufgenommen.

`gamma=0.999` diskontiert pro externer Entscheidung, nicht pro Simulationsstunde.
Es schwächt für frühe Entscheidungen sowohl die spätere positive Endbelohnung
als auch eine spätere Zeitlimitstrafe ab. Eine Verbesserung ist nicht garantiert.

Vier Trainingsepisoden und ein einziger Netz-Seed sind ein technischer Vorversuch,
kein belastbarer Vergleich nach langem Training. Die Entwicklungs-Seeds dürfen
zum Untersuchen von Änderungen verwendet werden; sie sind danach kein
unangetasteter Abschlusstest mehr. Die früheren MC201-Test-Seeds 91–100 werden
in diesem Versuch nicht verwendet.

## Normaler Trainingsaufruf

`train_rl_policy.py` akzeptiert für Monte Carlo nun zusätzlich `--gamma` mit
`0 < gamma <= 1`; ohne Angabe bleibt der bisherige Wert `1.0`. Gamma wird in
Manifest, Export und vollständigem Trainingscheckpoint gespeichert. Alte
Schema-6-Modelle ohne Gamma-Angabe laden weiterhin mit `1.0`. Beim Fortsetzen
eines Laufs darf Gamma nicht nachträglich geändert werden.

## Ergebnis des ersten Vorversuchs vom 21.12.2026

Je vier Trainingsepisoden mit zwei Workern und 48 Adam-Schritten; identische
Anfangsgewichte, Zufallszustände und erste Trainingsepisoden wurden geprüft.
Beide Varianten beendeten alle Trainings- und stochastischen Entwicklungsläufe
regulär. Entwicklungs-Seeds: 41/42, Policy-Seed: 501.

| Gamma | Globale Kosten Seed 41 | Seed 42 | Mittelwert |
| --- | ---: | ---: | ---: |
| 1.0 | 18.7314 | 15.5744 | 17.1529 |
| 0.999 | 16.5231 | 16.4188 | 16.4710 |

**Die deterministische Warteschleife blieb bei beiden Varianten bestehen:**
In jedem 200er-Präfix wurden zunächst 24 Jobs freigegeben, anschließend wurde
176-mal `wait_main_robot` gewählt. Ein kleinerer Kostenmittelwert bei nur zwei
Entwicklungsfällen beweist keine bessere Endqualität; B war auf einem Seed
günstiger und auf dem anderen ungünstiger. Der Versuch belegt insbesondere
keine alleinige Gamma-Ursache für das frühere Verhalten von MC201 nach 1000
Trainingsepisoden. Der Standardwert bleibt deshalb unverändert bei 1.0.

Nach einer Nutzerunterbrechung wurde für B nur die fehlende Auswertung
fortgesetzt, nicht weitertrainiert. MC201 blieb unverändert. Vollständige lokale
Protokolle liegen in `rl_runs/experiments/gamma_ab_20261221_0912/`; diese
ignorierten Laufdateien werden nicht automatisch durch Git veröffentlicht.
