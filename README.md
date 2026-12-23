# SpineML

SpineML modelliert und simuliert Fabriken mit einem zentralen Transportkorridor
und Seitenkorridoren. Roboter transportieren Jobs zwischen Lagern, Puffern und
Maschinen. Diese README beschreibt den Zweig `Foroogh`.

Die Architektur-, Ablauf- und Messdiagramme sowie die ausführlichen Erklärungen
bleiben Teil der Dokumentation. Startbefehle und Dateiverweise sind an die
aufgeräumte Projektstruktur angepasst; historische Versuche sind als solche gekennzeichnet.

Ziel dieses Projekts ist eine **austauschbare Steuerung für SpineML-Fabriken**:
Die Salabim-Simulation führt die Fertigung aus, eine getrennte Policy trifft
die Entscheidungen. Über dieselbe Schnittstelle lassen sich Zufallssteuerung,
Heuristik und ein trainiertes neuronales Netz einsetzen und vergleichen.
Die Heuristikoptimierung verbessert deren Entscheidungsgewichte, nicht die
Geometrie oder Ausstattung der Fabrik. Die Oberfläche bietet drei eigenständige
Beispiele: `example_1.py`, `example_2.py` und `example_5.py`. Sie verwenden
denselben wiederverwendbaren Steuerungs- und Simulationsaufbau.

Der RL-Trainingspfad verwendet **Monte Carlo mit Tianshou REINFORCE**.

Die [Trainingsanleitung](#installation-und-start) beschreibt den Start mit neuen Gewichten.

Das aktuelle [Monte-Carlo-Modell mit 1.000 Episoden](trained_models/monte-carlo/mc_masked_baseline_1000)
ist bereits für `example_5.py` trainiert und wird dort wiederverwendet.
Für eine ausgewählte Fabrik ohne passendes fertiges Netz kann der Nutzer in
derselben Oberfläche ausdrücklich ein neues 1.000-Episoden-Training starten.
Ein Fabrikwechsel allein startet kein Training. Die frühere
[Übergabe für den 1.000er-Lauf](#historischer-1000er-plan) dokumentiert
den damaligen Plan und Pilotstand, nicht den aktuellen Webablauf.

- **Steuerung austauschen:** Die `SimulationBridge` verbindet den
  Salabim-Simulationskern mit einer Policy. Die Policy erhält Zustandsdaten und
  wählt Aktionen; die Simulation führt diese aus.
- **Steuerungen vergleichen:** Die heuristische Policy und die Zufallspolicy
  werden anhand derselben Produktionskennzahlen verglichen. Optional lässt
  sich eine neuronale Kandidatenauswahl mit Monte Carlo trainieren und auf
  getrennten Test-Seeds mit diesen Steuerungen vergleichen.
- **Heuristik verbessern:** Die Gewichtssuche prüft verschiedene lokale
  Gewichtssätze in vollständigen Simulationsläufen. Unabhängige Läufe können
  in einem CPU-Prozesspool parallel ausgeführt werden.

## Inhalt

- [Projektstruktur und Zuständigkeiten](#projektstruktur-und-zuständigkeiten)
- [Installation und Start](#installation-und-start)
- [Fabrikkonfiguration](#fabrikkonfiguration)
- [Diskrete Simulation](#diskrete-simulation)
- [SimulationBridge](#simulationbridge)
- [ActionGenerator](#actiongenerator)
- [RandomPolicy: zufällige Vergleichssteuerung](#randompolicy-zufällige-vergleichssteuerung)
- [HeuristicPolicy](#heuristicpolicy)

  - [Aktionsauswahl](#ablauf-der-heuristischen-policy)
  - [Lokale Aktionsbewertung](#lokale-aktionsbewertung)
  - [Optimierungsvorgang](#optimierungsvorgang)

- [SimulationExecution: Simulationsläufe ausführen](#simulationexecution-simulationsläufe-ausführen)

  - [Parallele Ausführung und Rechenzeit](#parallele-optimierung-mit-mehreren-cpu-prozessen)

- [RLPolicy: neuronale Kandidatenauswahl und Training](#rlpolicy-neuronale-kandidatenauswahl-und-training)

  - [Wie die Daten für Monte Carlo kodiert werden](#vom-decisionrequest-zur-numerischen-netzeingabe)

- [Monte Carlo: Fehlerbehebungen und aktueller Prüfstand](#monte-carlo-fehlerbehebungen)
- [Zusammenspiel von Trainer, Netz und RL-Umgebung](#zusammenspiel-von-trainer-netz-und-rl-umgebung)
- [Trainierte Monte-Carlo-Netze](#netz-und-gespeicherte-modelle)
- [Mitgelieferte Modelle und Entwicklungsstände](#mitgelieferte-modelle)
- [Frühere Trainingsversuche](#historische-trainingsversuche)
- [Pufferabsicherung und Pilot](#pufferabsicherung-und-pilot)
- [Historischer Lauf 201](#run-201-historischer-abschluss)
- [Frühere Vergleichspläne](#historische-vergleichsplaene)

<a id="ausführung-bewertung-und-gewichtssuche"></a>

## Projektstruktur und Zuständigkeiten

Die Simulation führt Aktionen aus, die Policy wählt sie aus. Ausführung,
Bewertung und Gewichtssuche liegen in getrennten Ordnern:

```text
sources/
├── tools/
│   ├── start_web.py
│   └── start_simulation.py
├── apps/
│   ├── web_app.py
│   └── _internal/
│       ├── factory_catalog.py
│       ├── web/
│       ├── optimization/
│       ├── training/
│       └── comparison/
├── simulationexamples/
│   ├── example_1.py
│   ├── example_2.py
│   └── example_5.py
└── SpineML/
    ├── Configuration/
    ├── Simulation/
    ├── SimulationExecution/
    │   ├── FactoryLoader.py
    │   ├── SimulationRunner.py
    │   └── ParallelSimulationRunner.py
    ├── SimulationInterface/
    │   ├── PolicyInterface.py
    │   └── SimulationBridge.py
    ├── GlobalEvaluation/
    └── Control/
        ├── ActionGeneration/
        │   ├── SpineActionGenerator.py
        │   └── StoreCapacityReservations.py
        ├── RandomPolicy/
        ├── HeuristicPolicy/
        │   └── WeightOptimization/
        └── RLPolicy/
            ├── MonteCarlo/
            │   ├── GrowingEpisodeBuffer.py
            │   ├── MonteCarloModel.py
            │   ├── ReinforceTrainingComponents.py
            │   └── MonteCarloPolicy.py
            └── Shared/
                ├── RLSimulationPolicy.py
                ├── ObservationSchema.py
                ├── FieldEncoder.py
                ├── RLObservationEncoder.py
                ├── RLReward.py
                ├── SpineRLEnv.py
                ├── TrainingSetup.py
                └── TrainedPolicy.py
```

| Bereich | Verantwortung |
| --- | --- |
| [apps/web_app.py](sources/apps/web_app.py) | Gemeinsame Weboberfläche für Fabrikauswahl, Heuristikoptimierung, Netztraining und Steuerungsvergleich. |
| [tools](sources/tools) | Die beiden normalen Startprogramme: Weboberfläche und Simulation mit Visualisierung. |
| [apps/_internal](sources/apps/_internal) | Interne Helfer für Websitzung, Optimierung, Netztraining und Vergleich. |
| [Configuration](sources/SpineML/Configuration) | Fabrik, Produkte, Operationen, Werkzeuge und Aufträge beschreiben. |
| [Simulation](sources/SpineML/Simulation) | Jobs, Roboter und Maschinen als Salabim-Prozesse ausführen und Laufzeitdaten ändern. |
| [SimulationInterface](sources/SpineML/SimulationInterface) | Zustandsdaten und Entscheidungen zwischen Simulation und Policy austauschen. |
| [GlobalEvaluation](sources/SpineML/GlobalEvaluation) | Produktionskennzahlen zu einer globalen Bewertungszahl zusammenfassen. |
| [Control/ActionGeneration](sources/SpineML/Control/ActionGeneration) | Technisch mögliche Aktionen einschließlich Pick-Priorität erzeugen. |
| [Control/RandomPolicy](sources/SpineML/Control/RandomPolicy) | Ohne Aktionsscores zufällig unter den angebotenen Nicht-Warteaktionen wählen. |
| [Control/HeuristicPolicy](sources/SpineML/Control/HeuristicPolicy) | Einzelne Kandidaten mit lokalen Gewichten bewerten und daraus heuristisch auswählen. |
| [Control/HeuristicPolicy/WeightOptimization](sources/SpineML/Control/HeuristicPolicy/WeightOptimization) | Lokale Gewichtssätze durch Simulationsläufe vergleichen und verbessern. |
| [SimulationExecution](sources/SpineML/SimulationExecution) | Modelle laden und Simulationen einzeln oder parallel ausführen. |
| [Control/RLPolicy](sources/SpineML/Control/RLPolicy) | Neuronale Aktionsauswahl, RL-Umgebung und gespeicherte Modelle bereitstellen. |

- **Ein Lauf:** `SimulationRunner.run_policy(policy, seed)` startet eine
  Simulation mit einer fertigen Policy.
- **Mehrere Läufe:** `ParallelSimulationRunner.run_many(...)` erhält Aufträge
  mit einer Policy-Factory und einem Seed. Die Factory erstellt pro Lauf eine
  neue Policy; für die Heuristik ist das `HeuristicPolicyFactory(weights)`.
- **Zwei Arten von Gewichten:** `HeuristicWeights` bestimmen lokale
  Aktionsscores. `GlobalSimulationWeights` bestimmen die Bewertung eines
  ganzen Produktionslaufs. Diese globale Bewertung wird auch für RL verwendet.

Policy-Klassen werden aus ihrem jeweiligen Unterpaket importiert.

## Installation und Start

### Installation

Der aktuelle Projektstand verwendet **Python 3.12 (64 Bit)**.
Die folgenden Befehle gelten für Windows und PowerShell.
Für Netztraining und Netzauswertung werden eine unterstützte NVIDIA-GPU
und ein passender Treiber benötigt; die Fabriksimulationen laufen auf der CPU.

```powershell
git clone --branch Foroogh --single-branch https://github.com/ghackenberg/SpineML.git
cd SpineML
py -3.12 -m venv .venv-reinforce
.\.venv-reinforce\Scripts\python.exe -m pip install --upgrade pip
.\.venv-reinforce\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
.\.venv-reinforce\Scripts\python.exe -m pip install -e .
```

Eine schon eingerichtete `.venv-reinforce` kann weiterverwendet werden.
Die Abhängigkeiten stehen in [pyproject.toml](pyproject.toml).
Alle zwölf direkt benötigten Projektbibliotheken sind dort gemeinsam aufgeführt;
`pip` installiert ihre nötigen Unterabhängigkeiten automatisch mit.
Die früheren Extras `rl` und `rl-training` bleiben nur für alte Installationsbefehle gültig.
In VS Code denselben Python-Interpreter auswählen.
Alle folgenden Befehle im Projektordner ausführen.

Installation und eine kleine GPU-Berechnung prüfen:

```powershell
.\.venv-reinforce\Scripts\python.exe -m pip check
.\.venv-reinforce\Scripts\python.exe -c "import torch; assert torch.cuda.is_available(), 'CUDA nicht verfügbar'; x=torch.ones(1, device='cuda'); torch.cuda.synchronize(); print(torch.cuda.get_device_name())"
```

### Normale Simulation

```powershell
.\.venv-reinforce\Scripts\python.exe sources/tools/start_simulation.py example_5.py
```

Die Fabrikdatei definiert `layout` und `scenario`; der Starter lädt sie
und führt die Simulation mit Visualisierung und Standardheuristik aus.
Alternativ `example_1.py`, `example_2.py` oder den Pfad
einer eigenen Fabrikdatei angeben. Hier wird kein Netz trainiert.

### Optimierung mit Webinterface

```powershell
.\.venv-reinforce\Scripts\python.exe sources/tools/start_web.py
```

Der Starter öffnet die gemeinsame Oberfläche unter `http://127.0.0.1:8501`.
Im Browser zuerst die Fabrik auswählen. Danach können Heuristikoptimierung
und Netztraining in beliebiger Reihenfolge, aber nicht gleichzeitig gestartet werden.
Ein passendes fertiges Netz oder passende gespeicherte Heuristikgewichte
werden wiederverwendet. Der Steuerungsvergleich benötigt beides.

Das Terminal und für lange Läufe den Web-Tab offen lassen.
Das Schließen des letzten verbundenen SpineML-Tabs beendet nach etwa acht Sekunden
auch die eigenen Hintergrundprozesse. Details stehen unter
[Starten und sicher beenden](#starten-und-sicher-beenden).
Für den normalen Betrieb werden nur diese beiden Startprogramme benötigt.

### Rechenzeit und Parallelisierung vergleichen

Messbefehle und Ergebnisse stehen unter
[Parallele Optimierung mit mehreren CPU-Prozessen](#parallele-optimierung-mit-mehreren-cpu-prozessen).

## Fabrikkonfiguration

Dieser Abschnitt beschreibt die eigenen Erweiterungen gegenüber dem
Professorenstand `origin/main`. Die Konfigurationsklassen liegen unter
[sources/SpineML/Configuration](sources/SpineML/Configuration).

### `Layout.py`

**Aufgabe:** Start- und Endlager des Layouts begrenzen.

- **Lagerkapazität ergänzen:** Das neue `storage_capacity` bestimmt, wie
  viele Jobs Start- und Endlager jeweils aufnehmen können.
- **Beispiel:** Bei `storage_capacity=10` haben beide Lager jeweils zehn
  Plätze, nicht zehn gemeinsam.

### `Machine.py`

**Aufgabe:** Puffer, Werkzeuge, Geschwindigkeit und Qualitätsrisiko einer
Maschine konfigurieren. Name, `MachineType`, Korridor und Korridorseite
waren bereits vorhanden.

#### Defektwahrscheinlichkeit

Die Defektwahrscheinlichkeit gehört jetzt zur konkreten Maschine.
In `origin/main` wurde sie nur an `OperationType` gespeichert; der
Simulationskern führte damit noch keine Qualitätsprüfung aus.

- **Direkt angeben:** `defect_probability=0.05` bedeutet: Nach jeder
  Bearbeitung wird mit fünf Prozent Wahrscheinlichkeit ein Schweregrad
  gezogen. Der vorgegebene Wert liegt zwischen `0` und `1` und ist unabhängig
  vom Seed. Welche Defekte gespeichert werden, erklärt die
  [Defektprüfung](#defektprüfung-und-recovery).
- **Automatisch erzeugen:** Ohne Angabe oder bei `None` erzeugt
  `Machine.resolve_defect_probability(seed)` einen Zufallswert in `[0, 1)`.
  Derselbe Seed liefert für dieselbe Maschine denselben Wert.

Ohne direkte Angabe genügt beispielsweise:

```python
Machine("CNC automatisch", cnc_type, corridor, True, 10, 10)
```

`SimMachine` verwendet diesen Wert für alle Bearbeitungen des Laufs. Auch
Maschinen desselben Typs können unterschiedliche Werte haben. Die Policy
sieht im Lauf den verwendeten Zahlenwert, nicht die Vorgabe `None`.

Bei `OperationType` entfällt das frühere Argument `defect_probability`:

```python
OperationType("Fräsen", 4, 3, cnc_type, milling_tool, blank, finished)
```

#### Getrennte Maschinenpuffer

- `input_storage_capacity`: maximale Jobzahl im Eingangspuffer.
- `output_storage_capacity`: maximale Jobzahl im Ausgangspuffer.

Beide Kapazitäten werden unabhängig voneinander angegeben.

#### Erlaubte Werkzeugtypen

- **Individuelle Ausstattung festlegen:** `tool_types` erlaubt eine eigene
  Werkzeugliste für jede konkrete Maschine.
- **Beispiel:** CNC A unterstützt nur ein Schruppwerkzeug, CNC B zusätzlich
  ein Fräswerkzeug. Beide können schruppen. CNC B kann zusätzlich fräsen,
  sofern die Fräsoperation ihrem Maschinentyp zugeordnet ist.
- **Bisherige Ableitung beibehalten:** Ohne explizite Liste bestimmt
  `MachineType.computeToolTypes()` die Werkzeuge weiterhin aus den
  Operationen des Maschinentyps.
- **Kompatibilität prüfen:** Für jede konkrete Operation müssen weiterhin
  der Maschinentyp und der benötigte Werkzeugtyp passen.

#### Verarbeitungsgeschwindigkeit

- **Geschwindigkeitsfaktor ergänzen:** `processing_speed_factor` beschreibt
  die relative Bearbeitungsgeschwindigkeit der Maschine. Der Anfangswert in
  `Machine` ist `1.0`.
- **Bearbeitungsdauer beeinflussen:** `SimMachine` verwendet den Faktor bei
  der [Berechnung der Bearbeitungsdauer](#verarbeitungsdauer).

#### Schutzwerkzeugzeiten

- **Anfangszustand abbilden:** Das Schutzwerkzeug (`dummy_tool`) ist zu
  Beginn montiert; ein Produktionswerkzeug ist noch nicht eingesetzt.
- **Erste Bearbeitung vorbereiten:** Das Schutzwerkzeug wird entfernt und
  das benötigte Produktionswerkzeug montiert.
- **Zeiten konfigurieren:** `dummy_tool_mount_time=1.0` und
  `dummy_tool_unmount_time=1.0` sind Attribute jeder `Machine`, keine
  Konstruktorargumente. Sie bestimmen Montage- und Demontagezeit.
- **Werkzeugabschluss getrennt ausführen:** `SimMachineShutdown` kann das
  Schutzwerkzeug wieder montieren. Die tatsächlichen Aufrufbedingungen
  stehen [bei dieser Komponente](#simmachineshutdown-in-simmachinepy).

## Diskrete Simulation

**Aufgabe:** Gewählte Aktionen ausführen und ihre Folgen an Jobs, Maschinen
und Robotern abbilden. Der Kern liegt unter
[sources/SpineML/Simulation](sources/SpineML/Simulation).

- **Grundlage:** Jobs, Maschinen und Roboter haben eigene Salabim-Prozesse.
- **Erweiterung gegenüber `origin/main`:** Sie melden Zustände an die
  [SimulationBridge](#simulationbridge), empfangen die gewählten Aktionen
  und führen sie aus.

### `SimLayout.py`

**Aufgabe:** Startlager, Endlager, Korridore und Main-Roboter aufbauen.
Ein Store ist ein Salabim-Puffer für Jobs.

**Erweiterungen:**

- **Lager begrenzen:** Start- und Endlager verwenden jeweils
  `layout.storage_capacity`.
- **Produktgrößen ermitteln:** Für die Auftragsziele und alle vorgeschalteten
  Roh- und Zwischenprodukte werden das größte Gewicht (`max_product_weight`)
  und Volumen (`max_product_volume`) bestimmt. Die Maschinen erhalten diese
  Werte für die
  [Berechnung der größenabhängigen Bearbeitungsdauer](#verarbeitungsdauer).
- **Doppelte Produkttypen überspringen:** Das verhindert Endlosschleifen
  bei zyklischen Herstellungswegen. Nicht verbundene Produkttypen zählen nicht.
- **Bridge weitergeben:** Korridore und Main-Roboter erhalten dieselbe Bridge.

### `SimCorridor.py`

**Aufgabe:** Drei Korridor-Stores und beide Korridorarme erzeugen.

**Erweiterungen:**

- **Kapazitäten setzen:** Jeder der drei Stores verwendet
  `corridor.storage_capacity`.
- **Registrieren:** `bridge.register_corridor()` meldet Korridor und Stores an.
- **Daten weitergeben:** Beide Arme erhalten Bridge, `max_product_weight`
  und `max_product_volume`. Der Korridor berechnet diese Größen nicht selbst.

### `SimCorridorArm.py`

**Aufgabe:** Maschinen und Roboter einer Korridorseite erzeugen.
Ohne Maschine wird auf dieser Seite kein Roboter erzeugt.

**Erweiterungen:**

- **Bridge weitergeben:** Maschinen und Roboter erhalten dieselbe Bridge.
- **Produktgrößen weitergeben:** Jede Maschine erhält `max_product_weight`
  und `max_product_volume` für die
  [Berechnung ihrer Bearbeitungsdauer](#verarbeitungsdauer).

### `SimOrder.py`

**Aufgabe:** `order.quantity` einzelne `SimOrderJob`-Komponenten erzeugen.

**Erweiterung:**

- **Bridge weitergeben:** Jeder Job erhält die Verbindung zur Steuerung.

### `SimOrderJob.py`

**Aufgabe:** Die Daten eines Werkstücks speichern und seine Aktionen ausführen.
In `origin/main` wurden Route und Operationen bei der Erzeugung zufällig
festgelegt und der Job direkt ins Startlager gelegt. Jetzt entscheidet die Policy.

**Erweiterungen:**

- **Registrieren:** Die ID besteht aus Auftragsname und Jobnummer.
- **Aktionen empfangen:** `bridge.request_action(self)` fordert eine Aktion
  an; `bridge.action(self)` empfängt sie.
- **Freigeben:** `release_job` liefert Startprodukttyp, Startlager und
  Freigabezeit. Der Job wartet bis zu dieser Zeit und legt sich dort ab.
- **Auswahl speichern:** `selected_operation` und `selected_machine`
  enthalten die nächste von der Steuerung gewählte Bearbeitung.
- **Zustände speichern:** Produktzustand, Qualität, Terminstatus, Freigabe,
  Standort, Priorität und Abschlusszeit werden getrennt verwaltet.
- **Defektstrategie ausführen:** Nacharbeit, Herabstufung oder Ausschuss
  übernehmen und Defektdaten sowie Zähler speichern.
- **Warten oder abschließen:** `wait_job` wartet eine Simulationszeiteinheit;
  `finish_process=True` beendet den Jobprozess.

<a id="herkunft-und-aktualisierung-der-jobattribute"></a>

#### Wie Steuerung und Simulation die Jobdaten ändern

- **Steuerung:** Wählt Operation, Maschine und Defektstrategie.
- **Simulation:** Führt Transport und Bearbeitung aus und aktualisiert Jobdaten.
- **Jobprozess:** Führt Freigabe, Warten, Defektstrategie und Abschluss aus.
  Er trifft keine eigenen Steuerungsentscheidungen.

**Beispiel aus `example_5.py`:** Die Steuerung wählt die Operation
`Rough blank A` (Schruppen) auf der Maschine `Near basic`. Aus dem Rohteil
`Blank A` wird bei erfolgreicher Bearbeitung ein `Base body` (Grundkörper).

```mermaid
---
config:
  flowchart:
    wrappingWidth: 360
    rankSpacing: 30
    nodeSpacing: 20
---
flowchart TD
    A["1. Steuerung wählt die nächste Verarbeitung<br/>Operation: Rough blank A (Schruppen)<br/>Maschine: Near basic"]
    B["2. Roboter speichert die empfangene Auswahl am Job<br/>selected_operation: Rough blank A<br/>selected_machine: Near basic"]
    C["3. Job ist auf Near basic geladen<br/>Steuerung wählt process_machine_job"]
    D["4. Maschine führt die Bearbeitung aus<br/>Near basic schruppt den Job"]
    E["5. Maschine schreibt das erfolgreiche Ergebnis in die Jobdaten<br/>processing_state: Base body (Grundkörper)<br/>general_state: intact<br/>selected_operation = None<br/>selected_machine = None"]

    A -->|"Auswahl über die Bridge an den Roboter"| B
    B -->|"Transport und Maschinen-Pick"| C
    C -->|"Bearbeitungsaktion über die Bridge"| D
    D --> E

    classDef steuerung fill:#e8f0fe,stroke:#3467c2,color:#111111
    classDef roboter fill:#e7f4e4,stroke:#4c8540,color:#111111
    classDef maschine fill:#fff1dc,stroke:#b77a26,color:#111111
    class A,C steuerung
    class B roboter
    class D,E maschine
```

- **Auswahl zurücksetzen:** Nach der Bearbeitung bedeuten die beiden
  `None`-Werte: Die nächste Operation und Maschine sind noch nicht gewählt.
- **Objekte speichern:** `selected_operation` und `selected_machine`
  enthalten Objekte. Das Diagramm zeigt deren Namen.

#### Laufzeitstatus eines `SimOrderJob`

Die Tabellen zeigen alle 29 eigenen Konstruktorattribute mit Startwerten
und Änderungen. Bei `processing_state`, `general_state` und `due_state`
ist der Inhalt des Salabim-`State`-Objekts angegeben; `.get()` liest ihn.

##### Beim Erzeugen des Jobs

`SimOrder` übergibt diese sechs Werte an den Konstruktor von `SimOrderJob`:

| Attribut | Was wird beim Erzeugen gespeichert? |
| --- | --- |
| `layout` | Das Layout, in dem der Job produziert wird. |
| `scenario` | Das Szenario mit den Produktionsaufträgen. |
| `order` | Der Auftrag dieses Jobs. |
| `number` | Der Jobindex innerhalb des Auftrags: `0` bis `quantity - 1`. |
| `store_start` | Der Startlager-Store. |
| `bridge` | Die Verbindung zur Steuerung. |

##### Freigabe, Standort und Abschluss

| Attribut | Startwert | Bedeutung | Wer ändert den Wert und wann? |
| --- | --- | --- | --- |
| `released` | `False` | Freigabeaktion übernommen. | `release_job` setzt `True`, bevor der Job bis zur Freigabezeit wartet und ins Startlager gelangt. |
| `queue_priority` | `0.0` | Pick-Teilwert und Sortierwert im Store. | Der [Generator](#berechnung-der-pick-priorität) berechnet den Wert für jeden Pick. Roboter oder Maschine speichern ihn bei der Ausführung. Die Zufallspolicy setzt ihn auf `0.0`. |
| `location` | `"start_storage"` | Zuletzt gespeicherte Ortskennung. | Job, Roboter und Maschine aktualisieren sie bei vorgesehenen Ablage- und Aufnahmeschritten; Einschränkungen siehe unten. |
| `completed_time` | `None` | Abschlusszeit für Terminbewertung und Makespan. | `SimRobotMain` ruft `mark_finished()` nach dem Absenken zum Endlager auf, noch vor der letzten Einlagerungszeit und `to_store()`. |
| `due_state` | `None` | Abschließender Terminstatus. | `complete_job` liefert `"late"` bei `completed_time > latest_end_time`, sonst `"on-time"`. Genau an der Deadline gilt der Job als pünktlich. |
| `process_finished` | `False` | Jobprozess beendet. | Eine Abschlussaktion mit `finish_process=True` setzt das Flag. Der `SimCompletionWatcher` prüft es. |

- **Pick-Auswahl:** Entnommen wird genau der von der Policy ausgewählte Job.
  Die Heuristik verwendet `queue_priority` als einen ihrer Teilwerte.
- **Store-Sortierung:** `to_store(..., priority=job.queue_priority)` ordnet
  kleinere Werte weiter vorn ein. Das bestimmt nicht die Reihenfolge der
  Ablageaktionen. Zwischen Picks wird der gespeicherte Wert nicht neu berechnet.
- **Grenze von `location`:** Der Anfangswert gilt schon vor der Freigabe.
  Beim Pick aus dem Maschinenausgang aktualisiert `SimRobotCorridorArm`
  ihn nicht; bis zur nächsten Ablage kann die vorige Store-Kennung stehen.

##### Produktzustand und nächste Verarbeitung

| Attribut | Startwert | Bedeutung | Wer ändert den Wert und wann? |
| --- | --- | --- | --- |
| `processing_state` | `"unconfigured"` | Aktueller Produkttyp, etwa `"Blank A"`. | `release_job` setzt den Startprodukttyp. Nach Erfolg setzt die Maschine den Ausgangsprodukttyp der Operation; bei Defekt bleibt der bisherige Typ erhalten. |
| `selected_operation` | `None` | Gewähltes `OperationType`-Objekt. | Job oder Roboter übernehmen die Auswahl aus der Aktion der Steuerung. |
| `selected_machine` | `None` | Gewähltes `Machine`-Objekt als Bearbeitungsziel. | Job oder Roboter übernehmen die Auswahl aus der Aktion der Steuerung. |

- **Auswahl zurücksetzen:** Nach jeder Bearbeitung setzt die Maschine beide
  Auswahlfelder auf `None`. Herabstufung, Ausschuss und der Transport zum
  Endlager löschen die Auswahl ebenfalls.
- **Produktzustand bei Defektaktionen:** Nacharbeit setzt
  `processing_state` auf `defect_product_state_before`. Herabstufung setzt
  ihn auf `defect_product_state_target`. Eine Ausschussaktion ändert den
  Produkttyp nicht.

##### Qualität und Herabstufung

| Attribut | Startwert | Bedeutung | Wer ändert den Wert und wann? |
| --- | --- | --- | --- |
| `general_state` | `"intact"` | Qualität: `"intact"`, `"defect"` oder `"scrap"`. | Erfolg oder Herabstufung setzen `"intact"`, `mark_defective()` setzt `"defect"`, Ausschuss setzt `"scrap"`. |
| `downgraded` | `False` | Herabgestuft statt normal weiterbearbeitet. | `downgrade_product` setzt `True`. Danach wird der Job zum Endlager transportiert. |
| `downgrade_product_type` | `None` | Übernommenes `ProductType`-Objekt, gegebenenfalls ein Zwischenprodukt. | Die Aktion liefert die Typ-ID des vorgesehenen Operationsergebnisses. Die Bridge löst sie auf; der Job speichert das Objekt. |

- **Nacharbeit ist noch kein intaktes Ergebnis:** Bei ihrer Auswahl bleibt
  `general_state="defect"`. Erst eine erfolgreiche Nachbearbeitung setzt
  den Wert auf `"intact"`.
- **Beispiel:** Nach einer misslungenen Polieroperation kann die Steuerung
  herabstufen. Dann speichert der Job den vorgesehenen Produkttyp „poliert“,
  `general_state="intact"` und `downgraded=True`. Das zusätzliche Flag
  kennzeichnet die geringere Qualität.

##### Defektdaten und Nacharbeit

- **Defekt erkennen:** Ab Schweregrad `0.001` speichert
  `job.mark_defective()` die von der Maschine übergebenen Defektdaten.
- **Reaktion auswählen:** Der [Generator](#actiongenerator) erzeugt die
  Kandidaten, die Policy wählt und der Job führt die gewählte Strategie aus.
- **Letzten Defekt behalten:** Neue Defekte überschreiben die sechs Angaben
  zu Zeitpunkt, Operation, Maschine, Produktzuständen und Schweregrad.
  Nacharbeit, Herabstufung und Ausschuss löschen sie nicht.

| Attribut | Startwert | Bedeutung | Wer ändert den Wert und wann? |
| --- | --- | --- | --- |
| `defect_detected_time` | `None` | Zeitpunkt des letzten Defekts. | `mark_defective()` speichert `env.now()`. |
| `defect_operation` | `None` | Fehlerhafte Operation als Objekt. | Die Maschine übergibt sie an `mark_defective()`. |
| `defect_machine` | `None` | Verursachende konfigurierte Maschine. | Die Maschine übergibt sie an `mark_defective()`. |
| `defect_product_state_before` | `None` | Eingangsprodukttyp der fehlerhaften Operation. | Die Maschine übergibt `operation.consumes_product_type.name`; Nacharbeit setzt diesen Produktzustand. |
| `defect_product_state_target` | `None` | Vorgesehener Ausgangsprodukttyp der Operation. | Die Maschine übergibt `operation.produces_product_type.name`; Herabstufung setzt diesen Produktzustand. |
| `defect_severity` | `None` | Schweregrad des letzten Defekts. | Die Maschine übergibt den gezogenen Wert ab `0.001`. |
| `defect_recovery_strategy` | `None` | Nacharbeit, Herabstufung oder Ausschuss. | Job oder Main-Roboter speichern die gewählte Strategie. Ein neuer Defekt löscht sie; eine erfolgreiche Bearbeitung löscht eine Nacharbeitsstrategie. |
| `recovery_in_progress` | `False` | Nacharbeit gewählt oder laufend. | Job oder Main-Roboter setzen `True`. Nach der Bearbeitung wird es wieder `False`, auch bei erneutem Defekt. |
| `defect_count` | `0` | Anzahl erkannter Defekte dieses Jobs. | Jeder Aufruf von `mark_defective()` erhöht den Wert um `1`. |
| `rework_count` | `0` | Anzahl gewählter, nicht zwingend erfolgreicher Nacharbeiten. | Der Job zählt jede Nacharbeitsaktion; der Main-Roboter zählt die Übernahme nur ohne bereits gespeicherte Nacharbeitsstrategie. |
| `scrap_count` | `0` | Anzahl empfangener Ausschussaktionen. | Jede Aktion `job_scrap` erhöht den Wert um `1`. |

`rework_count` gehört zum Schlüssel der Qualitätszufallszahlen. Eine weitere
Nacharbeit erhält dadurch einen anderen Schlüssel. `SimOrderJob.process()`
übernimmt die vorgesehenen Attributfelder aus dem Aktions-Payload.

#### UML-Zustandsdiagramm eines Jobs

- **Darstellung:** Das Diagramm zeigt den fachlichen Ablauf eines Werkstücks.
- **Abgrenzung zum Code:** `processing` und `completed` fassen mehrere
  Codefelder zusammen und sind keine zusätzlichen Werte von
  `processing_state`. Die Produktnamen hängen vom jeweiligen Modell ab.

```mermaid
stateDiagram-v2
    [*] --> unconfigured
    unconfigured --> raw_workpiece: release_job
    raw_workpiece --> processing: Verarbeitung startet
    processing --> next_product_state: Operation erfolgreich
    next_product_state --> processing: Weitere Operation
    processing --> defect: Defekt erkannt
    defect --> processing: Nacharbeit
    defect --> scrap: Ausschuss
    defect --> downgraded: Herabstufung
    next_product_state --> completed: Zielprodukt erreicht und Abschluss gemeldet
    downgraded --> completed: Zum Endlager und Abschluss melden
    scrap --> completed: Zum Endlager und Abschluss melden
    completed --> [*]
```

- **Herabstufung im Code:** Der Diagrammzustand `downgraded` entspricht der
  Markierung `downgraded=True` zusammen mit dem übernommenen Produktzustand.

### `SimRobot.py`

**Aufgabe:** Gemeinsame Bewegungen in X, Y und Z bereitstellen.

**Erweiterungen:**

- **Job aufnehmen:** `take_selected_job_from_store()` entnimmt genau den
  ausgewählten Job.
- **Geschwindigkeit variieren:** Jede Achsenbewegung zieht einen Faktor von
  `0.95` bis `1.05`: `Geschwindigkeit = Grundgeschwindigkeit × Faktor`.
- **Bewegungsdaten speichern:** `movement_speed_multiplier` enthält den
  Faktor, `movement_speed` die effektive Geschwindigkeit. Nach der Bewegung
  wird diese auf `0.0` gesetzt; die Grundgeschwindigkeit bleibt gleich.

### `SimRobotMain.py`

**Aufgabe:** Jobs zwischen Startlager, Korridoren und Endlager transportieren.

**Erweiterungen:**

- **Registrieren:** Roboter, Start- und Endlager bei der Bridge anmelden.
- **Aktionen ausführen:** `pick_main_robot`, `place_main_robot` und
  `wait_main_robot` mit Job, Ziel und Lagerzeiten aus dem Payload ausführen.
- **Beladung speichern:** `current_job` sowie die übergebene Priorität,
  nächste Operation und Maschine übernehmen.
- **Bewegen:** Grundgeschwindigkeit `2.0`; Schwankungen kommen aus `SimRobot`.
- **Abschluss melden:** Beim Endlagertransport `job.mark_finished()` nach
  dem Absenken, aber vor der letzten Einlagerungszeit und Ablage aufrufen.
- **Bridge benachrichtigen:** Nach der Ablage `notify_state_change()` aufrufen.

### `SimRobotCorridorArm.py`

**Aufgabe:** Jobs zwischen Korridor- und Maschinenpuffern transportieren.

**Erweiterungen:**

- **Registrieren:** Die ID enthält Korridorname und Korridorseite.
- **Aktionen ausführen:** `pick_corridor_arm_robot`,
  `place_corridor_arm_robot` und `wait_corridor_arm_robot` mit den
  übergebenen Jobs, Zielen und Lagerzeiten ausführen.
- **Beladung speichern:** `current_job` und die vorgegebenen Jobdaten übernehmen.
- **Bewegen:** Grundgeschwindigkeit `1.5`; Schwankungen kommen aus `SimRobot`.
- **Bridge benachrichtigen:** Nach der Ablage `notify_state_change()` aufrufen.

### `SimMachine.py`

**Aufgabe:** Eine konfigurierte Maschine mit Puffern, Werkzeugen und
Bearbeitungen simulieren. Zuvor war die Bearbeitungsdauer direkt
`operation.duration`; Puffer, Werkzeugwechsel und Lebensdauer waren vorhanden.

**Erweiterungen:**

- **Aktionen empfangen:** Die Steuerung wählt Job, Operation und Werkzeug.
  Die Maschine führt Pick, Verarbeitung oder Warten aus.
- **Ausstattung übernehmen:** Konfigurierte Pufferkapazitäten, erlaubte
  Werkzeuge und das anfangs montierte Schutzwerkzeug berücksichtigen.
- **Dauer berechnen:** Produktgröße, Geschwindigkeit und Dauervariation einbeziehen.
- **Qualität prüfen:** Defekte mit dem Maschinenrisiko erzeugen und am Job
  speichern. Die Steuerung wählt die Reaktion.

#### Aufbau und Laufzeitdaten

- **Konfiguration:** `self.machine` ist die konfigurierte Maschine;
  `self.tool_types` ist eine Kopie ihrer Werkzeugliste.
- **Puffer und Registrierung:** Die Maschine meldet ihre ID sowie
  `store_in` und `store_out` mit den konfigurierten Kapazitäten bei der Bridge an.
- **Produktgrößen:** Die von `SimLayout` bestimmten Maxima dienen der
  [Berechnung der Bearbeitungsdauer](#verarbeitungsdauer).
- **Werkzeuglebensdauer:** Pro Werkzeugtyp werden vier Werte verwaltet:
  - `remaining_life_units`: aktueller Restwert.
  - `remaining_life_units_t`: Simulationszeitpunkt dieses Restwerts.
  - `remaining_life_units_next`: erwarteter Restwert nach der Operation.
  - `remaining_life_units_next_t`: erwarteter Abschlusszeitpunkt der Operation.
- **Anfangszustand:** Schutzwerkzeug montiert (`dummy_tool_mounted=True`),
  kein Produktionswerkzeug (`tool_type=None`), kein Job (`current_job=None`).
- **Geschwindigkeit:** `machine.processing_speed_factor` wird einmal mit
  einem Zufallswert von `0.45` bis `2.0` multipliziert.
- **Dauervariation:** `processing_variation` wird einmal von `0.90` bis `1.10` gezogen.
- **Anlaufverzögerung:** `startup_delay` beträgt zufällig `0` bis `4`
  Zeiteinheiten und gilt nur vor der ersten Bearbeitung.

Die drei gezogenen Maschinenwerte bleiben während des Laufs gleich.

#### Prozess und Aktionen

Der Prozess läuft wiederholt ab:

1. Zustand setzen: `blocked` bei vollem Ausgangspuffer, sonst `waiting`.
2. Mit `bridge.request_action(self)` eine Aktion anfordern und empfangen.
3. `pick_machine_job`: Ausgewählten Job aufnehmen, `location` und
   `queue_priority` aktualisieren und in `current_job` speichern.
4. `process_machine_job`: Übergebene Operation mit dem übergebenen Werkzeug ausführen.
5. `wait_machine`: Eine Simulationszeiteinheit warten und erneut anfragen.

Ein fehlender ausgewählter Job wird nicht durch einen anderen ersetzt.

#### Werkzeugwechsel und Lebensdauer

`process_machine_job` übergibt folgende Daten:

- `operation` und `tool_type`: ausgewählte Operation und Werkzeugtyp.
- `total_life_units`: vollständige Lebensdauer des verwendeten Werkzeugs.
- `consumed_life_units`: Lebensdauer, die die aktuelle Operation verbraucht.
- `remaining_life_units_before_operation`: verbleibende Lebensdauer vor Beginn
  der Operation.
- `tool_setup_action`: Anweisung, ob das Werkzeug beibehalten, montiert,
  demontiert oder ersetzt wird.
- `target_store`: Ausgangspuffer, in den die Maschine den Job nach der
  Verarbeitung ablegt.

Je nach `tool_setup_action` führt die Maschine folgende Schritte aus:

- `keep_tool`: Das aktuelle Werkzeug bleibt montiert.
- `unmount_dummy_tool_and_mount_tool`: Das Schutzwerkzeug wird entfernt und
  das Produktionswerkzeug montiert.
- `unmount_and_mount_tool`: Das bisherige Produktionswerkzeug wird entfernt
  und das neue Werkzeug montiert.
- `replace_tool_same_type`: Das verbrauchte Werkzeug wird entfernt und durch
  ein Werkzeug desselben Typs ersetzt.

Reicht die Lebensdauer nicht, wird ein neues Werkzeug mit `total_life_units`
eingesetzt. Nach der Bearbeitung werden `consumed_life_units` abgezogen.
Währenddessen zeigt die Anzeige den Übergang zum erwarteten Restwert;
anschließend wird der tatsächliche Restwert gespeichert.

#### Verarbeitungsdauer

- **Werkstück:** Es zählt der Eingangsprodukttyp der Operation
  (`operation.consumes_product_type`), nicht das bestellte Endprodukt.
- **Bezugsgrößen:** `SimLayout` ermittelt Gewicht und Volumen aller
  Auftragsziele sowie ihrer Roh- und Zwischenprodukte. `max_product_weight`
  und `max_product_volume` sind die jeweiligen Maxima; sie können zu
  unterschiedlichen Produkten gehören.
- **Größenfaktor berechnen:**

```python
product = operation.consumes_product_type
volume = product.length * product.width * product.depth
weight_ratio = float(product.weight) / self.max_product_weight
volume_ratio = float(volume) / self.max_product_volume
size_factor = 1.0 + 0.5 * weight_ratio + 0.5 * volume_ratio
```

- **Größenfaktor:** Die Größenverhältnisse liegen bei positiven Produktgrößen
  zwischen `0` und `1`, der Faktor damit zwischen `1.0` und `2.0`.
- **Bearbeitungsdauer berechnen:**

```python
duration = operation.duration * size_factor / self.processing_speed_factor
duration *= self.processing_variation
```

Ein größerer `processing_speed_factor` verkürzt die Dauer.
`processing_variation` skaliert sie mit dem festen Variationswert der Maschine.

#### Defektprüfung und Recovery

- **Risiko:** `self.defect_probability` bleibt für alle Bearbeitungen des Laufs gleich.
- **Zeitpunkt:** Nach jeder Bearbeitung, auch Nacharbeit, wird
  `_sample_defect_severity(job, operation)` aufgerufen.
- **Zufallszahlen:** Seed, Szenario, Auftrag, Jobnummer, Operation und
  `rework_count` bilden einen Schlüssel. Dessen SHA-256-Fingerabdruck liefert
  den Startwert eines eigenen Zufallsgenerators.
- **Qualitätsergebnis:** Ist die erste Zufallszahl kleiner als das
  Maschinenrisiko, liefert eine zweite den Schweregrad:

```python
if quality_rng.random() < self.defect_probability:
    return quality_rng.random()
return None
```

- **Defekt ab `0.001`:** `job.mark_defective()` speichert die Defektdaten;
  der bisherige `processing_state` bleibt erhalten.
- **Kein relevanter Defekt:** Bei `None` oder Schweregrad unter `0.001`
  werden Ausgangsprodukttyp und `general_state="intact"` gesetzt.
- **Nacharbeit beenden:** Nach der Bearbeitung wird `recovery_in_progress=False`.
  Erfolg entfernt die Nacharbeitsstrategie; ein neuer Defekt setzt sie zurück.

Die Maschine erzeugt das Ergebnis. Die Steuerung entscheidet über die Reaktion.

#### Abschluss der Verarbeitung und Zustände

- **Auswahl löschen:** `selected_operation` und `selected_machine` auf `None` setzen.
- **Ablegen:** Job mit seiner Priorität in den Zielstore legen und `location` setzen.
- **Freigeben:** `current_job=None` setzen und eine neue Aktion anfordern.

Die wichtigsten Maschinenzustände sind:

- `waiting`: Die Maschine wartet auf eine Aktion.
- `blocked`: Der Ausgangspuffer kann keinen fertigen Job aufnehmen.
- `unmounting`: Ein Schutz- oder Produktionswerkzeug wird entfernt.
- `mounting`: Ein Produktions- oder Schutzwerkzeug wird montiert.
- `working`: Die Operation wird ausgeführt.
- `returning`: Die Verarbeitung ist beendet und der Job wird abgelegt.

#### UML-Zustandsdiagramm von `SimMachine`

Die Steuerung wählt über die Bridge den Job und die Bearbeitung.
Das Diagramm zeigt die dabei durchlaufenen Maschinenzustände.

```mermaid
stateDiagram-v2
    [*] --> waiting

    waiting --> blocked: Ausgangspuffer voll
    blocked --> waiting: Ausgangspuffer hat Platz

    waiting --> waiting: wait_machine
    waiting --> working: process_machine_job mit keep_tool
    waiting --> unmounting: process_machine_job mit Werkzeugwechsel

    note right of waiting
        pick_machine_job lädt den ausgewählten Job
        und speichert ihn in current_job.
        Die Maschine bleibt wartend, bis
        process_machine_job empfangen wird.
    end note

    unmounting --> mounting: Werkzeug entfernt
    mounting --> working: Werkzeug montiert
    working --> returning: Verarbeitung beendet
    returning --> waiting: Job im Zielstore abgelegt
    returning --> blocked: Ausgangspuffer voll

    note right of working
        Nach der Verarbeitung erfolgen Qualitätsprüfung
        und Speicherung eines erkannten Defekts.
    end note
```

### `SimMachineShutdown` in `SimMachine.py`

**Aufgabe:** Einen einmaligen Werkzeugabschluss ausführen. Diese Komponente
ist neu gegenüber `origin/main`.

- **Werkzeug wechseln:** Produktionswerkzeug demontieren und Schutzwerkzeug
  mit `dummy_tool_mount_time` montieren. Ist es bereits montiert, entfällt der Wechsel.
- **Starten:** Der [SimulationRunner](sources/SpineML/SimulationExecution/SimulationRunner.py)
  startet diesen Prozess nicht. `simulate()` tut dies nur bei `till == sim.inf`,
  wenn der erste Lauf nicht durch den CompletionWatcher gestoppt wurde.
- **Kennzahlen:** Tatsächlich ausgeführte Wechsel zählen zu `tool_change_time`.
  Gespeicherte Jobabschlusszeiten und Makespan ändern sich dadurch nicht.

### `SimScenario.py`

**Aufgabe:** Für jeden Auftrag eine `SimOrder`-Komponente erzeugen.

**Erweiterungen:**

- **Bridge weitergeben:** Jeder Auftrag reicht sie an seine Jobs weiter.
- **Produktionsende überwachen:** Einen `SimCompletionWatcher` für alle Jobs erzeugen.

### `SimCompletionWatcher` in `SimScenario.py`

**Aufgabe:** Den Lauf beenden, sobald alle Jobprozesse abgeschlossen sind.
Diese Salabim-Komponente ist neu.

#### Automatisches Simulationsende

1. Alle erzeugten Jobs einmalig sammeln.
2. Jede Simulationszeiteinheit prüfen, ob alle `process_finished=True` haben.
   Dieses Flag setzt die Abschlussaktion mit `finish_process=True`.
3. Bei nicht leerer Jobliste und vollständigem Abschluss `sim.SimulationStopped`
   auslösen. Der Runner fängt das Signal ab und sammelt die Kennzahlen.

### Seed und Reproduzierbarkeit

Ein **Seed** ist der Startwert eines Zufallszahlengenerators. Der
[Runner](sources/SpineML/SimulationExecution/SimulationRunner.py) setzt vor
jedem Lauf `random.seed(seed)`, `sim.Environment(random_seed=seed)` und
`SimMachine.QUALITY_SEED`.

- **Pro Maschine:** Geschwindigkeit, Dauervariation und Anlaufverzögerung
  werden einmal gezogen. Automatische Defektwahrscheinlichkeiten verwenden
  Seed und Maschinenidentität; ausdrücklich gesetzte Werte bleiben gleich.
- **Pro Bewegung:** Jede Achsenbewegung zieht einen Geschwindigkeitsfaktor.
- **Pro Bearbeitung:** Der Kontextschlüssel bestimmt die Zufallszahlen der
  [Qualitätsprüfung](#defektprüfung-und-recovery).

Bei gleichen Eingaben und Entscheidungen wird der Zufallsablauf wiederholt.
Andere Policies oder Gewichtssätze können trotz gleichem Seed andere
Produktionsabläufe erzeugen. `simulate(...)` selbst hat kein `seed`-Argument;
die beschriebene Vorgabe erfolgt über den Runner.

## SimulationBridge

Die [SimulationBridge](sources/SpineML/SimulationInterface/SimulationBridge.py)
verbindet die laufenden Salabim-Komponenten mit einer austauschbaren Policy.
Sie ist unabhängig von der Steuerung. Datentypen und Schnittstellen stehen in
[PolicyInterface.py](sources/SpineML/SimulationInterface/PolicyInterface.py).

| Seite | Aufgabe |
| --- | --- |
| Simulationskomponenten | Zustände ändern, Aktionen anfordern und empfangene Aktionen ausführen. |
| Policy | Aus einer `PolicyObservation` eine `PolicyDecision` mit den ausgewählten Aktionen erzeugen. |
| Bridge | Beobachtungen zusammenstellen, die Policy aufrufen, IDs auflösen und Aktionen zustellen. |

Routen, Scores, Auswahl und die Vermeidung konkurrierender Picks gehören zur
Policy. Ohne übergebene Policy lädt die Bridge bei Bedarf eine `HeuristicPolicy`.

### Registrierung und Aktions-Stores

- `register()` meldet Jobs, Maschinen und Roboter mit ihrer Policy-ID an.
  Sie erhalten eigene Aktions-Stores und erscheinen im Snapshot.
- `register_corridor()` registriert Korridore und ihre Stores nur für die
  ID-Auflösung, ohne eigenen Aktions-Store.
- `register_store()` ordnet Store-Namen den Salabim-Stores zu.
- Stores sowie `SimLayout`, `SimCorridorArm`, `SimOrder`, `SimScenario`
  und `SimCompletionWatcher` entscheiden nicht selbst und erhalten keinen Aktions-Store.

### Warum die Policy IDs verwendet

Beobachtungen enthalten Zustandsdaten und IDs statt Laufzeitobjekten.
Die Policy benennt Jobs, Operationen, Maschinen und Stores, ohne sie direkt
zu verändern. Erst die Bridge ersetzt IDs durch Objektreferenzen.

**Beispiel: Die Policy wählt die Maschine `Near basic`.**

1. Die Policy gibt `selected_machine_id: "Near basic"` im Payload zurück.
2. Die Bridge findet das konfigurierte `Machine`-Objekt in `machines_by_id`.
3. Sie ersetzt `selected_machine_id` durch `selected_machine` mit diesem
   Objekt. Der Roboter kann die Auswahl damit am Job speichern.

`policy_payload_id_mappings()` ordnet ID-Felder den Objektfeldern und Registern
zu. `create_simulation_actions()` kopiert den Payload und löst die IDs auf.
Ein ausdrücklich übergebenes `None` bleibt `None`.

**Maschinenauswahl, Aktionsempfänger und Puffer unterscheiden:**

| ID-Angabe | Was bezeichnet sie? |
| --- | --- |
| `selected_machine_id: "Near basic"` | Die konfigurierte Maschine, die für die Bearbeitung ausgewählt wurde. |
| `target_id: "SimMachine:Near basic:left"` | Die ausführende Maschinenkomponente, wenn eine Aktion an diese Maschine geschickt wird. |
| `target_store_id: "Near basic in"` | Den Eingangspuffer, in dem ein Job abgelegt oder aus dem er aufgenommen werden soll. |

### Zustände melden und Aktionen empfangen

Eine aktionsfähige Komponente wiederholt diese Schritte:

1. `yield bridge.request_action(self)` markiert sie als wartend und meldet
   eine Zustandsänderung.
2. `action = yield bridge.action(self)` entnimmt die ausgewählte Aktion aus
   ihrem Aktions-Store.
3. Sie führt die Aktion aus und aktualisiert ihre Daten.

`request_action()` ruft `notify_state_change()` auf. Diese Methode erhöht die
Zustandsversion und legt einen `PolicyTrigger` mit Ereignis-ID, Sender-ID,
Version und Simulationszeit im zentralen Store ab.

`notify_state_change()` allein löst eine neue Beobachtung aus, markiert den
Sender aber nicht als wartend. Die mitgelieferten Policies berücksichtigen
nur Objekte mit `is_waiting_for_action=True`.

### Snapshot und Aktualitätsprüfung

Die Bridge entnimmt einen Trigger und lässt mit `hold(0)` gleichzeitige
Ereignisse ausführen. Danach sammelt sie vorliegende Trigger derselben
Simulationszeit und erzeugt eine `PolicyObservation` mit diesem Snapshot:

| Feld | Inhalt |
| --- | --- |
| `time`, `state_version` | Aktuelle Simulationszeit und Version der gemeldeten Zustandsänderungen. |
| `simulation_object_states_by_id` | Zustände aller registrierten aktionsfähigen Komponenten, einschließlich ihrer Store-/Jobdaten und `is_waiting_for_action`. |
| `configuration_model` | ID-basierte Konfiguration von Layouts, Korridoren, Maschinen, Operationen, Produkt- und Werkzeugtypen. |
| `remaining_routes_by_job_id` | Aktuell vorbereitete technische Rest-Routen je Job mit Operationsfolge, Maschinenfolge und beiden Restanzahlen. |
| `policy_trigger_event_ids`, `policy_trigger_sender_ids` | IDs der auslösenden Triggergruppe und ihrer Sender, wenn diese Gruppe übergeben wurde. |

Das Konfigurationsmodell wird einmal erstellt, die Laufzeitzustände bei jedem
Snapshot neu beobachtet.

Für die mitgelieferten Policies verwendet die Bridge dieselbe
ActionGenerator-Instanz wie die anschließende Aktionserzeugung. Dieser Generator
bereitet die Routeninformationen vor und verwendet bereits berechnete
Grundrouten innerhalb dieses Snapshots erneut. Die Place-Aktionen und die
Restangaben für das Netz benötigen dadurch keine getrennte Berechnung derselben
Routenabfrage. Beim nächsten Snapshot beginnt diese Aufbereitung neu; es wird
keine Route für den gesamten Simulationslauf eingefroren. Aktuelle Zielpuffer
und weitere Ausführbarkeitsbedingungen werden weiterhin beim Erzeugen der
jeweiligen Aktionen geprüft.

Nach `policy.make_decision()` prüft die Bridge die Snapshot-Version. Wurde eine
Zustandsänderung gemeldet, wiederholt sie Beobachtung und Entscheidung. Nur eine
aktuelle Entscheidung wird in `SimulationAction`-Objekte übersetzt und verteilt.
Das ersetzt weder Generatorprüfungen noch die fachliche Prüfung eigener Aktionen.

### Ablauf zwischen Simulation und Policy

```mermaid
flowchart TD
    A[Simulationskomponente fordert eine Aktion an<br/>oder meldet eine Zustandsänderung]
    A --> B[SimulationBridge legt einen<br/>PolicyTrigger im zentralen Store ab]
    B --> C[Eingegangene Trigger<br/>derselben Simulationszeit sammeln]
    C --> D[Snapshot aus Zustandsdaten<br/>und Konfigurationsmodell erstellen]
    D --> E[Übergebene Policy erhält<br/>eine PolicyObservation]
    E --> F[Policy wählt Aktionen<br/>für wartende Objekte]
    F --> G{Zustandsversion noch aktuell?}
    G -- Nein --> D
    G -- Ja --> H[IDs auflösen und<br/>SimulationActions erstellen]
    H --> I[Aktion im Aktions-Store<br/>des jeweiligen Zielobjekts ablegen]
    I --> J[Simulationskomponente empfängt<br/>und führt die Aktion aus]
    J --> A
```

### UML-Sequenzdiagramm eines Simulationszyklus

```mermaid
sequenceDiagram
    participant Sim as Simulationsobjekt
    participant Bridge as SimulationBridge
    participant Policy as Übergebene Policy

    Sim->>Bridge: request_action() oder notify_state_change()
    Bridge->>Bridge: Trigger sammeln und Snapshot erstellen
    Bridge->>Policy: PolicyObservation mit Daten und IDs
    Policy->>Policy: Aktionen für wartende Objekte auswählen
    Policy-->>Bridge: PolicyDecision
    Bridge->>Bridge: Zustandsversion prüfen
    Bridge->>Bridge: IDs in echte Objekte auflösen
    Bridge-->>Sim: SimulationAction im Aktions-Store
    Sim->>Sim: Aktion ausführen und Daten aktualisieren
    Sim->>Bridge: Nächste Anforderung oder Zustandsmeldung
```

Eine `PolicyDecision` kann mehrere wartende Objekte bedienen. Erst nach ihrer
Rückgabe stellt die Bridge die Aktionen zu; die Komponenten führen sie aus.

<a id="schnittstellen-der-steuerung"></a>

### Wie Generator, Policy und Bridge zusammenarbeiten

Die Bridge ruft `policy.make_decision(observation)` auf. Die Policy holt
Kandidaten vom Generator und gibt ihre Auswahl als `PolicyDecision` zurück.
Diese Schnittstelle ist in
[PolicyInterface.py](sources/SpineML/SimulationInterface/PolicyInterface.py)
definiert.

Alle drei Policies nutzen standardmäßig den
[`SpineActionGenerator`](#actiongenerator), wählen aber unterschiedlich aus:

| Konkrete Policy | Aktionsauswahl |
| --- | --- |
| [`HeuristicPolicy`](sources/SpineML/Control/HeuristicPolicy/HeuristicPolicy.py) | `LocalHeuristicActionEvaluator` berechnet die Scores; `HeuristicActionSelector` wählt anhand dieser Scores aus. |
| [`RandomPolicy`](sources/SpineML/Control/RandomPolicy/RandomPolicy.py) | Wählt gleichverteilt zufällig unter Nicht-Warteaktionen. Warten ist nur der Fallback; ausgewählte Picks erhalten die neutrale Priorität `0.0`. |
| [`RLSimulationPolicy`](sources/SpineML/Control/RLPolicy/Shared/RLSimulationPolicy.py) | Eine übergebene Entscheidungsfunktion wählt den Index eines Kandidaten. Gibt es nur einen Kandidaten, wird er standardmäßig direkt übernommen. |

**Nur die HeuristicPolicy benötigt Selector und Evaluator.**

Das Diagramm zeigt den Datenfluss. **Nur der Zweig der eingesetzten Policy
wird verwendet:**

```mermaid
flowchart TD
    B["SimulationBridge erstellt<br/>PolicyObservation"]
    B --> P["Bridge ruft die eingesetzte Policy auf:<br/>make_decision(observation)"]

    subgraph Auswahl["Innerhalb dieser Policy: Auswahl für wartende Objekte"]
        P --> G["SpineActionGenerator.generate_actions()<br/>erzeugt Kandidaten für ein Objekt"]

        subgraph Heuristik["HeuristicPolicy"]
            HS["HeuristicActionSelector<br/>Bewertung anfordern und Aktion auswählen"]
            HE["LocalHeuristicActionEvaluator<br/>Score eines Kandidaten berechnen"]
            HS -->|Bewertungsanfrage für jeden Kandidaten| HE
            HE -->|Score zurück| HS
        end

        subgraph Zufall["RandomPolicy"]
            R["Zufällig unter Nicht-Warteaktionen wählen<br/>Warten nur als Fallback"]
        end

        subgraph RL["RLSimulationPolicy"]
            L["Entscheidungsfunktion wählt Kandidatenindex<br/>Einzelkandidat standardmäßig direkt übernehmen"]
        end

        G -->|Kandidaten zurück| HS
        G -->|Kandidaten zurück| R
        G -->|Kandidaten zurück| L
        HS -->|Nach der Bewertung: ausgewählte Aktion| S["Ausgewählte Aktion sammeln"]
        R --> S
        L --> S
        S --> N{"Weitere wartende Objekte?"}
        N -->|Ja| G
    end

    N -->|Nein| D["Policy gibt ihre endgültige Auswahl<br/>als PolicyDecision an die Bridge zurück"]
    D --> V{"Snapshot-Version noch aktuell?"}
    V -->|Nein: neue Beobachtung erstellen| B
    V -->|Ja| A["Bridge löst IDs in Objekte auf<br/>und erstellt SimulationActions"]
    A --> T["Bridge legt die Aktionen in die<br/>Aktions-Stores der Zielkomponenten"]
    T --> E["Job, Roboter oder Maschine<br/>führt die empfangene Aktion aus"]
```

**Der Generator wählt nicht aus und ruft die Bridge nicht auf.** Er gibt
Kandidaten an die Policy zurück; erst ihre vollständige Entscheidung geht
an die Bridge.

<a id="generalcontrol"></a>
<a id="aktionserzeugung-und-policies"></a>

## ActionGenerator

`SpineActionGenerator` steht in
[ActionGeneration/SpineActionGenerator.py](sources/SpineML/Control/ActionGeneration/SpineActionGenerator.py).
`generate_actions(observation)` liefert Dictionaries mit `action_type` und
vollständigem `payload` für `observation.current_object_id`. Pick-Payloads
enthalten bereits die EDD-basierte `queue_priority`.

`_generate_actions()` erzeugt Kandidaten nach Objekttyp und Zustand.
`generate_actions()` entfernt Duplikate und behält jeweils den ersten Eintrag.
Er berechnet keine Scores, wählt nichts aus und verändert keine Komponente.

<a id="pick-priorität-im-actiongenerator"></a>

### Berechnung der Pick-Priorität

`calculate_edd_priority()` berechnet `queue_priority` aus Jobdeadline und
Simulationszeit. `create_pick_actions_for_store()` und
`create_machine_pick_actions()` tragen sie direkt in Roboter- und
Maschinen-Pick-Payloads ein.

Für `r = latest_end_time - current_time` gilt:

| Situation | `queue_priority` |
| --- | --- |
| Vor oder genau an der Deadline (`r >= 0`) | `0.5 / (1 + r)` |
| Nach der Deadline (`r < 0`, Überfälligkeit `u = -r`) | `0.5 + 0.5 * u / (1 + u)` |

**Beispiel mit Deadline `10`:**

| Aktuelle Zeit | Restzeit `r` | Berechnung | `queue_priority` |
| --- | --- | --- | --- |
| `8` | `2` | `0.5 / (1 + 2)` | `1 / 6 ≈ 0.167` |
| `10` | `0` | `0.5 / (1 + 0)` | `0.5` |
| `11` | `−1` | `0.5 + 0.5 × 1 / (1 + 1)` | `0.75` |

Mit näherer oder stärker überschrittener Deadline steigt die EDD-Priorität.
Sie dient der späteren Store-Einordnung, ist aber kein Aktionsscore und wählt
keinen Job aus. Der Generator schreibt sie nicht direkt in den Job.
Die Heuristik liest sie zur Bewertung; die RL-Policy übernimmt die Kandidaten
unverändert. `RandomPolicy` ignoriert sie bei der Auswahl und setzt im
gewählten Pick-Payload `queue_priority = 0.0`.

### Welche Aktionen werden für welches Objekt erzeugt?

`_generate_actions()` ruft je nach Objekttyp die passende Erzeugungsmethode auf.

#### Job

Die erste zutreffende Zeile bestimmt die Aktionen:

| Bedingung | Erzeugte Aktionen |
| --- | --- |
| `completed_time is not None` und `due_state is None` | `complete_job` |
| `general_state == "defect"` und `recovery_in_progress == True` | `wait_job` |
| Job defekt, keine laufende Nacharbeit und Defektschwere unter `0.001` oder ab `0.6` | `job_scrap` |
| Job defekt, keine laufende Nacharbeit und `0.001 <= defect_severity < 0.6` | `job_rework_on_alternative_machine` für gefundene Alternativmaschinen;<br/>`job_rework_on_defect_machine`, wenn die [Verfügbarkeitsprüfung](#nacharbeitskandidaten) erfolgreich ist;<br/>`downgrade_product` und `wait_job` |
| `released == False` | `release_job` und `wait_job` |
| Sonst | `wait_job` |

#### Main-Roboter

- **Kein Job geladen:** `create_main_robot_pick_actions()` erzeugt für jeden
  Job im Startlager und in den Main-Stores der Korridore einen
  `pick_main_robot`-Kandidaten. Dazu kommt `wait_main_robot`.
- **Job geladen:** `create_main_robot_place_actions()` prüft die folgenden
  Fälle in dieser Reihenfolge:

| Zustand des geladenen Jobs | Ziel der `place_main_robot`-Kandidaten |
| --- | --- |
| Defekt; nächste Operation und Maschine bereits gespeichert | Arm-Eingangspuffer der gespeicherten Maschine. |
| Defekt; keine solche Auswahl, aber Defektoperation und Defektmaschine bekannt | Arm-Eingangspuffer der Defektmaschine sowie der gefundenen Alternativmaschinen. |
| Defekt; weder diese Auswahl noch beide Defekt-IDs vorhanden | Kein Place-Kandidat. |
| Nicht defekt; als Ausschuss markiert, herabgestuft oder Zielprodukttyp erreicht | Endlager. |
| Sonst | Arm-Eingangspuffer der jeweils nächsten Maschine aus `selectable_routes_for_job()`. |

**Kapazität:** Place-Kandidaten benötigen `has_capacity == True` am Zielstore.
`wait_main_robot` wird immer angeboten; ohne Ablageziel bleibt nur Warten.

**Defekte Jobs:** Hier entstehen nur Transportaktionen (`place_main_robot`),
keine `job_rework_*`-Aktionen. Geprüft werden Zielmaschine, Korridorzugehörigkeit
zum Layout und Arm-Pufferkapazität, nicht erneut die
[Verfügbarkeit der Defektmaschine](#nacharbeitskandidaten).

#### Korridorroboter

- **Kein Job geladen:** `create_corridor_arm_robot_pick_actions()` erzeugt
  für jeden Job im eigenen Arm-Eingangspuffer und in den Ausgangspuffern
  seiner Maschinen einen `pick_corridor_arm_robot`-Kandidaten. Dazu kommt
  `wait_corridor_arm_robot`.
- **Job geladen und als Ausschuss markiert, herabgestuft oder
  Zielprodukttyp erreicht:** `create_corridor_arm_robot_place_actions()`
  bietet das Ablegen im Main-Store des aktuellen Korridors an.
- **Anderer geladener Job:** Sind nächste Operation und Maschine bereits
  gespeichert, verwendet die Methode diese Auswahl. Andernfalls fragt sie
  `selectable_routes_for_job()` ab. Für jede nächste Maschine ergibt sich
  das Ablageziel so:

| Lage der nächsten Maschine | Ziel der `place_corridor_arm_robot`-Aktion |
| --- | --- |
| Vom eigenen Roboter bedient | Eingangspuffer dieser Maschine. |
| Im selben Korridor, am anderen Arm | Eingangspuffer des anderen Korridorarms. |
| In einem anderen Korridor | Main-Store des aktuellen Korridors. |

**Kapazität:** Place-Kandidaten benötigen `has_capacity == True` am Zielstore.
`wait_corridor_arm_robot` wird immer angeboten. Für defekte Jobs ohne
gespeicherte Nacharbeitsauswahl entsteht hier keine Ersatzroute aus Defektdaten.

#### Maschine

| Zustand | Erzeugte Aktionen |
| --- | --- |
| Kein Job geladen | `create_machine_pick_actions()`: je ein `pick_machine_job` pro Job im Eingangspuffer sowie `wait_machine`. |
| Job geladen und Ausgangspuffer hat Platz (`has_capacity == True`) | `create_machine_process_actions()`: nur `process_machine_job`. |
| Job geladen und Ausgangspuffer voll | `create_machine_process_actions()`: nur `wait_machine`. |

**Werkzeugvorbereitung:** Der Payload übernimmt die gewählte Operation und
Maschine und enthält `tool_setup_action`:

| Prüfung in dieser Reihenfolge | `tool_setup_action` |
| --- | --- |
| Werkzeugwechsel nötig, kein Werkzeug montiert | `unmount_dummy_tool_and_mount_tool` |
| Werkzeugwechsel nötig, anderes Werkzeug montiert | `unmount_and_mount_tool` |
| Kein Werkzeugwechsel nötig, Restlebensdauer reicht nicht aus | `replace_tool_same_type` |
| Sonst | `keep_tool` |

Werkzeugvorbereitung gehört zu `process_machine_job`, nicht zu eigenen Kandidaten.

### Mehrere Kandidaten pro wartendem Objekt

Alle erlaubten Möglichkeiten bilden eine Kandidatenliste. Die Policy wählt
daraus; der Generator führt nichts aus. Die folgenden Payloads sind Beispiele
mit schematischen IDs. In echten Läufen müssen diese zur Konfiguration passen.

**Beispiel: Herabstufung eines defekten Jobs**

- Im [Nacharbeitsbereich](#job) konkurriert Herabstufung mit Nacharbeit und
  Warten. Gibt es weder alternative Route noch verfügbare Defektmaschine, bleiben
  `downgrade_product` und `wait_job`; Herabstufung erfolgt nicht automatisch.
- Verwendet wird das vorgesehene Ergebnis der fehlerhaften Operation,
  gegebenenfalls ein Zwischenprodukt statt des Auftragsziels.
- Der Payload setzt diesen Produkttyp als `processing_state`, dazu
  `general_state="intact"` und das Qualitätskennzeichen `downgraded=True`.

Beispiel für eine Herabstufungsaktion:

```json
{
  "action_type": "downgrade_product",
  "payload": {
    "selected_operation_id": null,
    "selected_machine_id": null,
    "processing_state": "produkt_b",
    "general_state": "intact",
    "downgraded": true,
    "downgrade_product_type_id": "produkt_b",
    "defect_recovery_strategy": "downgrade"
  }
}
```

**Beispiel: Pick eines Roboters**

Für jeden auswählbaren Job entsteht eine `pick_*`-Aktion, dazu `wait_*`.
Zwei Jobs ergeben also zwei Pick-Kandidaten und eine Warteaktion.

Beispiel für eine Pick-Aktion des Main-Roboters bei Deadline `10` und
aktueller Zeit `9`: `queue_priority = 0.5 / (1 + 1) = 0.25`.

```json
{
  "action_type": "pick_main_robot",
  "payload": {
    "target_type": "start_storage",
    "target_store_id": "start",
    "selected_job_id": "auftrag_1:1",
    "queue_priority": 0.25,
    "storage_out_time": 1.0
  }
}
```

**Beispiel: Place eines Roboters**

Eine Route bestimmt die nächste Operation, Maschine und damit den Zielstore.
Hat dieser Platz, entsteht ein `place_*`-Kandidat. Verschiedene nächste
Schritte können mehrere Kandidaten ergeben. Dazu kommt `wait_*`;
Duplikate werden anschließend entfernt.

Beispiel für eine Place-Aktion des Main-Roboters:

```json
{
  "action_type": "place_main_robot",
  "payload": {
    "target_type": "sim_corridor_store_arm_input",
    "selected_operation_id": "operation_1",
    "selected_machine_id": "machine_1",
    "sim_corridor_id": "corridor_1",
    "target_store_id": "corridor_1 left",
    "storage_in_time": 1.0
  }
}
```

**Beispiel: Verarbeitung auf einer Maschine**

Ein Job ist geladen und der Ausgangspuffer hat Platz. Der Payload enthält
Operation, Werkzeug, Lebensdauerwerte, Werkzeugvorbereitung und Ausgangsstore.

Beispiel für eine Verarbeitungsaktion:

```json
{
  "action_type": "process_machine_job",
  "payload": {
    "operation_id": "operation_1",
    "planned_machine_id": "machine_1",
    "tool_type_id": "tool_1",
    "total_life_units": 100,
    "consumed_life_units": 5,
    "remaining_life_units_before_operation": 80,
    "tool_setup_action": "keep_tool",
    "target_store_id": "machine_1 out"
  }
}
```

### Identische Kandidaten entfernen

Gleicher `action_type` und gleicher Payload gelten als Duplikat. Das kann
vorkommen, wenn verschiedene vollständige Routen denselben nächsten Schritt
haben. Unterschiedliche Payloads bleiben erhalten.

Diese Bereinigung betrifft nur ein Objekt. Konkurrierende Picks verschiedener
Roboter verhindert die Policy: Die [Heuristik](#heuristicpolicy) verwirft
spätere doppelte Picks; Random- und RL-Policy filtern bereits vergebene Jobs
vor ihrer nächsten Auswahl.

### Berechnung von Operations- und Maschinenrouten

Eine **Route** verbindet Operations- und Maschinenfolge. Ein Aktionskandidat
enthält nur die **nächste Operation und Maschine**; er reserviert nicht die
gesamte Route.

1. **Operationsfolgen finden:**
   `calculate_operation_sequences_between()` sucht vom aktuellen zum
   Zielprodukttyp. Bei der Freigabe nutzt `create_release_job_action()`
   stattdessen `calculate_operation_sequences()`, das vom Zielprodukt
   rückwärts sucht.

2. **Passende Maschinen zuordnen:**
   `calculate_machine_sequences_from_operation_sequence()` prüft für jede
   Operation:

   - Stimmt der Maschinentyp mit dem benötigten Typ überein?
   - Gehört die Maschine zum ausgewählten Layout?
   - Falls `tool_type_ids` angegeben ist: Enthält diese Liste den benötigten
     Werkzeugtyp?

   Jede passende Kombination wird aufgenommen. **Aktuelle Belegung und
   Pufferkapazität werden dabei nicht geprüft.**

3. **Routen für einen Job liefern:**
   `selectable_routes_for_job()` liefert bei gespeicherter Nacharbeitsstrategie
   nur die festgelegte Operation und Maschine. Sonst erhalten defekte,
   ausgeschusterte, herabgestufte, unkonfigurierte und bereits fertige Jobs
   keine normale Route. Für die übrigen Jobs werden Operations- und
   Maschinenfolgen kombiniert.

<a id="nacharbeitskandidaten"></a>

### Nacharbeitskandidaten

Die [Nacharbeitsaktionen](#job) haben unterschiedliche Voraussetzungen:

- **`job_rework_on_defect_machine`:**
  `machine_available_for_rework()` muss alle vier Bedingungen bestätigen:

  - Auf der Defektmaschine ist kein Job geladen (`current_job_id is None`).
  - Ihr Zustand ist `"waiting"`.
  - Ihr Eingangspuffer hat freie Kapazität (`available_capacity > 0`).
  - Ihr Ausgangspuffer hat freie Kapazität (`available_capacity > 0`).

- **`job_rework_on_alternative_machine`:**
  `find_rework_routes_with_alternative_machine()` liest die Defektdaten und
  das Zielprodukt. `find_alternative_rework_routes()` sucht Routen, die zuerst
  **dieselbe fehlerhafte Operation auf einer anderen Maschine wiederholen**
  und danach zum Zielprodukt führen. Geprüft werden Maschinentyp, Layout und
  Werkzeug. Die Defektmaschine ist nur als erste Maschine ausgeschlossen.

  **Belegung und Puffer der Alternativmaschine werden hier nicht geprüft.**
  Die Kapazitätsprüfung des nächsten Ablageziels
  erfolgt beim [Main-Roboter](#main-roboter) beziehungsweise beim
  [Korridorroboter](#korridorroboter).

Gleiche nächste Nacharbeitsschritte entfernt `generate_actions()` als Duplikate.

## RandomPolicy: zufällige Vergleichssteuerung

[`RandomPolicy`](sources/SpineML/Control/RandomPolicy/RandomPolicy.py) nutzt
dieselbe Schnittstelle, Bridge und denselben Generator wie die Heuristik.
Sie benötigt weder Evaluator noch Selector und verwendet keine Scores,
lokalen Gewichte oder EDD-Priorität zur Auswahl.

`make_decision()` wählt für jedes wartende Objekt:

1. Der Generator liefert die technisch möglichen Aktionskandidaten.
2. Picks für einen in dieser Entscheidung bereits ausgewählten Job werden
   ausgeschlossen, damit derselbe Job nicht gleichzeitig zweimal gepickt wird.
3. Gibt es Nicht-Warteaktionen, wird **gleichverteilt unter diesen Kandidaten**
   gewählt. Jeder verbleibende Kandidat hat die Wahrscheinlichkeit `1 / n`.
4. Nur wenn keine Nicht-Warteaktion verfügbar ist, wird eine angebotene
   `wait_*`-Aktion gewählt. Ohne Kandidaten wird keine Aktion zurückgegeben.

- **Nicht-Warteaktionen:** Freigabe, Pick, Ablegen, Verarbeitung und mögliche
  Defektbehandlungen heißen im Code „produktiv“.
- **Auswahl pro Kandidat:** Drei Routen sind drei Auswahlmöglichkeiten,
  auch bei gleicher Aktionsart.
- **Neutrale Picks:** `queue_priority = 0.0` erhält die Store-Reihenfolge bei
  gleicher Priorität.
- Zufällig ist nur die Auswahl unter technisch möglichen Kandidaten.
  Die Heuristik bleibt Standardsteuerung.

Ein Headless-Lauf mit dieser Policy:

```python
from SpineML.Control.RandomPolicy.RandomPolicy import RandomPolicy
from SpineML.SimulationExecution.FactoryLoader import load_layout_and_scenario
from SpineML.SimulationExecution.SimulationRunner import SimulationRunner

layout, scenario = load_layout_and_scenario("example_5.py")
runner = SimulationRunner(layout, scenario)
metrics = runner.run_policy(RandomPolicy(seed=101), seed=101)
```

Jeder unabhängige Lauf erhält eine neue `RandomPolicy` mit eigenem
`random.Random(seed)`. Der Runner setzt den Simulations-Seed getrennt davon;
Policy-Auswahl und globaler Simulationszufall bleiben unabhängig.

<a id="generatorselectorpolicy"></a>

## HeuristicPolicy

[HeuristicPolicy.py](sources/SpineML/Control/HeuristicPolicy/HeuristicPolicy.py)
verbindet standardmäßig
`SpineActionGenerator`, `LocalHeuristicActionEvaluator(HeuristicWeights())`
und `HeuristicActionSelector`. Alle drei Bausteine sind austauschbar.
Der Evaluator bewertet die vollständigen Generatorkandidaten.

### Ablauf von `make_decision()`

1. Snapshot-Objekte in Einfügereihenfolge durchlaufen; nur
   `is_waiting_for_action=True` berücksichtigen.
2. Je Objekt eine `PolicyObservation` mit seiner `current_object_id` und
   demselben Snapshot erstellen.
3. Kandidaten erzeugen, durch den Evaluator bewerten und vom Selector auswählen lassen.
4. Ausgewählte `SelectedObjectAction`-Objekte sammeln. Bei doppelten Picks
   desselben Jobs nur den ersten behalten, ohne Ersatzaktion für die übrigen.
5. Alle verbleibenden Aktionen als `PolicyDecision` an die Bridge geben.

<a id="ablauf-der-generalcontrol"></a>

### Ablauf der heuristischen Policy

```mermaid
flowchart TD
    A[PolicyObservation] --> B[Für jedes wartende Objekt:<br/>vollständige Kandidaten erzeugen<br/>Pick-Payload inklusive queue_priority]
    B --> C[Evaluator berechnet direkt Aktionsscores]
    C --> D[HeuristicActionSelector<br/>wählt einen Kandidaten]
    D --> E[Auswahl aller Objekte sammeln]
    E --> F[Spätere doppelte Picks<br/>desselben Jobs verwerfen]
    F --> G[PolicyDecision an die Bridge]
    G --> H[Bridge löst IDs auf<br/>und stellt Aktionen zu]
```

Die Gewichtssuche verändert die `HeuristicWeights` der
[lokalen Bewertung](#heuristicpolicy-lokale-aktionsbewertung), nicht die Generatorregeln.

<a id="actionselector"></a>

### HeuristicActionSelector

[HeuristicActionSelector.py](sources/SpineML/Control/HeuristicPolicy/HeuristicActionSelector.py)
erhält Kandidatenliste, Evaluator, Beobachtung und Ziel-ID eines Objekts.
Er erzeugt keine Aktionen. Random- und RL-Policy verwenden ihn nicht.

Der Standard-Selector arbeitet so:

1. Ohne Kandidaten eine leere `PolicyDecision` zurückgeben.
2. Jeden Kandidaten unverändert mit
   `LocalHeuristicActionEvaluator.evaluate_action()` bewerten, ohne zusätzliche
   Payload-Vorbereitung.
3. Alle Aktionen mit dem höchsten Score als beste Aktionen sammeln.
4. Aktionen bis `0.05` darunter als fast gleich gut sammeln, beispielsweise
   ab `0.75` bei einem Höchstscore von `0.80`.
5. **Exploration:** Mit `EXPLORATION_EPSILON = 0.10` eine fast gleich gute,
   aber nicht exakt beste Alternative ausprobieren. Dabei Nicht-Warteaktionen
   bevorzugen. Ohne solche Alternative eine exakt beste Aktion wählen.
6. **Sonst:** Zufällig eine exakt beste Aktion wählen, also nur Gleichstände auflösen.

Die gewählte Aktion geht als `PolicyDecision` an die `HeuristicPolicy`.
Exploration erprobt nahe Alternativen, verändert aber weder Scores noch
Gewichtssätze. Auch Defektstrategien werden weiterhin regulär bewertet.
Andere Entscheidungen können globale Kennzahlen ändern; gemeinsame Seeds
und Mittelwerte mehrerer Läufe berücksichtigen diesen Einfluss.

`HeuristicPolicyFactory(weights)(seed)` erzeugt je Lauf einen frischen Selector
mit eigenem `random.Random(seed)`. Ohne `rng` nutzt ein direkt erzeugter
Selector dagegen das gemeinsame Python-`random`-Modul.

<a id="heuristiccontrol"></a>

<a id="heuristicpolicy-lokale-aktionsbewertung"></a>

### Lokale Aktionsbewertung

#### Ziel und Grundidee

Die Heuristik vergleicht **die technisch möglichen Aktionen jedes wartenden
Objekts**. Der Evaluator berechnet Scores; der
[HeuristicActionSelector](#actionselector) wählt daraus eine Aktion.
Höher ist vorteilhafter.

- **Lokale Regeln:** Kurze Wege, dringende Jobs und passende Werkzeuge
  erhalten hohe Teilwerte. Der Gewichtssatz bestimmt ihre Bedeutung im Score.
- **Kein Gesamtplan:** Die Policy berechnet nicht alle zukünftigen Folgen.
  Sie entscheidet bei jeder Beobachtung neu, meist für eine beste Aktion,
  gelegentlich für eine fast gleich gute Alternative.
- **Lokale und globale Bewertung:** Hohe Aktionsscores garantieren kein
  besseres Produktionsergebnis. Die [Gewichtssuche](#optimierungsvorgang)
  vergleicht deshalb globale Bewertungszahlen vollständiger Läufe.

#### Ablauf der Bewertung

Umgesetzt in
[LocalHeuristicActionEvaluator.py](sources/SpineML/Control/HeuristicPolicy/LocalHeuristicActionEvaluator.py):

1. **Kandidaten übernehmen:** Vollständige Payloads einschließlich
   `queue_priority` direkt verwenden, ohne erneute Vorbereitung.
2. **Rohwerte lesen:** `evaluate_action()` ruft nach `action_type` die passende
   Methode auf, etwa `evaluate_machine_pick_action()`. Sie liest Kriterien
   aus Zustand, Konfiguration und Payload.
3. **Teilwerte bilden:** Heuristische Regeln bilden gültige Rohwerte auf
   `[0, 1]` ab, etwa `inverse_scale(4) = 0.2`.
4. **Score berechnen:** `calculate_action_score()` bildet den gewichteten
   Durchschnitt. Bei bestimmten Defektaktionen folgt ein Deadline-Strafabzug.
   Der Endscore darf negativ sein und wird nicht begrenzt.
5. **Auswählen:** Der Selector wählt anhand der Scores; erst der
   Simulationskern führt die Aktion aus.

#### Bewertungsgrößen und heuristische Regeln

- **Bewertungsgröße:** Rohwert, etwa Transportzeit `4`.
- **Heuristische Regel:** Bevorzugte Eigenschaft, etwa kürzere Transportzeit.
- **Teilwert:** Zahlenwert der Regel, etwa `inverse_scale(4) = 0.2`.
  Bei allen folgenden Regeln ist höher vorteilhafter.

#### Allgemeine heuristische Regeln

##### 1. Termindruck: dringendere Jobs bevorzugen

- **Bewertungsgröße:** Restzeit `t = latest_end_time − aktuelle Zeit`.
  `latest_end_time` ist die Auftragsdeadline.
- **Regel:** Mit näherer oder stärker überschrittener Deadline steigt die
  EDD-Priorität (`Earliest Due Date`).
- **Abbildung in [`SpineActionGenerator.calculate_edd_priority()`](sources/SpineML/Control/ActionGeneration/SpineActionGenerator.py):**
  - Bei `t >= 0`: `Teilwert = 0.5 × inverse_scale(t)`.
  - Bei `t < 0`: `Teilwert = 0.5 + 0.5 × direct_scale(-t)`.
- **Beispiel:** Zwei Zeiteinheiten vor der Deadline ergibt sich etwa
  `0.167`, genau bei der Deadline `0.5` und zwei Zeiteinheiten danach etwa
  `0.833`.
- **Berechnung:** Picks enthalten den Wert im Payload. Für Freigabe und
  Warten nutzt der Evaluator dieselbe Generator-Methode. Die allgemeinen
  Skalierer `inverse_scale()` und `direct_scale()` stehen im Evaluator.

- **Wertebereich:** Vor der Deadline unter `0.5`, genau dort `0.5`, danach
  darüber. Bei großer Restzeit nähert sie sich `0`, bei großer Überfälligkeit `1`.

```mermaid
xychart-beta
    title "EDD-Priorität nach Zeit bis zur Deadline"
    x-axis "Zeit bis Deadline (negativ = überfällig)" [-4, -3, -2, -1, 0, 1, 2, 3, 4]
    y-axis "EDD-Teilwert" 0 --> 1
    line [0.9, 0.875, 0.833, 0.75, 0.5, 0.25, 0.167, 0.125, 0.1]
```

- **Verwendung:** [Freigabe](#freigabe-release_job),
  [Roboter-Pick](#roboter-pick-pick_main_robot-und-pick_corridor_arm_robot),
  [Maschinen-Pick](#maschinen-pick-pick_machine_job),
  [normales Warten](#normales-warten-wait_) und
  [Warten bei einem Defekt](#warten-bei-einem-defekt-wait_job).

##### 2. Verarbeitungs-, Transport- und Lagerzeiten: kürzere Zeiten bevorzugen

- **Bewertungsgröße:** Eine nichtnegative Zeit `x`.
- **Regel:** Kürzere Zeiten erhalten höhere Teilwerte.
- **Abbildung:** `inverse_scale(x) = 1 / (1 + x)`.
- **Beispiel:** Zeit `1 → 0.5`; Zeit `4 → 0.2`.

- **Grenzwerte:** `x = 0` ergibt `1`; für wachsendes `x` nähert sich der Wert `0`.

```mermaid
xychart-beta
    title "Inverse-Skalierung: je kleiner x, desto höher der Vorteil"
    x-axis "Rohwert x" [0, 1, 2, 3, 4, 5]
    y-axis "Teilwert" 0 --> 1
    line [1, 0.5, 0.333, 0.25, 0.2, 0.167]
```

- **Verwendung:** [Freigabe](#freigabe-release_job),
  [Roboter-Pick](#roboter-pick-pick_main_robot-und-pick_corridor_arm_robot),
  [Maschinen-Pick](#maschinen-pick-pick_machine_job),
  [Ablegen](#ablegen-place_main_robot-und-place_corridor_arm_robot),
  [Nacharbeit auf der Defektmaschine](#nacharbeit-auf-der-defektmaschine-job_rework_on_defect_machine) und
  [Nacharbeit auf einer anderen Maschine](#nacharbeit-auf-einer-anderen-maschine-job_rework_on_alternative_machine).

##### 3. Maschinenwarteschlange: weniger wartende Jobs bevorzugen

- **Bewertungsgröße:** Anzahl `n` der Jobs im Eingangspuffer der Maschine.
- **Regel:** Kürzere Warteschlangen erhalten höhere Teilwerte.
- **Abbildung:** `inverse_scale(n) = 1 / (1 + n)`.
- **Beispiel:** Null Jobs ergeben `1`; drei Jobs `0.25`.

- **Verwendung:** [Ablegen](#ablegen-place_main_robot-und-place_corridor_arm_robot),
  [Nacharbeit auf der Defektmaschine](#nacharbeit-auf-der-defektmaschine-job_rework_on_defect_machine) und
  [Nacharbeit auf einer anderen Maschine](#nacharbeit-auf-einer-anderen-maschine-job_rework_on_alternative_machine).

##### 4. Werkzeugpassung: ein bereits montiertes passendes Werkzeug bevorzugen

- **Bewertungsgröße:** Benötigter und montierter Werkzeugtyp.
- **Regel und Abbildung:** Passender Typ ergibt `1`, anderer oder fehlender
  Typ `0`. Das Kriterium zählt bei Maschinen-Pick und Nacharbeit immer.
- **Beispiel:** Fräser A benötigt und montiert: `1`; Fräser B montiert: `0`.

- **Verwendung:** [Maschinen-Pick](#maschinen-pick-pick_machine_job),
  [Nacharbeit auf der Defektmaschine](#nacharbeit-auf-der-defektmaschine-job_rework_on_defect_machine) und
  [Nacharbeit auf einer anderen Maschine](#nacharbeit-auf-einer-anderen-maschine-job_rework_on_alternative_machine).

##### 5. Werkzeugreserve: mehr Lebensdauer im Verhältnis zum Verbrauch bevorzugen

- **Bewertungsgröße:** Verhältnis
  `r = verbleibende Werkzeuglebensdauer / Verbrauch der geplanten Operation`.
- **Regel:** Größere relative Reserve erhält einen höheren Teilwert.
- **Abbildung:** Bei positivem Verbrauch gilt
  `Teilwert = direct_scale(r) = r / (1 + r)`. Bei Verbrauch `0` entfällt
  das Kriterium wegen Division durch null.
- **Beispiel:** Vier verbleibende und zwei benötigte Einheiten ergeben
  `r = 2` und den Teilwert `2 / 3 ≈ 0.667`.

- **Grenzwerte:** `r = 0` ergibt `0`; für wachsendes `r` nähert sich der Wert `1`.

```mermaid
xychart-beta
    title "Direktskalierung: je größer x, desto höher der Vorteil"
    x-axis "Rohwert x" [0, 1, 2, 3, 4, 5]
    y-axis "Teilwert" 0 --> 1
    line [0, 0.5, 0.667, 0.75, 0.8, 0.833]
```

- **Verwendung:** [Maschinen-Pick](#maschinen-pick-pick_machine_job),
  [Nacharbeit auf der Defektmaschine](#nacharbeit-auf-der-defektmaschine-job_rework_on_defect_machine) und
  [Nacharbeit auf einer anderen Maschine](#nacharbeit-auf-einer-anderen-maschine-job_rework_on_alternative_machine).

##### 6. Freie Pufferkapazität: einen größeren freien Anteil bevorzugen

- **Bewertungsgröße:** Freie Plätze und Gesamtkapazität des Ziel-Stores.
- **Regel:** Ein größerer freier Anteil ist vorteilhafter.
- **Abbildung mit `normalize_ratio()`:**
  `normalize_ratio(freie Plätze, Gesamtkapazität) = freie Plätze / Gesamtkapazität`.
- **Beispiel:** Zwei von zehn Plätzen frei: `0.2`; acht von zehn: `0.8`.

- **Wertebereich:** `[0, 1]` bei positiver, endlicher Kapazität und gültiger Belegung.
- **Verwendung:** [Ablegen](#ablegen-place_main_robot-und-place_corridor_arm_robot).

##### 7. Defektschwere: bei stärkerem Defekt die Herabstufung höher bewerten

- **Bewertungsgröße:** `defect_severity` des Jobs.
- **Regel:** Höhere Defektschwere spricht stärker für Herabstufung.
- **Abbildung in `evaluate_defect_action()`:**
  `Teilwert = defect_severity`, unverändert im Bereich `[0, 1]`.
- **Beispiel:** Schweregrad `0.2 → 0.2`; Schweregrad `0.5 → 0.5`.

- **Verwendung:** [Herabstufung](#herabstufung-downgrade_product).

##### 8. Warten: je höher der Termindruck, desto niedriger der Teilwert

- **Bewertungsgröße:** EDD-Priorität des Jobs.
- **Regel:** Höhere Dringlichkeit macht Warten weniger vorteilhaft.
- **Abbildung:** Bei bekannter Deadline verwenden `evaluate_wait_action()`
  und `evaluate_defect_action()` dieselbe Formel:
  `Teilwert = 1.0 - EDD`.
- **Ohne Job oder Deadline:** `evaluate_wait_action()` verwendet den festen
  Ersatzwert `DEFAULT_WAIT_SCORE = 0.01`.
- **Beispiel:** `EDD = 0.75` ergibt `0.25`. Bei Defekt kann ein Strafabzug folgen.

- **Verwendung:** [Normales Warten](#normales-warten-wait_) und
  [Warten bei einem Defekt](#warten-bei-einem-defekt-wait_job).

#### Verwendung der Bewertungsgrößen nach Aktionstyp

Die folgenden Abschnitte nennen Rohwerte, Ermittlung und Gewichte je Aktion.
Die Kriterien verlinken auf [Regeln mit Formeln und Beispielen](#allgemeine-heuristische-regeln).
`Teilwert × Gewicht` bezeichnet einen Beitrag; der
[Gesamtscore](#gewichte-und-gesamtscore) teilt ihre Summe durch die Gewichtssumme.
Optionale Kriterien entfallen nur unter den genannten Bedingungen, nicht bei
Teilwert `0`. Ohne passende Dispatchregel liefert `evaluate_action()` den Score `0`.

##### Freigabe: `release_job`

`evaluate_release_action()` berücksichtigt:

1. **[Termindruck](#1-termindruck-dringendere-jobs-bevorzugen):** `EDD × release_edd_weight`.
2. **[Durchschnittliche Routenverarbeitungszeit](#2-verarbeitungs--transport--und-lagerzeiten-kürzere-zeiten-bevorzugen):**
   `inverse_scale(erwartete Verarbeitungszeit) × release_average_route_duration_weight`.

###### Ermittlung der Routenzeit

`estimate_release_processing_time()` ermittelt Operationsfolgen zum Zielprodukt,
addiert je Route die konfigurierten Operationsdauern und mittelt die Routenzeiten.

Beispiel:

- Route A: Zwei Operationen mit Dauer `3` und `5` ergeben insgesamt `8`.
- Route B: Zwei Operationen mit Dauer `4` und `8` ergeben insgesamt `12`.
- Der Rohwert für die Freigabe ist `(8 + 12) / 2 = 10`.
- Daraus entsteht der Teilwert `inverse_scale(10) = 1 / 11 ≈ 0.091`.

Der Mittelwert bewertet die Freigabe, wählt keine Route aus und enthält keine
Transport- oder Wartezeiten.

##### Roboter-Pick: `pick_main_robot` und `pick_corridor_arm_robot`

Der Roboter nimmt einen Job aus einem Quell-Store auf.
`evaluate_robot_pick_action()` berücksichtigt:

1. **[EDD-/Queue-Priorität](#1-termindruck-dringendere-jobs-bevorzugen):** `EDD × queue_priority_weight`.
2. **[Entnahmezeit](#2-verarbeitungs--transport--und-lagerzeiten-kürzere-zeiten-bevorzugen):** `inverse_scale(storage_out_time) × pick_source_storage_time_weight`.
   Das Kriterium geht nur ein, wenn `storage_out_time` im Payload vorhanden ist.
3. **[Transportzeit](#2-verarbeitungs--transport--und-lagerzeiten-kürzere-zeiten-bevorzugen):** `inverse_scale(Transportzeit) × pick_short_transport_time_weight`.

###### Ermittlung der Transportzeit

`transport_time_value()` schätzt die achsweise Fahrt von der Roboterposition
zum Quell-Store (`target_store_id`):

`Transportzeit = (|Δx| + |Δy| + |Δz|) / Grundgeschwindigkeit`

Beispiel: X-Weg `3`, Y-Weg `1` und Grundgeschwindigkeit `2` ergeben
`(3 + 1 + 0) / 2 = 2` Zeiteinheiten und `inverse_scale(2) ≈ 0.333`.

###### Auslagerzeit am Quell-Store

`pick_source_storage_time_value()` liest `storage_out_time` aus dem Payload.
Das ist die Entnahmezeit, nicht die Fahrtzeit. Fehlt das Feld, entfällt das
Kriterium. Zeit `2` ergibt `inverse_scale(2) ≈ 0.333`. Transport und Entnahme
haben getrennte Gewichte.

##### Maschinen-Pick: `pick_machine_job`

Die Maschine nimmt einen Job aus ihrem Eingangspuffer auf.
`evaluate_machine_pick_action()` berücksichtigt:

1. **[EDD-/Queue-Priorität](#1-termindruck-dringendere-jobs-bevorzugen):** `EDD × queue_priority_weight`.
2. **[Operationsdauer](#2-verarbeitungs--transport--und-lagerzeiten-kürzere-zeiten-bevorzugen):** `inverse_scale(operation.duration) × machine_pick_operation_duration_weight`.
   Hier zählt die konfigurierte Operationsdauer.
3. **[Werkzeugpassung](#4-werkzeugpassung-ein-bereits-montiertes-passendes-werkzeug-bevorzugen):** `Werkzeugpassung × machine_pick_tool_match_weight`.
   Dieses Kriterium geht immer ein.
4. **[Werkzeugreserve](#5-werkzeugreserve-mehr-lebensdauer-im-verhältnis-zum-verbrauch-bevorzugen):**
   `direct_scale(verbleibende Lebensdauer / geplanter Verbrauch) × machine_pick_tool_reserve_weight`.
   Berücksichtigt, wenn der Lebensdauerverbrauch der Operation positiv ist.

###### Verwendete Operationsdauer

Der Evaluator liest `selected_operation_id` aus dem Job und verwendet deren
`operation.duration`. Es zählt nur die nächste Operation, nicht die restliche
Route. Dauer `4` ergibt `inverse_scale(4) = 0.2`; Dauer `1` ergibt `0.5`.

##### Verarbeitung: `process_machine_job`

`evaluate_process_action()` liefert `0`. Bei geladener Maschine und freiem
Ausgangspuffer ist dies der einzige Kandidat; Score `0` verhindert die Ausführung nicht.

##### Ablegen: `place_main_robot` und `place_corridor_arm_robot`

Der Roboter legt den Job in einem Ziel-Store ab, ohne ihn zu verarbeiten.
`evaluate_place_action()` berücksichtigt:

1. **[Freie Zielkapazität](#6-freie-pufferkapazität-einen-größeren-freien-anteil-bevorzugen):**
   `Anteil freier Plätze × target_store_free_capacity_weight`.
   `target_store_capacity_value()` ermittelt dafür den freien Kapazitätsanteil.
2. **[Transportzeit](#2-verarbeitungs--transport--und-lagerzeiten-kürzere-zeiten-bevorzugen):**
   `inverse_scale(Transportzeit) × place_short_transport_time_weight`.
3. **[Einlagerungszeit](#2-verarbeitungs--transport--und-lagerzeiten-kürzere-zeiten-bevorzugen):**
   `inverse_scale(storage_in_time) × place_target_storage_time_weight`,
   falls `storage_in_time` im Payload vorhanden ist.
4. **[Maschinenwarteschlange](#3-maschinenwarteschlange-weniger-wartende-jobs-bevorzugen):**
   `inverse_scale(Warteschlangenlänge) × place_machine_queue_length_weight`.
   `place_machine_queue_value()` liest die Anzahl der Jobs im Eingangspuffer,
   falls eine Zielmaschine angegeben ist.
5. **[Dauer der nächsten Operation](#2-verarbeitungs--transport--und-lagerzeiten-kürzere-zeiten-bevorzugen):**
   `inverse_scale(operation.duration) × place_operation_duration_weight`,
   falls der Payload eine nächste Operation enthält.

###### Verwendete Zeitwerte

- **Transportzeit:** `transport_time_value()` verwendet den Weg von der
  Roboterposition zum Ziel-Store (`target_store_id`):

`Transportzeit = (|Δx| + |Δy| + |Δz|) / Grundgeschwindigkeit`

- **Transport-Teilwert:** `inverse_scale(Transportzeit)`.
- **Operationsdauer am Ziel:** `place_processing_time_value()` liest bei
  `selected_operation_id` im Payload die `operation.duration`.
  Sie bewertet das Ziel, nicht die Ablagedauer: Dauer `4` ergibt `0.2`.
  Ohne Operation entfällt das Kriterium.
- **Einlagerzeit:** `place_target_storage_time_value()` liest `storage_in_time`.
  Dies ist die Ablagezeit, nicht die Fahrtzeit, mit eigenem Teilwert.
  Zeit `2` ergibt `inverse_scale(2) ≈ 0.333`; ohne Feld entfällt das Kriterium.

##### Normales Warten: `wait_*`

- **Geltungsbereich:** Nicht defekte Jobs sowie Roboter und Maschinen.
- **Datenquelle:** `evaluate_wait_action()` nutzt die
  [EDD-Priorität](#1-termindruck-dringendere-jobs-bevorzugen) des wartenden
  beziehungsweise aktuell geladenen Jobs.
- **Beispielsituation:** Bei einer geladenen Maschine mit vollem
  Ausgangspuffer erzeugt der Generator nur `wait_machine`.
- **[Warteregel](#8-warten-je-höher-der-termindruck-desto-niedriger-der-teilwert):**

`Teilwert = 1.0 - EDD`

- **Ersatzwert:** Ohne Job oder dessen Deadline gilt
  `DEFAULT_WAIT_SCORE = 0.01`.
- **Beispiel:** `EDD = 0.75` ergibt den Teilwert `1.0 - 0.75 = 0.25`.
- **Gesamtscore:** Nur dieser Teilwert mit `wait_action_weight` geht ein.
  Das Gewicht kürzt sich heraus; Score und Teilwert sind gleich.

##### Defektbehandlung

Der [ActionGenerator](#job) bestimmt die angebotenen Defektaktionen.
[`evaluate_defect_action()`](sources/SpineML/Control/HeuristicPolicy/LocalHeuristicActionEvaluator.py)
bewertet sie; Nacharbeit delegiert sie an `evaluate_defect_recovery_action()`.
Der [Selector](#actionselector) wählt anhand der Scores.

Beide Nacharbeitsarten verwenden dieselben Kriterien und Gewichte.
Ihre Deadline-Strafen sind getrennt einstellbar, standardmäßig beide `0.5`.

**Welche Rolle spielt die Deadline?**

`remaining_time = latest_end_time − aktuelle Zeit`

- **Davor (`remaining_time > 0`):** Keine Deadline-Strafen oder -Boni.
- **Ab dann (`remaining_time <= 0`):** Strafabzug bei Nacharbeit und Warten;
  zusätzlicher Teilwert im Durchschnitt bei Herabstufung.
- **Beispiel:** Deadline `10`, Zeit `8`: Restzeit `2`, erste Regel.
  Zeit `10` oder `11`: Restzeit `0` oder `−1`, zweite Regel.
- **Kein Verbot:** Nacharbeit bleibt wählbar. Der Evaluator prüft nicht,
  ob sie rechtzeitig fertig werden kann.

Die folgenden Beispiele verwenden den [Standardgewichtssatz](#heuristicweights).
Die [Begründung der Deadline-Werte](#warum-diese-deadline-strafen-und-dieser-bonus)
folgt nach den einzelnen Defektaktionen.

###### Nacharbeit auf der Defektmaschine: `job_rework_on_defect_machine`

Die fehlerhafte Operation wird auf derselben Maschine wiederholt, auf der
der Produktdefekt entstand. Alle Maschinen- und Werkzeugdaten beziehen sich
auf diese „Defektmaschine“.

**Bewertungsgrößen und Teilwerte:**

| Bewertungsgröße | Berechnung des Teilwerts | Gewichtsparameter (Standard) |
| --- | --- | --- |
| [Maschinenwarteschlange](#3-maschinenwarteschlange-weniger-wartende-jobs-bevorzugen) | `inverse_scale(Anzahl Jobs im Eingangspuffer)` | `defect_recovery_machine_queue_length_weight` (`0.3`) |
| [Transportzeit](#2-verarbeitungs--transport--und-lagerzeiten-kürzere-zeiten-bevorzugen) | `inverse_scale(geschätzte Transportzeit)` | `defect_recovery_transport_time_weight` (`0.2`) |
| [Werkzeugpassung](#4-werkzeugpassung-ein-bereits-montiertes-passendes-werkzeug-bevorzugen) | Benötigter Werkzeugtyp montiert: `1`, sonst `0` | `defect_recovery_tool_match_weight` (`0.2`) |
| [Werkzeugreserve](#5-werkzeugreserve-mehr-lebensdauer-im-verhältnis-zum-verbrauch-bevorzugen) | `direct_scale(verbleibende Lebensdauer / Verbrauch der Operation)` | `defect_recovery_tool_reserve_weight` (`0.2`) |

- **Optional:** Transportzeit nur bei möglicher Schätzung, Werkzeugreserve
  nur bei positivem Verbrauch. Sonst entfällt jeweils auch das Gewicht.
- **Transport zur selben Maschine:** Ein- und Ausgangspuffer haben dieselben
  Modellkoordinaten. Vom Ausgangs- zum Eingangspuffer beträgt die Wegschätzung
  daher `0`, der Teilwert `inverse_scale(0) = 1`. Aufnahme und Ablage kosten
  in der Simulation trotzdem Zeit.
- **Score:** [Gewichteter Durchschnitt](#gewichte-und-gesamtscore), ab der
  Deadline abzüglich `rework_defect_machine_deadline_penalty_weight`
  (Standard: `0.5`).

**Rechenbeispiel:** Eingangspuffer leer, Job im Ausgangspuffer, passendes
Werkzeug montiert. Restlebensdauer und Verbrauch sind jeweils `5`.
Teilwerte: Warteschlange `1`, Transport `1`, Werkzeugpassung `1`, Reserve
`direct_scale(5 / 5) = 0.5`:

`Nacharbeitsscore = (1 × 0.3 + 1 × 0.2 + 1 × 0.2 + 0.5 × 0.2) / (0.3 + 0.2 + 0.2 + 0.2) = 8 / 9 ≈ 0.889`

| Deadline | Aktuelle Zeit | Endscore |
| --- | --- | --- |
| `10` | `8` – vor der Deadline | `8 / 9 ≈ 0.889`, kein Abzug |
| `10` | `11` – Deadline überschritten | `8 / 9 − 0.5 = 7 / 18 ≈ 0.389` |

###### Nacharbeit auf einer anderen Maschine: `job_rework_on_alternative_machine`

Dieselbe fehlerhafte Operation wird auf einer anderen geeigneten Maschine
wiederholt. Bewertet werden deren Warteschlange, Werkzeug und Werkzeuglebensdauer.

**Bewertungsgrößen und Teilwerte:**

| Bewertungsgröße | Berechnung des Teilwerts | Gewichtsparameter (Standard) |
| --- | --- | --- |
| [Maschinenwarteschlange](#3-maschinenwarteschlange-weniger-wartende-jobs-bevorzugen) | `inverse_scale(Anzahl Jobs im Eingangspuffer)` | `defect_recovery_machine_queue_length_weight` (`0.3`) |
| [Transportzeit](#2-verarbeitungs--transport--und-lagerzeiten-kürzere-zeiten-bevorzugen) | `inverse_scale(geschätzte Transportzeit zur ausgewählten Maschine)` | `defect_recovery_transport_time_weight` (`0.2`) |
| [Werkzeugpassung](#4-werkzeugpassung-ein-bereits-montiertes-passendes-werkzeug-bevorzugen) | Benötigter Werkzeugtyp montiert: `1`, sonst `0` | `defect_recovery_tool_match_weight` (`0.2`) |
| [Werkzeugreserve](#5-werkzeugreserve-mehr-lebensdauer-im-verhältnis-zum-verbrauch-bevorzugen) | `direct_scale(verbleibende Lebensdauer / Verbrauch der Operation)` | `defect_recovery_tool_reserve_weight` (`0.2`) |

- **Optional:** Transportzeit nur bei möglicher Schätzung, Werkzeugreserve
  nur bei positivem Verbrauch; sonst entfällt auch das jeweilige Gewicht.
- **Transport:** `defect_recovery_transport_time_value()` nutzt den direkten
  Abstand vom Jobstandort zum Eingangspuffer der gewählten Maschine:

`geschätzte Transportzeit = (|Δx| + |Δy| + |Δz|) / Grundgeschwindigkeit`

- **Geschwindigkeit:** Konfigurierte Grundgeschwindigkeit eines Korridorarms
  im Zielkorridor, ersatzweise eines Main-Roboters. Zwischenpuffer, Aufnahme,
  Ablage und Wartezeiten fehlen in dieser Schätzung.
- **Score:** [Gewichteter Durchschnitt](#gewichte-und-gesamtscore), ab der
  Deadline abzüglich `rework_alternative_machine_deadline_penalty_weight`
  (Standard: `0.5`).

**Rechenbeispiel:** Eingangspuffer leer, passendes Werkzeug montiert,
Restlebensdauer und Verbrauch jeweils `5`. Abstand und Grundgeschwindigkeit
betragen jeweils `1.5`, also Transportzeit `1.5 / 1.5 = 1`.
Teilwerte: `1`, `inverse_scale(1) = 0.5`, `1`, `direct_scale(5 / 5) = 0.5`:

`Nacharbeitsscore = (1 × 0.3 + 0.5 × 0.2 + 1 × 0.2 + 0.5 × 0.2) / (0.3 + 0.2 + 0.2 + 0.2) = 7 / 9 ≈ 0.778`

| Deadline | Aktuelle Zeit | Endscore |
| --- | --- | --- |
| `10` | `8` – vor der Deadline | `7 / 9 ≈ 0.778`, kein Abzug |
| `10` | `11` – Deadline überschritten | `7 / 9 − 0.5 = 5 / 18 ≈ 0.278` |

###### Herabstufung: `downgrade_product`

- **Zweck:** Statt Nacharbeit das vorgesehene Ergebnis der fehlerhaften
  Operation als herabgestuft übernehmen, gegebenenfalls ein Zwischenprodukt.
  Weitere reguläre Bearbeitung entfällt.
- **Bewertungsgröße:** Die
  [Defektschwere](#7-defektschwere-bei-stärkerem-defekt-die-herabstufung-höher-bewerten)
  wird unverändert als Teilwert verwendet.
- **Score davor:** Nur Defektschwere mit `product_downgrade_defect_severity_weight`;
  der Score entspricht daher der Defektschwere.
- **Score ab der Deadline:** Zusätzlich Teilwert `1` mit
  `deadline_reached_downgrade_bonus_weight`, als gewichteter Durchschnitt:

`Score = (Defektschwere × product_downgrade_defect_severity_weight + 1 × deadline_reached_downgrade_bonus_weight) / (product_downgrade_defect_severity_weight + deadline_reached_downgrade_bonus_weight)`

**Rechenbeispiel:** Der Defektschweregrad beträgt `0.4`.
Beide Gewichte haben im Standardgewichtssatz den Wert `0.5`:

| Deadline | Aktuelle Zeit | Endscore |
| --- | --- | --- |
| `10` | `8` – vor der Deadline | `(0.4 × 0.5) / 0.5 = 0.4` |
| `10` | `11` – Deadline überschritten | `(0.4 × 0.5 + 1 × 0.5) / (0.5 + 0.5) = 0.7` |

Der Bonus erhöht den Score hier von `0.4` auf `0.7`, also um `0.3`,
nicht pauschal um `0.5`.

###### Warten bei einem Defekt: `wait_job`

- **Zweck:** Warten statt neuer Nacharbeit oder Herabstufung; der Defekt bleibt.
- **Bewertungsgröße:**
  [`calculate_edd_priority()`](sources/SpineML/Control/ActionGeneration/SpineActionGenerator.py)
  berechnet den
  [Termindruck als EDD-Priorität](#1-termindruck-dringendere-jobs-bevorzugen).
  Die [Warteregel](#8-warten-je-höher-der-termindruck-desto-niedriger-der-teilwert)
  liefert `1.0 - EDD`: Je dringender der Job, desto niedriger der Teilwert.
- **Score davor:** Nur dieser Teilwert mit `wait_defect_job_weight`, also
  ebenfalls `1.0 - EDD`.
- **Score ab der Deadline:** Abzüglich `deadline_missed_wait_penalty_weight`
  (Standard: `0.2`):

`Score = (1.0 - EDD) - deadline_missed_wait_penalty_weight`

**Rechenbeispiel mit Deadline `10` und Standardstrafe `0.2`:**

| Aktuelle Zeit | Berechnung der EDD-Priorität | Endscore für Warten |
| --- | --- | --- |
| `8` – vor der Deadline | `0.5 × inverse_scale(2) = 1 / 6 ≈ 0.167` | `1 − 1 / 6 = 5 / 6 ≈ 0.833` |
| `10` – Deadline erreicht | `0.5 × inverse_scale(0) = 0.5` | `1 − 0.5 − 0.2 = 0.3` |
| `11` – Deadline überschritten | `0.5 + 0.5 × direct_scale(1) = 0.75` | `1 − 0.75 − 0.2 = 0.05` |

###### Ausschuss: `job_scrap`

- **Zweck:** Den Job als Ausschuss markieren.
- **Angebot:** Ohne laufende Nacharbeit und außerhalb von
  `0.001 <= defect_severity < 0.6` erzeugt der [Generator](#job) nur `job_scrap`.
- **Score:** Konstant `1.0`, unabhängig von Deadline und Gewichten.
  Ausschuss konkurriert hier nicht mit anderen Defektaktionen.

###### Warum diese Deadline-Strafen und dieser Bonus?

Ab der Deadline sollen Nacharbeit und Warten niedriger, Herabstufung höher
bewertet werden. Gewählte Standardgrenzen sind: Nacharbeit höchstens `0.5`,
Warten höchstens `0.3`, Herabstufung mindestens `0.5`.
[HeuristicWeights.py](sources/SpineML/Control/HeuristicPolicy/HeuristicWeights.py)
leitet daraus die Parameter ab:

| Aktion | Mathematische Begründung des Standardwerts ab der Deadline |
| --- | --- |
| Nacharbeit auf [derselben](#nacharbeit-auf-der-defektmaschine-job_rework_on_defect_machine) oder [einer anderen Maschine](#nacharbeit-auf-einer-anderen-maschine-job_rework_on_alternative_machine) | Der gewichtete Durchschnitt ist höchstens `1`. Damit der Endscore höchstens `0.5` ist, wird `1 − 0.5 = 0.5` abgezogen. |
| [Warten](#warten-bei-einem-defekt-wait_job) | Ab der Deadline gilt `EDD >= 0.5`, also `1 − EDD <= 0.5`. Für einen Endscore von höchstens `0.3` wird `0.5 − 0.3 = 0.2` abgezogen. |
| [Herabstufung](#herabstufung-downgrade_product) | Bei Defektschwere `0` soll der Score `0.5` betragen, bei Defektschwere `1` soll er `1` betragen. Das ergibt `Score = 0.5 + 0.5 × Defektschwere`, umgesetzt mit den beiden Gewichten `0.5` und `0.5`. |

- **Bonus:** `0.5 × (1 − Defektschwere)`. Bei positiver Defektschwere liegt
  Herabstufung ab der Deadline über dem maximalen Nacharbeits- und Warte-Score.
- **Grenzen:** Sie gelten nur für den Standardgewichtssatz. Andere
  Gewichtssätze können sie verändern. Es sind gewählte Steuerungsziele,
  keine nachgewiesenen Optimalwerte.

##### Abschluss: `complete_job`

`evaluate_action()` verwendet Teilwert `1` mit `complete_job_weight`.
Da nur ein Teilwert eingeht, ist der Score `1`.

##### Abgrenzung zur tatsächlich simulierten Dauer

Die Simulation liefert **simulierte Ist-Zustände**. Noch nicht ausgeführte
Aktionen bewertet die Heuristik dagegen mit **Schätzungen aus Sollwerten**:

| Zeitwert | Schätzung der Heuristik | Ausführung in der Simulation |
| --- | --- | --- |
| Bearbeitung | Konfigurierte Dauer `operation.duration`; bei Freigabe Summe je Route und anschließend Routenmittelwert. | `SimMachine` berücksichtigt zusätzlich die Größe des Eingangsprodukts, den maschinenspezifischen Geschwindigkeitsfaktor und `processing_variation`. |
| Roboterbewegung | Achsweise Wegstrecke geteilt durch die konfigurierte Grundgeschwindigkeit. | `SimRobot` verändert die Geschwindigkeit für jede Achsbewegung zufällig um bis zu fünf Prozent. |
| Nacharbeitstransport | Direkter achsweiser Weg vom Jobstandort zum Eingangspuffer der Zielmaschine. | Der tatsächliche Transport kann mehrere Roboter, Zwischenpuffer sowie Aufnahme-, Ablage- und Wartezeiten umfassen. |

Die zukünftige tatsächliche Ausführungsdauer kennt die Policy nicht vollständig.

#### Gewichte und Gesamtscore

`calculate_action_score()` erhält je Kriterium ein Paar aus Teilwert und Gewicht.
Die Teilwerte liegen bei gültigen Rohwerten in `[0, 1]`; höher ist besser.
Gewichte bestimmen ihre relative Bedeutung innerhalb derselben Aktion:
`0.6` zählt doppelt so stark wie `0.3`. Die Funktion bildet den gewichteten
Durchschnitt:

`Gesamtscore = Summe(Teilwert × Gewicht) / Summe(zugehörige Gewichte)`

- **Teilwert `0`:** Gültige Bewertung, kein fehlender Wert. Sein Beitrag im
  Zähler ist `0`, sein Gewicht bleibt im Nenner.
- **Beispiel:** Teilwerte `1` und `0`, beide mit Gewicht `1`:

`Gesamtscore = (1 × 1 + 0 × 1) / (1 + 1) = 0.5`

- **Entfallendes Kriterium:** Weder Teilwert noch Gewicht werden übergeben.
  Nur mit dem ersten Kriterium wäre der Score `(1 × 1) / 1 = 1`.
  Deshalb darf Teilwert `0` nicht wie ein fehlendes Kriterium behandelt werden.
- **Beispiel:** Ohne Lebensdauerverbrauch entfällt die Werkzeugreserve.

##### Warum unterschiedliche Kriterien kombiniert werden können

Die Abbildung gibt allen Teilwerten dieselbe Vorteilsrichtung:

- **Transportzeit:** Kleiner ist besser. `inverse_scale(1) = 0.5`,
  `inverse_scale(4) = 0.2`.
- **Freie Kapazität:** Größer ist besser. `freie Plätze / Gesamtkapazität`
  ergibt bei zwei von zehn freien Plätzen `0.2`, bei acht von zehn `0.8`.

Beide dimensionslosen Teilwerte liegen in `[0, 1]`, und höher ist besser.
Ihre Gewichte legen fest, wie stark kurze Fahrten gegenüber freier Kapazität zählen.

##### Warum durch die Gewichtssumme geteilt wird

Die gewichtete Summe hängt von der Größe der Gewichte ab und ist noch kein
Durchschnitt. Die Division durch die Gewichtssumme ergibt relative Anteile:

`Relativer Gewichtsanteil = Gewicht / Summe(aller für diese Aktion verwendeten Gewichte)`

Für alle verwendeten Kriterien derselben Aktion gilt:

`Summe(relativer Gewichtsanteile) = Gewichtssumme / Gewichtssumme = 1`

- Die ursprünglichen Gewichte und die gewichtete Summe müssen nicht `1` ergeben.
- Rundung kann abweichen: Drei Anteile `1/3` ergeben exakt `1`, angezeigt
  werden möglicherweise `0.33 + 0.33 + 0.33 = 0.99`.
- **Beispiel:** Teilwerte `0.8` und `0.2`, Gewichte `1.0` und `0.5`.
  Gewichtssumme `1.5`, relative Anteile `2/3` und `1/3`: Der erste Teilwert
  zählt doppelt. Das Diagramm zeigt die Rechnung:

```mermaid
flowchart TD
    A["Teilwerte: 0.8 und 0.2<br/>Zugehörige Gewichte: 1.0 und 0.5"]
    A --> Z["Zähler: gewichtete Summe<br/>0.8 × 1.0 + 0.2 × 0.5 = 0.9"]
    A --> N["Nenner: Gewichtssumme<br/>1.0 + 0.5 = 1.5"]
    Z --> S["Gesamtscore: Zähler ÷ Nenner<br/>0.9 / 1.5 = 0.6"]
    N --> S
    S --> B["Zwischen den Teilwerten:<br/>0.2 ≤ 0.6 ≤ 0.8<br/>Damit auch im Bereich von 0 bis 1"]
```

Score `0.6` liegt näher am stärker gewichteten Teilwert `0.8`.
Die gewichtete Summe `0.9` allein ist noch kein Gesamtscore.

<a id="warum-der-gesamtscore-zwischen-0-und-1-liegt"></a>

##### Wertebereich vor Deadline-Strafen

Für Teilwert `xᵢ` in `[0, 1]` und positives Gewicht `wᵢ` gilt:

`0 ≤ xᵢ × wᵢ ≤ wᵢ`

Addition aller Beiträge ergibt:

`0 ≤ Summe(Teilwert × Gewicht) ≤ Summe(zugehörige Gewichte)`

Der Zähler liegt zwischen null und dem positiven Nenner. Nach Division gilt:

`0 ≤ Gesamtscore ≤ 1`

Der Bereich entsteht rechnerisch, ohne nachträgliche Begrenzung, und gilt
**vor Strafabzügen**. Gleiche Teilwerte `x` ergeben auch den Durchschnitt `x`,
insbesondere `0` für lauter Nullen und `1` für lauter Einsen:

`Score(x) = Summe(x × Gewicht) / Summe(Gewichte) = x`

```mermaid
xychart-beta
    title "Gewichteter Durchschnitt bei gleichen Teilwerten"
    x-axis "Alle verwendeten Teilwerte = x" [0, 0.25, 0.5, 0.75, 1]
    y-axis "Score vor Strafabzügen" 0 --> 1
    line [0, 0.25, 0.5, 0.75, 1]
```

Bei nur einem Teilwert gilt `(Teilwert × Gewicht) / Gewicht = Teilwert`.
Deshalb verändert das einzige Gewicht von `complete_job` oder normalen
Warteaktionen deren Score nicht.

##### HeuristicWeights

[HeuristicWeights.py](sources/SpineML/Control/HeuristicPolicy/HeuristicWeights.py)
enthält die lokalen Parameter und prüft sie beim Erzeugen auf `(0, 1]`.
`calculate_action_score()` prüft oder begrenzt sie nicht selbst.

[WeightOptimization](sources/SpineML/Control/HeuristicPolicy/WeightOptimization)
verändert diese lokalen Parameter. Die
[globalen Gewichte](#globale-gewichte-in-optimizationpy) bewerten dagegen ganze Produktionsläufe.

#### Rechenbeispiel: zwei Ablageziele

Der Main-Roboter trägt einen intakten, unfertigen Job. Die nächste Operation
kann auf Maschine A oder B erfolgen. Der Generator erzeugt zwei
`place_main_robot`-Kandidaten:

- **Kandidat A:** Den Job in Korridorpuffer A für den Weitertransport zu
  Maschine A ablegen.
- **Kandidat B:** Den Job in Korridorpuffer B für den Weitertransport zu
  Maschine B ablegen.

Das Beispiel verwendet alle fünf Kriterien von `evaluate_place_action()`
und die Standardgewichte aus `HeuristicWeights`.

1. **Rohwerte:** Wege `8` und `2`, Grundgeschwindigkeit `2`: Transportzeiten
   `4` und `1`. In Korridorpuffer A sind vier von zehn Plätzen frei, in B zwei
   von zehn. Vor Maschine A warten drei Jobs, vor B keiner. Einlagerzeit
   jeweils `1`, nächste Operationsdauer jeweils `4`.
2. **Teilwerte:** `inverse_scale()` für Zeiten und Warteschlangenlänge,
   `freie Plätze / Gesamtkapazität` für Kapazität. Höher ist immer besser.
3. **Gewichtssatz:** Standardgewichte laut Tabelle. Kapazität meint den
   **Korridorpuffer**, Warteschlangenlänge den **Eingangspuffer der Zielmaschine**.
4. **Score:** Gewichtete Teilwerte addieren und durch
   `0.2 + 0.25 + 0.15 + 0.25 + 0.15 = 1.0` teilen:

| Bewertungsgröße | Standardgewicht | Kandidat A: Rohwert → Teilwert | Kandidat B: Rohwert → Teilwert |
|---|---|---|---|
| Freie Korridorpufferkapazität | `0.2` | `4 / 10 → 0.4` | `2 / 10 → 0.2` |
| Transportzeit | `0.25` | `4 → 0.2` | `1 → 0.5` |
| Einlagerzeit | `0.15` | `1 → 0.5` | `1 → 0.5` |
| Maschinenwarteschlangenlänge | `0.25` | `3 → 0.25` | `0 → 1` |
| Operationsdauer | `0.15` | `4 → 0.2` | `4 → 0.2` |
| **Gewichtete Summe** | — | `0.2975` | `0.52` |
| **Gesamtscore** | Gewichtssumme `1.0` | `0.2975 / 1.0 = 0.2975` | `0.52 / 1.0 = 0.52` |

Die gewichteten Summen lauten:

- **A:** `0.4 × 0.2 + 0.2 × 0.25 + 0.5 × 0.15 + 0.25 × 0.25 + 0.2 × 0.15 = 0.2975`.
- **B:** `0.2 × 0.2 + 0.5 × 0.25 + 0.5 × 0.15 + 1 × 0.25 + 0.2 × 0.15 = 0.52`.

Die gewichteten Beiträge erklären den Vorteil von B:

- **Freie Pufferkapazität:** A erhält `0.4 × 0.2 = 0.08`, B nur
  `0.2 × 0.2 = 0.04`. Das ist ein Vorteil von `0.04` für A.
- **Transportzeit:** B erhält `0.5 × 0.25 = 0.125`, A nur
  `0.2 × 0.25 = 0.05`. Das ist ein Vorteil von `0.075` für B.
- **Maschinenwarteschlange:** B erhält `1 × 0.25 = 0.25`, A nur
  `0.25 × 0.25 = 0.0625`. Das ist ein Vorteil von `0.1875` für B.

- **Gleiche Beiträge:** Einlagerzeit und Operationsdauer ändern den Abstand
  nicht. Bs Vorteil ist `0.075 + 0.1875 − 0.04 = 0.2225`. Bei Gewichtssumme
  `1.0` entspricht dies dem Scoreabstand `0.52 − 0.2975 = 0.2225`.
- **Warten vergleichen:** Bei aktueller Zeit `11` und Deadline `10` gilt
  `EDD = 0.75`. Der zusätzliche Kandidat `wait_main_robot` erreicht
  `1 − 0.75 = 0.25`; B liegt auch darüber.
- **Neue Beobachtung:** Kandidaten und Scores werden neu bestimmt. Ist
  Puffer B voll, entfällt diese Ablageaktion. Bewertet werden nur erlaubte Kandidaten.

### Optimierungsvorgang

<a id="gesamtablauf-der-optimierung"></a>

#### Ziel der Optimierung

Gesucht wird ein lokaler Gewichtssatz für bessere Produktionsergebnisse.
Dazu wird jeder Satz mit denselben Seeds simuliert. Der kleinere Mittelwert
der globalen Bewertungszahlen gewinnt.

##### Gesamter Optimierungsablauf

Eine **Iteration** umfasst die Schritte 2 bis 5: Gewichtssätze erzeugen,
prüfen, den besten auswählen und über das Weitersuchen entscheiden.

Der unten beschriebene reine Heuristikbenchmark in Schritt 6 ist eine
**optionale Ergänzung für getrennte Laufzeit-/Optimierungsversuche**. Im
normalen Webablauf endet die Suche mit dem Speichern der besten Gewichte.
Erst der Knopf **„Steuerungsvergleich“** startet anschließend den gemeinsamen
Vergleich aus Zufall, Standardheuristik, optimierter Heuristik und dem passenden
Monte-Carlo-Netz: **40 Läufe auf Seeds 91–100**, zehn pro Steuerung.
Dieser Webablauf startet keinen zusätzlichen automatischen Vergleich auf
Seeds 101–105. Siehe [gemeinsame Weboberfläche](#vergleichsergebnisse-im-browser-ansehen).

```mermaid
flowchart TD
    P["0. Modellpfad und Ausführungsmodus wählen<br/>Runner, globale Bewertung und Optimierer vorbereiten"]
    A["1. Standardgewichtssatz mit allen SEEDS simulieren<br/>Feste Baseline-Referenzen berechnen"]
    P --> A
    A --> B
    subgraph Iteration["Eine Iteration: Schritte 2 bis 5"]
        B["2. Gewichtssätze aus Ausgangssatz,<br/>Einzelvarianten und Zufallssätzen erstellen"]
        B --> C["3. Jeden Gewichtssatz mit allen SEEDS simulieren<br/>Globale Kosten je Lauf und Mittelwert je Satz berechnen"]
        C --> D["4. Gewichtssatz mit kleinstem Mittelwert auswählen"]
        D --> E{"5. Weitere Iteration?"}
    end
    E -- Ja --> B
    E -- Nein --> F["6. Optionaler reiner Heuristikbenchmark<br/>Random, Standard und optimiert auf TEST_SEEDS vergleichen"]
```

`sequential` führt die Läufe nacheinander aus; `parallel` verteilt unabhängige
Läufe derselben Phase auf einen Prozesspool. Suche, Seeds, Bewertung und
Ergebnisreihenfolge bleiben gleich. Details stehen unter
[CPU-Ausführung und Messungen](#parallele-optimierung-mit-mehreren-cpu-prozessen).

#### 0. Modell laden und Optimierung starten

<a id="optimierung-starten"></a>

##### Anwendung starten

```console
.\.venv-reinforce\Scripts\python.exe sources/tools/start_web.py
```

1. **Modell prüfen:** Die Oberfläche zeigt den Dateinamen. Standard ist
   `EXAMPLE_FILE = "example_5.py"` in
   [web_app.py](sources/apps/web_app.py).
2. **Workerzahl einstellen:** Der parallele Prozesspool ist für die
   Gewichtssuche voreingestellt. Unabhängige Simulationsläufe werden auf die
   gewählte Zahl CPU-Worker verteilt.
3. **Heuristikoptimierung starten:** Während des Laufs bleiben die zugehörigen
   Start- und Einstellungselemente gesperrt. Der Lauf hat keine 3D-Animation.
   Modell und Code währenddessen nicht ändern.

##### Produktionsbeispiel für den Steuerungsvergleich

[example_5.py](sources/simulationexamples/example_5.py) enthält 24 Jobs aus acht
Aufträgen, drei Endprodukte, zwölf Operationstypen und zwölf Maschinen in drei
Seitenkorridoren. Bearbeitungswege, Werkzeuge, Puffer, Defektrisiken und Termine
bieten unterschiedliche Entscheidungen. Erst ein getrennt ausgeführter
Steuerungsvergleich prüft, ob die gefundenen Gewichte auch außerhalb der Such-Seeds helfen.

<a id="beteiligte-dateien"></a>
<a id="technische-einbindung-modellladen-worker-thread-und-fortschrittsanzeige"></a>

##### Modell und Hintergrundlauf vorbereiten

Oberfläche und Hintergrundthread laufen im selben Python-Prozess.
Die Worker des Prozesspools sind eigene Prozesse.

- **Oberfläche:** Startet den Hintergrundthread und liest Fortschritt und
  Ergebnisse aus `state`.
- **Hintergrundthread:** Koordiniert Baseline und Suche, bei getrennten
  Laufzeitversuchen optional auch den reinen Heuristikbenchmark.
  Globale Bewertung und Mittelwerte werden hier berechnet, nicht im Pool.
- **Direkter Modus:** [FactoryLoader.py](sources/SpineML/SimulationExecution/FactoryLoader.py)
  lädt Layout und Szenario. `SimulationRunner` führt die Policies nacheinander aus.
- **Paralleler Modus:** `ParallelSimulationRunner` erhält den Modellpfad.
  Beim ersten Laufstapel startet der Spawn-Pool. Jeder Worker lädt das Modell
  einmal; jeder Auftrag erhält eine neue Policy, Bridge und Salabim-Umgebung.
- **Abschluss:** Der Hintergrundthread schließt den Pool auch bei Fehlern.
  Erst danach meldet er das Ende. Fehler erscheinen in der Oberfläche.

Die zugehörigen Aufrufe im Code:

| Aufruf | Aufgabe im Ablauf |
| --- | --- |
| `_start_optimization()` | Setzt alte Anzeigeergebnisse zurück und startet den Hintergrundthread. |
| `worker()` | Koordiniert Vorbereitung, Baseline, Gewichtssuche und Abschluss; ein reiner Heuristikbenchmark ist optional. |
| `create_optimizer()` | Erstellt Runner, globale Bewertung und Optimierer; startet noch keine Simulation. |
| `load_layout_and_scenario()` | Liefert `layout` und `scenario`: direkt bei der Vorbereitung, im Pool einmal beim Workerstart. |
| `optimizer.optimize_iteratively(...)` | Führt die Schritte 2 bis 5 aus. |
| `_benchmark_policies()` | Optionaler reiner Heuristikbenchmark aus Schritt 6, nicht der normale gemeinsame Webvergleich mit dem Netz. |

Weitere [Zuständigkeiten](#projektstruktur-und-zuständigkeiten) stehen oben.
Die Suche steht in
[LocalHeuristicWeightOptimizer.py](sources/SpineML/Control/HeuristicPolicy/WeightOptimization/LocalHeuristicWeightOptimizer.py).

##### Suchparameter

Aktuelle Einstellungen in [web_app.py](sources/apps/web_app.py):

| Parameter | Aktueller Wert | Bedeutung |
| --- | --- | --- |
| `SEEDS` | `[1, 2]` | Gemeinsame Simulations-Seeds für Baseline und jeden Gewichtssatz. |
| `TEST_SEEDS` | `[101, 102, 103, 104, 105]` | Nur für den optionalen separaten Heuristikbenchmark. Der normale gemeinsame Webvergleich verwendet Seeds 91–100. |
| `ITERATIONS` | `2` | Höchstens zwei Suchiterationen. |
| `INITIAL_WEIGHT_STEP` | `0.40` | Anfangs addierter beziehungsweise abgezogener Betrag, keine prozentuale Änderung. |
| `EXPLORATION_CANDIDATES` | `3` | Zusätzliche zufällige Gewichtssätze pro Iteration. |
| `RESTART_AFTER_NO_IMPROVEMENT` | `2` | Nach zwei erfolglosen Iterationen die Schrittweite zurücksetzen. |
| `STOP_AFTER_NO_IMPROVEMENT` | `4` | Nach vier aufeinanderfolgenden erfolglosen Iterationen stoppen. |
| `MAX_WORKERS` | Verfügbare logische Prozessoren, höchstens `20` | Obergrenze gleichzeitiger Prozesse im parallelen Modus. |

<a id="1-produktion-mit-standardgewichten-simulieren"></a>

#### 1. Produktion mit dem Standardgewichtssatz simulieren

1. **Baseline simulieren:** `HeuristicWeights()` wird einmal pro Seed aus
   `SEEDS` simuliert, aktuell mit `1` und `2`. Diese Vergleichsläufe bilden
   die Baseline. Sie laufen je nach Modus nacheinander oder parallel.
2. **Feste Referenzen berechnen:** Für jede [Zeitkennzahl](#produktionskennzahlen)
   wird der Baseline-Mittelwert gespeichert. Ein Referenzwert von `0` führt
   zum Fehler und wird nicht ersetzt.
3. **Suche starten:** Erst danach beginnt `optimize_iteratively()`.

- **Beispiel:** `9` und `11` Stunden Produktionsdauer ergeben die Referenz
  `(9 + 11) / 2 = 10` Stunden. Ihre Verwendung zeigt das
  [Rechenbeispiel in Schritt 3](#globale-gewichte-in-optimizationpy).
- **Gültigkeit:** Die Referenzen bleiben für alle folgenden Läufe fest,
  einschließlich des
  [Abschlussvergleichs](#6-gefundenen-gewichtssatz-mit-standardheuristik-und-zufall-vergleichen).

<a id="baseline-technik"></a>

##### Technische Umsetzung: Seeds

Ein Seed ist der Startwert für die Zufallszahlengeneratoren. Der Runner setzt
ihn vor jedem Lauf. Damit werden Zufallsziehungen reproduzierbar.

Im Lauf wiederholt sich:

`Zustand → Policy entscheidet → Simulation führt Aktion aus → neuer Zustand`

Auch Geschwindigkeitsschwankungen und Defekte beeinflussen den Zustand:

`Neuer Zustand = bisheriger Zustand + Auswirkungen der gewählten Aktion + gegebenenfalls Zufallseinflüsse`

Mit demselben Seed werden etwa die anfänglichen Maschinengeschwindigkeiten
für zwei Gewichtssätze gleich ausgelost. Andere Entscheidungen können danach
andere Zustände erzeugen. Der Zufall bleibt also erhalten; verglichen werden
die [Produktionsergebnisse](#produktionskennzahlen) unter denselben Seeds.

<a id="2-varianten-der-lokalen-gewichte-erstellen"></a>

#### 2. Varianten des lokalen Gewichtssatzes erstellen

Ausgangspunkt ist zunächst
[HeuristicWeights()](sources/SpineML/Control/HeuristicPolicy/HeuristicWeights.py).
`optimize_iteratively()` erzeugt daraus vollständige Gewichtssätze auf zwei Arten:

1. **Einzelne Gewichte verändern: `neighboring_weights()`**

   Der Ausgangssatz bleibt enthalten. Für jedes Gewicht entstehen zwei Varianten:
   eine mit `Gewicht − Schrittweite`, eine mit `Gewicht + Schrittweite`.
   Alle anderen Gewichte bleiben gleich. Geänderte Werte werden auf
   `0.000001` bis `1.0` begrenzt.

   **Beispiel mit Schrittweite `0.4`:** Gezeigt sind
   `pick_short_transport_time_weight` und `target_store_free_capacity_weight`.
   Die übrigen **23 Gewichte bleiben unverändert**.

   | Gewichtssatz | Transportzeitgewicht | Kapazitätsgewicht |
   |---|---|---|
   | Ausgangssatz | `0.3` | `0.2` |
   | Nur Transportzeitgewicht verringern | `0.000001` | `0.2` |
   | Nur Transportzeitgewicht erhöhen | `0.7` | `0.2` |
   | Nur Kapazitätsgewicht verringern | `0.3` | `0.000001` |
   | Nur Kapazitätsgewicht erhöhen | `0.3` | `0.6` |

   `0.3 − 0.4` und `0.2 − 0.4` liegen unter der Grenze und werden deshalb
   durch `0.000001` ersetzt.

2. **Weitere Gewichtssätze zufällig zusammenstellen: `random_local_weight_candidates()`**

   Hier wird jedes Gewicht neu gezogen. Alle Werte können also gleichzeitig
   abweichen: zwischen `0.000001` und `1.0`, für `wait_action_weight` nur
   zwischen `0.000001` und `0.1`.

   **Erste Iteration:** `EXPLORATION_CANDIDATES = 3` erzeugt drei Zufallssätze.
   Gezeigt sind drei von jeweils 25 neu gezogenen Werten, auf vier Nachkommastellen
   gerundet. Auch die übrigen 22 Werte werden neu gezogen.

   | Zufallssatz | Transportzeitgewicht | Kapazitätsgewicht | `wait_action_weight` |
   |---|---|---|---|
   | 1 | `0.5113` | `0.4766` | `0.0758` |
   | 2 | `0.9666` | `0.8050` | `0.0434` |
   | 3 | `0.5079` | `0.7066` | `0.0448` |

**Wie viele Gewichtssätze entstehen insgesamt?**

Bei aktuell 25 Gewichten entstehen zunächst:

`1 Ausgangssatz + 2 × 25 Einzelvarianten + 3 Zufallssätze = 54 erzeugte Gewichtssätze`

- **Doppelte entfernen:** Bei vollständig gleichen Sätzen bleibt nur der erste.
  In Iteration 1 bleiben aktuell 53 unterschiedliche Sätze.
- **Umfang:** Zwei Iterationen prüfen höchstens `53 + 54 = 107` Sätze,
  jeweils mit allen Seeds. Mit Baseline und Testvergleich sind das höchstens
  `2 + 107 × 2 + 15 = 231` Simulationen. Die tatsächliche Zahl steht im Laufbericht.
- **Fortschritt:** Gezählt werden nur tatsächlich geprüfte, unterschiedliche Sätze.
  Sie werden in [Schritt 3](#3-produktion-mit-jedem-gewichtssatz-einmal-pro-seed-simulieren-und-bewerten)
  bewertet. Den nächsten Ausgangssatz bestimmt [Schritt 5](#5-weitere-iteration-ausführen).

<a id="3-produktion-mit-jedem-gewichtssatz-mehrfach-simulieren-und-bewerten"></a>

#### 3. Produktion mit jedem Gewichtssatz einmal pro Seed simulieren und bewerten

Jeder Gewichtssatz aus [Schritt 2](#2-varianten-des-lokalen-gewichtssatzes-erstellen)
wird mit jedem Seed aus `SEEDS` vollständig simuliert. Mit `[1, 2]` gilt:

1. Mit Seed `1` simulieren und die [globale Bewertungszahl](#globale-bewertungszahl) berechnen.
2. **Denselben Gewichtssatz** unabhängig mit Seed `2` simulieren und bewerten.
3. Aus **diesen beiden Bewertungszahlen** den [Mittelwert](#mittelwert-über-die-seeds)
   bilden: Summe geteilt durch `2`.

Direkt laufen die Simulationen nacheinander. Parallel bilden alle
Gewichtssatz-Seed-Paare einer Iteration einen Laufstapel. Sie dürfen in anderer
Reihenfolge fertig werden. Sobald alle Seeds eines Satzes vorliegen, berechnet
der Elternprozess dessen Bewertungszahlen und Mittelwert. Erst nach allen
Sätzen wird der beste ausgewählt.

##### Gewichtssätze mit denselben Seeds vergleichen

Jede Diagrammzeile zeigt einen Gewichtssatz mit derselben [Seedliste](#baseline-technik).
Jeder Zweig ist ein vollständiger Lauf. Sein Ergebnis geht nur in den
[Mittelwert seines Gewichtssatzes](#mittelwert-über-die-seeds) ein.

```mermaid
---
config:
  flowchart:
    wrappingWidth: 220
    nodeSpacing: 25
    rankSpacing: 30
---
flowchart LR
    W1["Gewichtssatz 1"] --> A1["Lauf mit Seed 1<br/>→ globale Bewertungszahl"]
    W1 --> A2["Lauf mit Seed 2<br/>→ globale Bewertungszahl"]
    A1 --> M1["Mittlere globale Bewertungszahl<br/>für Gewichtssatz 1"]
    A2 --> M1

    W2["Gewichtssatz 2"] --> B1["Lauf mit Seed 1<br/>→ globale Bewertungszahl"]
    W2 --> B2["Lauf mit Seed 2<br/>→ globale Bewertungszahl"]
    B1 --> M2["Mittlere globale Bewertungszahl<br/>für Gewichtssatz 2"]
    B2 --> M2
```

##### Simulationslauf und Produktionskennzahlen

1. `HeuristicPolicyFactory` erstellt aus Gewichtssatz und Seed eine frische Policy.
2. `SimulationRunner.run_policy()` setzt den Seed, baut die Simulation neu auf
   und führt sie aus, direkt oder im Poolprozess. Die Policy entscheidet über
   Aktionen; ihr Gewichtssatz bleibt unverändert.
3. `collect_global_metrics()` sammelt die Kennzahlen als `GlobalSimulationMetrics`.
   Der Runner gibt sie an den Optimierer zurück. Unfertige Jobs beim Laufende
   führen stattdessen zu einem Fehler.

###### Produktionskennzahlen

Die Bewertung verwendet sieben Kennzahlen; die vier Zeitkennzahlen werden
in Stunden erfasst.

- **Produktionsdauer (`makespan`):** Zeit vom frühesten vorgesehenen
  Auftragsstart (`earliest_start_time`) bis zum letzten Jobabschluss.
  Der gespeicherte Abschlusszeitpunkt liegt nach dem Absenken am Endlager,
  aber vor der letzten Einlagerungszeit und der tatsächlichen Ablage.
- **Gesamtverspätung (`total_tardiness`):** Summe der positiven Verspätungen
  aller abgeschlossenen **Jobs**. Für jeden Job gilt
  `Jobverspätung = max(0, completed_time − Deadline des zugehörigen Auftrags)`.
  Jobs desselben Auftrags zählen einzeln; frühe Abschlüsse verringern die Summe
  nicht. Beispiel: Bei Deadline `10` und Jobabschlüssen
  `8`, `12` und `15` ist die Gesamtverspätung `0 + 2 + 5 = 7`.
  Im Interface heißt diese Kennzahl **Total job tardiness**.
- **Transportzeit (`total_transport_time`):** Summe der Bewegungszeiten für
  X, Y und Z aller Roboter. Ein- und Auslagerungswartezeiten zählen nicht mit.
- **Werkzeugwechselzeit (`tool_change_time`):** Summe der Zeiten aller
  Maschinen für Werkzeugmontage (`mounting`) und -demontage (`unmounting`).
- **Nacharbeitsquote (`rework_rate`):** `rework_job_count / total_jobs`.
  Jeder abgeschlossene Job mit `rework_count > 0` zählt einmal.
  `total_rework_count` zählt dagegen alle gewählten Nacharbeiten, auch mehrere
  beim selben Job.
- **Ausschussquote (`scrap_rate`):** `scrap_job_count / total_jobs`.
  Gezählt werden abgeschlossene Jobs mit `general_state == "scrap"`,
  nicht ihre internen Entscheidungszähler.
- **Herabstufungsquote (`downgrade_rate`):** `downgraded_job_count / total_jobs`.
  Gezählt werden abgeschlossene Jobs mit `general_state == "intact"` und
  `downgraded == True`. Sie zählen nicht zusätzlich unter `intact_jobs`.

`total_jobs` ist jeweils die Gesamtzahl aller Jobs. Davon getrennt summiert
`total_defect_count` alle `job.defect_count`: drei Defekte bei einem Job und
zwei bei einem anderen ergeben fünf Fälle. Diese Ereigniszahl wird nicht
zusätzlich global bewertet.

##### Globale Bewertungszahl

`GlobalSimulationEvaluation` verbindet Zeitaufwand und Qualitätsfolgen zu
einer Zahl pro Lauf. So lässt sich etwa eine kurze Produktionsdauer gegen
viel Ausschuss abwägen. Anders als beim Aktionsscore gilt: **Kleiner ist besser.**

1. **Zeiten umrechnen:** Jede der vier Zeitkennzahlen wird durch ihren eigenen
   [Baseline-Referenzwert](#1-produktion-mit-dem-standardgewichtssatz-simulieren)
   geteilt. `8` Stunden bei Referenz `10` ergeben `0.8`. Der Wert `1` bedeutet
   dieselbe Zeit wie die Referenz; kleiner bedeutet kürzer.
2. **Quoten übernehmen:** Nacharbeits-, Ausschuss- und Herabstufungsquote
   werden nicht durch Baseline-Werte geteilt. Zum Beispiel ergeben `20`
   abgeschlossene Ausschussjobs bei `100` Jobs `20 / 100 = 0.2`.
   Nacharbeit zählt als zusätzlicher Aufwand neben den Zeiten.
3. **Beiträge addieren:** Jeden Wert mit seinem
   [globalen Gewicht](#globale-gewichte-in-optimizationpy) multiplizieren,
   dann die Produkte addieren:

`Globale Bewertungszahl = Summe(umgerechneter Kennzahlwert × globales Gewicht)`

Es wird **nicht durch die Gewichtssumme geteilt**. Globale Gewichte und
Baseline-Referenzen bleiben für alle Gewichtssätze gleich.

<a id="globale-gewichte-in-optimizationpy"></a>

###### Globale Gewichte in `web_app.py`

Die Tabelle verwendet die globalen Gewichte aus dem Code für Gewichtssatz A
mit Seed `1`. Laufdaten und Referenzen sind erfundene Beispieldaten, keine
Messergebnisse. Zeiten stehen in Stunden. Von `100` abgeschlossenen Jobs
wurden `10` nachgearbeitet, `20` als Ausschuss behandelt und `10` herabgestuft.

| Kennzahl | Umrechnung im Beispiel | Globales Gewicht | Beitrag zur Bewertungszahl |
| --- | --- | --- | --- |
| Produktionsdauer (`makespan`) | `8 / 10 = 0.8` | `5.0` | `4.0` |
| Gesamtverspätung | `2 / 4 = 0.5` | `4.0` | `2.0` |
| Transportzeit | `6 / 8 = 0.75` | `1.0` | `0.75` |
| Werkzeugwechselzeit | `1 / 2 = 0.5` | `1.0` | `0.5` |
| Nacharbeitsquote | `10 / 100 = 0.1` | `3.0` | `0.3` |
| Ausschussquote | `20 / 100 = 0.2` | `4.0` | `0.8` |
| Herabstufungsquote | `10 / 100 = 0.1` | `3.0` | `0.3` |

Die letzte Spalte ergibt zusammen:

`4.0 + 2.0 + 0.75 + 0.5 + 0.3 + 0.8 + 0.3 = 8.65`

Ein höheres globales Gewicht verstärkt den Einfluss der Kennzahl.
Steigt nur die Ausschussquote um `0.1`, steigt die Bewertungszahl bei
Gewicht `4.0` um `0.4`.

##### Mittelwert über die Seeds

Aus den Bewertungszahlen aller Seeds **desselben Gewichtssatzes** berechnet
der Optimierer im Elternprozess den Vergleichswert:

`mean_global_cost = Summe(globale Bewertungszahl je Seed) / Anzahl der Seeds`

Für A gilt oben bei Seed `1` der Wert `8.65`. Angenommen, A erreicht mit
Seed `2` den Wert `9.55`, B dagegen `8.9` und `8.7`:

| Gewichtssatz | Bewertungszahl bei Seed `1` | Bewertungszahl bei Seed `2` | Mittelwert `mean_global_cost` |
| --- | --- | --- | --- |
| A | `8.65` | `9.55` | `(8.65 + 9.55) / 2 = 9.1` |
| B | `8.9` | `8.7` | `(8.9 + 8.7) / 2 = 8.8` |

A ist bei Seed `1` besser, B aber im Mittel. Deshalb gewinnt B in
[Schritt 4](#4-gewichtssatz-anhand-der-mittleren-produktionsergebnisse-auswählen).

##### Fortschritt und Ergebnisdiagramme

- **Fortschritt:** `progress` meldet Iteration und ursprünglichen Kandidatenindex;
  die Oberfläche zählt fertige Sätze separat. `Optimization: iteration 1, 9/53
  candidates completed` heißt: neun von 53 Sätzen dieser Iteration sind mit
  allen Seeds geprüft.
- **X-Achse `Candidate`:** Alle folgenden Diagramme nummerieren Gewichtssätze
  fortlaufend über alle Iterationen, in Eingabe- statt Fertigstellungsreihenfolge.
- **Punkte und Linien:** Ein Punkt setzt alle Seed-Ergebnisse voraus.
  Später eingereichte fertige Sätze warten in der Anzeige auf ihre Vorgänger.
  Linien verbinden die Eingabereihenfolge; Kandidat `1` bleibt die Vergleichsbasis.

###### Bedeutung der Kostenkurve

**Mean global cost** zeigt auf der Y-Achse `mean_global_cost`, also die
[mittlere Bewertungszahl](#mittelwert-über-die-seeds) je Gewichtssatz.
„Kosten“ sind hier kein Geldbetrag. Kleiner ist besser.

Die Kurve zeigt alle Versuche, nicht nur Verbesserungen. Sie muss nicht
stetig sinken; ein schlechterer Versuch ersetzt den besten Satz nicht.

###### Einzelne Produktionskennzahlen

**Mean metrics per candidate** zeigt für jede der sieben
[Kennzahlen](#globale-bewertungszahl) den Seed-Mittelwert mit eigener Y-Skala:
Zeiten in Stunden, Quoten in Prozent. Kürzere Zeiten können etwa mit mehr
Ausschuss einhergehen. Die globale Bewertungszahl wägt solche Zielkonflikte ab.

###### Abweichung gegenüber dem ersten Gewichtssatz

**Metric deviation from candidate 1** zeigt Änderungen der Kennzahlmittelwerte:
Zeiten in relativen Prozent, die drei Quoten getrennt davon in Prozentpunkten.

- **Vergleichsbasis:** Kandidat `1` ist der erste eingereichte Satz der gesamten
  Suche, aktuell der Standardgewichtssatz. Er wechselt nicht je Iteration und
  wird nicht nach Fertigstellungszeit bestimmt.
- **Zeitkennzahlen:** Für einen Ausgangswert ungleich `0` gilt:

`Abweichung (%) = (Kennzahlmittelwert − Ausgangswert) / |Ausgangswert| × 100`

- **Zeitbeispiel:** Sinkt die mittlere Produktionsdauer von `10` auf `8`
  Stunden, ist die Abweichung `(8 − 10) / 10 × 100 = −20 %`.
- **Quoten:** Prozentwerte werden direkt voneinander abgezogen.
  Von `0 %` auf `5 %` ergibt `+5` Prozentpunkte;
  von `10 %` auf `20 %` ergibt `+10` Prozentpunkte, nicht `+100` Prozentpunkte.
- **Zeit-Ausgangswert `0`:** Dafür ist keine relative Änderung berechenbar.
  Statt einer Kurve erscheint ein Hinweis im Diagrammtitel, kein künstlicher
  Wert `0 %`. Quoten ab `0 %` bleiben als Prozentpunktdifferenz darstellbar.
- **Vorzeichen:** Negativ bedeutet weniger, positiv mehr.
- **Beurteilung:** Weniger Nacharbeit kann mehr Ausschuss bedeuten.
  Entscheidend bleibt die [mittlere globale Bewertungszahl](#mittelwert-über-die-seeds).
  Die unveränderten Rohmittelwerte stehen im [Kennzahlendiagramm](#einzelne-produktionskennzahlen).

#### 4. Gewichtssatz anhand der mittleren Produktionsergebnisse auswählen

`select_best_local_weight_set_across_seeds()` wählt den kleinsten
[Seed-Mittelwert](#mittelwert-über-die-seeds) dieser Iteration.
Bei Gleichstand gewinnt der erste Satz in Eingabereihenfolge, nicht der
zuerst fertige. Im Beispiel gewinnt B mit `8.8` gegen A mit `9.1`.
Ob B den bisherigen besten Satz ersetzt, entscheidet [Schritt 5](#5-weitere-iteration-ausführen).

<a id="weitere-iterationen-neustart-vorzeitiges-ende-und-rückgabewerte-im-code"></a>

#### 5. Weitere Iteration ausführen?

`optimize_iteratively()` vergleicht den Iterationssieger mit dem bisher besten
Mittelwert. Nur ein kleinerer Wert verbessert ihn; Gleichstand genügt nicht.

- **Erste Iteration oder Verbesserung:** Satz und Mittelwert speichern,
  Schrittweite halbieren, beide Zähler auf `0` setzen.
- **Sonst:** Besten Satz behalten, beide Zähler um `1` erhöhen.

Die beiden Zähler steuern die Suche bei ausbleibender Verbesserung:

- **Neustart-Zähler (`iterations_without_improvement`):** Zählt erfolglose Iterationen
  seit Verbesserung oder Neustart. Bei `2` (`RESTART_AFTER_NO_IMPROVEMENT`)
  werden die Schrittweite auf `INITIAL_WEIGHT_STEP = 0.4` und dieser Zähler
  auf `0` gesetzt. Gesucht wird weiter um denselben besten Satz, nur mit größeren Schritten.
- **Abbruch-Zähler (`total_iterations_without_improvement`):** Zählt erfolglose
  Iterationen seit der letzten Verbesserung. **Ein Neustart setzt ihn nicht zurück.**
  Bei `4` (`STOP_AFTER_NO_IMPROVEMENT`) endet die Suche vor einem weiteren Neustart.

- **Weiter oder Ende:** Zurück zu [Schritt 2](#2-varianten-des-lokalen-gewichtssatzes-erstellen),
  solange der Abbruch-Zähler unter `4` liegt und `ITERATIONS` nicht erreicht ist.
  Sonst endet die Suche. Der reine
  [Heuristikbenchmark in Schritt 6](#6-gefundenen-gewichtssatz-mit-standardheuristik-und-zufall-vergleichen)
  ist optional; im normalen Webablauf werden die Gewichte gespeichert und der
  gemeinsame Steuerungsvergleich wird später ausdrücklich gestartet.
- **Diagramm:** Verbesserung in Iteration 3, Neustart in 5, Abbruch in 7.
- **Aktueller Lauf:** `ITERATIONS = 2` beendet die Suche nach zwei Iterationen,
  bevor die Zählergrenzen greifen können.

```mermaid
---
config:
  flowchart:
    wrappingWidth: 220
    rankSpacing: 25
    nodeSpacing: 20
    subGraphTitleMargin:
      top: 10
      bottom: 20
---
flowchart TB
    subgraph Verbesserung["Iteration 3 liefert einen kleineren Mittelwert: 7 statt 8"]
        direction LR
        A["<b>Iteration 1</b><br/>Besten Mittelwert 8 speichern<br/>Neustart-Zähler: 0<br/>Abbruch-Zähler: 0"]
        B["<b>Iteration 2</b><br/>Kein Mittelwert unter 8<br/>Neustart-Zähler: 1<br/>Abbruch-Zähler: 1"]
        C["<b>Iteration 3</b><br/><b>Neuen Mittelwert 7 speichern</b><br/>Neustart-Zähler: 1 → 0<br/>Abbruch-Zähler: 1 → 0<br/>Schrittweite: 0.2 → 0.1"]
        A --> B --> C
    end

    subgraph Grenze["Abbruchgrenze: 4 Iterationen ohne einen Mittelwert unter 7"]
        direction LR
        D["<b>Iteration 4</b><br/>Kein Mittelwert unter 7<br/>Neustart-Zähler: 1<br/>Abbruch-Zähler: 1"]
        E["<b>Iteration 5</b><br/>Kein Mittelwert unter 7<br/><b>NEUSTART nach 2</b><br/>Neustart-Zähler: 2 → 0<br/>Abbruch-Zähler: 2 bleibt 2<br/>Schrittweite: 0.1 → 0.4"]
        F["<b>Iteration 6</b><br/>Kein Mittelwert unter 7<br/>Neustart-Zähler: 1<br/>Abbruch-Zähler: 3"]
        G["<b>Iteration 7</b><br/>Kein Mittelwert unter 7<br/><b>ABBRUCH nach 4</b><br/>Neustart-Zähler: 2<br/>Abbruch-Zähler: 4"]
        D --> E --> F --> G
    end

    Verbesserung --> Grenze
    style Verbesserung fill:transparent,stroke-width:1px
    style Grenze fill:transparent,stroke-width:2px
```

Zurückgegeben werden `best_weights` und `best_mean_global_cost`.
`optimize_iteratively().evaluations` enthält nur die erste beste Bewertung
und spätere Verbesserungen. Die Oberfläche zeigt dagegen alle geprüften Sätze.

<a id="5-gefundenen-gewichtssatz-mit-standardheuristik-und-zufall-vergleichen"></a>

#### 6. Gefundenen Gewichtssatz mit Standardheuristik und Zufall vergleichen

**Optionaler separater Benchmark:** Dieser Abschnitt beschreibt den erhaltenen
reinen Heuristikvergleich für Laufzeit-/Optimierungsversuche, nicht den normalen
Web-Abschlussvergleich. Dort werden stattdessen alle vier Steuerungen mit dem
passenden Netz auf Seeds 91–100 verglichen, erst nach dem entsprechenden Knopfdruck.

Jede dieser Steuerungen wird einmal pro Test-Seed aus
`TEST_SEEDS = [101, 102, 103, 104, 105]` simuliert:

| Bezeichnung im separaten Benchmark | Verwendete Steuerung |
| --- | --- |
| `Random` | [Zufällige Nicht-Warteaktion](#randompolicy-zufällige-vergleichssteuerung); Warten nur als Fallback. |
| `Heuristic (default)` | Die heuristische Steuerung mit dem Standardgewichtssatz `HeuristicWeights()`. |
| `Heuristic (optimized)` | Dieselbe heuristische Steuerung mit dem besten Gewichtssatz aus der Suche. |

- **Bedingungen:** Gleiches Layout und Szenario, gleiche Test-Seeds, globale
  Gewichte und feste Baseline-Referenzen. Der gefundene Gewichtssatz ändert sich nicht.
- **Ausführung:** 15 Läufe, fünf pro Steuerung. Parallel gehen sie gemeinsam
  an denselben Pool; direkt laufen sie nacheinander.
- **Auswertung:** Der Elternprozess berechnet Kosten und Mittelwerte.
  Die Tabelle zeigt je Steuerung die sieben Kennzahlmittelwerte und die
  mittlere Bewertungszahl. Diagramme zeigen einzelne Test-Seeds in Eingabereihenfolge.
- **Urteil:** Der kleinere Kostenmittelwert ist besser. Erst hier zeigt sich,
  ob `Heuristic (optimized)` die anderen übertrifft. Fünf Seeds desselben Modells
  belegen weder ein globales Optimum noch einen Vorteil in beliebigen Fabriken.

## SimulationExecution: Simulationsläufe ausführen

[SimulationExecution](sources/SpineML/SimulationExecution) lädt Modelle und
führt Läufe aus. Ein Runner erhält Policy und Seed und liefert Kennzahlen.
**Die Policy wählt Aktionen; die Simulationskomponenten führen sie aus.**
Zufall, Standardheuristik, optimierte Heuristik und RL nutzen denselben
Simulationskern. Nur die Aktionsauswahl unterscheidet sich.

### Modell laden: `FactoryLoader.py`

[`load_layout_and_scenario("example_5.py")`](sources/SpineML/SimulationExecution/FactoryLoader.py)
liefert `layout` (Fabrikaufbau) und `scenario` (Produktionsaufträge):

1. `_resolve_model_path()` findet die Python-Datei.
2. `runpy.run_path(..., run_name="spine_model")` führt ihre Konfiguration aus,
   ohne den `__main__`-Startblock auszuführen.
3. `load_layout_and_scenario()` liest `layout` und `scenario` aus dem Ergebnis
   und gibt sie als Tupel zurück.

Das Laden startet noch keinen Produktionslauf.

### Einen vollständigen Lauf ausführen: `SimulationRunner.py`

[`SimulationRunner`](sources/SpineML/SimulationExecution/SimulationRunner.py)
läuft ohne 3D-Anzeige:

1. `runner = SimulationRunner(layout, scenario)` speichert die Konfiguration.
2. `metrics = runner.run_policy(policy, seed)` startet mit einer bereits
   erstellten Policy und wartet bis zum Ende.
3. `metrics` enthält dann die [Produktionskennzahlen](#produktionskennzahlen)
   als `GlobalSimulationMetrics`.

`run_policy()` führt intern diese Schritte aus:

1. Der Seed setzt den Python-Zufallsgenerator, den Salabim-Zufall und
   den Qualitäts-Seed der Maschinen.
2. Eine neue Salabim-Umgebung, `SimulationBridge`, `SimLayout` und `SimScenario`
   werden erstellt.
3. Die Bridge fordert Entscheidungen an; Jobs, Roboter und Maschinen führen sie aus.
4. `collect_global_metrics()` sammelt deren Ergebnisse.

`SimulationRunner(layout, scenario, till=...)` begrenzt die **Simulationszeit**.
Ohne Grenze läuft die Simulation bis zum regulären Abschluss.
Unfertige Jobs beim Ende führen zum Fehler, nicht zu einem gültigen Ergebnis.

### Mehrere Läufe beauftragen: `ParallelSimulationRunner.py`

[`ParallelSimulationRunner`](sources/SpineML/SimulationExecution/ParallelSimulationRunner.py)
verteilt unabhängige vollständige Läufe auf zusätzliche Python-Prozesse.
Jeder **Worker-Prozess** bearbeitet jeweils einen Lauf; zusammen bilden sie
den **Prozesspool**. Jeder Worker erstellt seinen `SimulationRunner` einmal
und verwendet ihn weiter. Das Diagramm zeigt einen solchen Worker.

```mermaid
sequenceDiagram
    participant A as Optimierung
    participant P as Prozesspool
    participant W as Worker-Prozess

    A->>A: ParallelSimulationRunner(...) erstellen
    A->>P: run_many(): Pool vorbereiten
    A->>P: Aufträge mit submit() übergeben
    P->>W: Worker-Prozess starten
    W->>W: _initialize_simulation_worker()<br/>einmal pro Prozess

    loop Für jeden übernommenen Auftrag
        W->>W: _execute_simulation_request(request)
        W->>W: Policy erstellen
        W->>W: run_policy(policy, seed)
        W-->>P: SimulationRunResult
        P-->>A: Fertiges Ergebnis einsammeln
    end

    A->>A: Alle Ergebnisse geordnet zurückgeben
    A->>P: close(): Pool schließen
```

1. **Parallelen Runner erstellen:**
   `runner = ParallelSimulationRunner(model_file, max_workers=20)`
   legt Modell und höchstens 20 gleichzeitige Worker fest, startet aber noch keinen Pool.

2. **Policy-Factory bereitstellen:** `policy_factory(seed)` erstellt eine neue
   Policy. Beispielsweise speichert
   [`HeuristicPolicyFactory(weights)`](sources/SpineML/Control/HeuristicPolicy/HeuristicPolicyFactory.py)
   einen Gewichtssatz und erzeugt daraus die heuristische Policy.

3. **Laufaufträge zusammenstellen:**
   `SimulationRunRequest(policy_factory, seed)` beschreibt einen Lauf.
   Ein Gewichtssatz mit zwei Seeds braucht zwei Aufträge.

4. **Läufe ausführen:** `results = runner.run_many(requests)` startet beim ersten
   nicht leeren Aufruf den Pool. Jeder Worker lädt das Modell einmal.
   Je Auftrag erstellt er eine neue Policy und ruft `SimulationRunner.run_policy()` auf.

5. **Ergebnisse erhalten:** Nach allen Aufträgen liefert `run_many()` ein
   `tuple` von `SimulationRunResult` in Auftrags- statt Fertigstellungsreihenfolge.

6. **Pool schließen:** `runner.close()` wartet auf laufende Aufträge und beendet
   den Pool. Alternativ einen `with`-Block verwenden. Danach sind keine neuen Aufträge möglich.

Jedes `SimulationRunResult` enthält:

| Feld | Bedeutung |
| --- | --- |
| `metrics` | Die Produktionskennzahlen dieses Laufs als `GlobalSimulationMetrics`. |
| `elapsed_seconds` | Die verstrichene Zeit im Worker für Policy-Erstellung, Simulation und Kennzahlensammlung. Das vorherige Modellladen und der Poolstart sind darin nicht enthalten. |
| `worker_pid` | Die Betriebssystem-ID des ausführenden Prozesses, nicht die Nummer eines CPU-Kerns. |

`run_many(..., on_completed=...)` meldet nach jedem fertigen Lauf Auftragsindex
und Ergebnis an die Fortschrittsfunktion im aufrufenden Programm.

Die Factory muss zwischen Prozessen übertragbar sein. Die vorhandenen
Factory-Klassen eignen sich dafür, Lambdas und lokal definierte Funktionen nicht.

### Produktionskennzahlen weiterverwenden

Der Runner sammelt Kennzahlen, bewertet sie aber nicht:

- **Einen Lauf bewerten:**
  [`GlobalSimulationEvaluation`](#globale-bewertungszahl) berechnet aus
  den Kennzahlen eine globale Bewertungszahl.
- **Gewichtssätze vergleichen:** [`LocalHeuristicWeightOptimizer`](#optimierungsvorgang)
  beauftragt Läufe pro Satz und Seed, bildet den [Kostenmittelwert](#mittelwert-über-die-seeds)
  und steuert weitere Iterationen.
- **RL schrittweise ausführen:** [`SpineRLEnv`](#rlpolicy-erste-rl-umgebung)
  steuert den Lauf selbst und wartet an Auswahlpunkten auf `step()`.
  Sie nutzt denselben Modelllader und `collect_global_metrics()`, für diese
  schrittweisen Episoden aber weder `run_policy()` noch `run_many()`.

### Parallele Optimierung mit mehreren CPU-Prozessen

Die parallele Gewichtssuche verwendet die eingestellte Workerzahl.
`MAX_WORKERS` aus [web_app.py](sources/apps/web_app.py)
ist deren Obergrenze: die Zahl logischer Prozessoren, höchstens 20 gleichzeitige Worker.

Dabei sind [Hintergrundthread](#modell-und-hintergrundlauf-vorbereiten)
und Poolprozesse getrennt:

- **Hintergrundthread:** Koordiniert im Oberflächenprozess Baseline und Suche;
  der separate reine Heuristikbenchmark ist optional.
- **Worker-Prozesse:** Führen die einzelnen Produktionsläufe aus.

**Beispiel:** 53 Gewichtssätze mit zwei Seeds ergeben `53 × 2 = 106` Aufträge.
Bei 20 Workern laufen höchstens 20 gleichzeitig. Freie Worker übernehmen weitere Aufträge.

Der Pool bleibt für Baseline und Suche sowie gegebenenfalls den optionalen
Heuristikbenchmark erhalten. Im normalen Webablauf wird er nach der Suche
geschlossen; der später gestartete gemeinsame Steuerungsvergleich verwaltet
eigene begrenzte Worker. Die Phasen warten aufeinander; ebenso jede Iteration
auf die vorherige Auswertung.
20 Worker sind daher nicht ständig beschäftigt: Die Baseline hat nur zwei
Aufträge, und am Stapelende können weniger als 20 übrig sein.

Der verwendete Intel Core i7-13700H hat 14 physische Kerne und 20 logische
Prozessoren. Windows verteilt die Prozesse darauf; Worker sind keinem
bestimmten logischen Prozessor fest zugeordnet.

Parallelisierung soll die **Gesamtzeit vieler Läufe** verkürzen.
Ein einzelner Lauf kann unter Last sogar länger dauern.
Simulierte Produktionszeit wird in Stunden gemessen, reale Rechenzeit in Sekunden.

<a id="rechenzeit-eines-simulationslaufs-messen"></a>

#### Laufstapel mit verschiedenen Workerzahlen messen

**Historischer Messablauf:** Das folgende Werkzeug wurde bei der Bereinigung
archiviert und gehört nicht mehr zum normalen Projektbetrieb. Die Erklärung,
der damalige Befehl und die Messdiagramme bleiben als Dokumentation erhalten.
Die laufende Optimierung verwendet weiterhin den beschriebenen Prozesspool.

[measure_simulation_runtime.py](https://github.com/ghackenberg/SpineML/blob/fc63fdd082f0c33c85a81920b80190749a2292ea/sources/tools/measure_simulation_runtime.py)
misst denselben Stapel vollständiger Example-5-Läufe mit verschiedenen
Workerzahlen. Es verwendet Standardgewichte, keine Gewichtssuche.

```console
.\.venv\Scripts\python.exe sources/tools/measure_simulation_runtime.py --seeds 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 --workers 1 14 20 --output simulation_times.json
```

Der Befehl prüft dieselben 20 Seed-Läufe mit einem, dann 14, dann 20 Poolprozessen.

- **Gesamtzeit:** Einschließlich Poolstart, Modellladen, Läufen und Poolende.
  Auch `--workers 1` nutzt einen Poolprozess, nicht den direkten Runner.
- **Wiederholungen:** `--repeats 2` verdoppelt die Seedliste innerhalb jedes
  Stapels, nicht die Zahl unabhängiger Gesamtzeitmessungen.
- **Prüfung:** Alle Kennzahlen je Auftrag müssen exakt zur Referenz passen:
  ein Poolprozess, falls angefordert, sonst die erste angeforderte Workerzahl.
- **Bericht:** `--output` speichert Zeiten, Kennzahlen und Prozesse als JSON.
  `--profile` untersucht zusätzlich den Zeitverbrauch eines direkten Laufs.
  Dieser zählt nicht zur Stapelzeit.

<a id="gemessener-vergleich-für-example-5"></a>

#### Gemessener Vergleich für Example 5: 20 Läufe

Frühere Messung auf diesem Rechner mit Seeds `1` bis `20` und Standardgewichtssatz:

| Poolprozesse | Gesamtzeit inklusive Poolstart und -ende | Beschleunigung gegenüber einem Poolprozess |
| --- | ---: | ---: |
| `1` | `211.6 s` | `1.00×` |
| `14` | `42.4 s` | `4.99×` |
| `20` | `39.2 s` | `5.40×` |

Damals wurden die Kennzahlen je Seed auf Gleichheit geprüft.
Der Rohbericht liegt nicht im Repository. Dies ist keine neue Messung des aktuellen Codes.

**Die `39.2 s` betreffen nur diesen Stapel von 20 Läufen, nicht die
vollständige Optimierung.**

<a id="vollständige-optimierung-vorher-und-jetzt-vergleichen"></a>

#### Vollständige Optimierung: vorher und jetzt vergleichen

**Historisches Vergleichswerkzeug:** Der folgende Befehl beschreibt den früheren
Messaufbau. Das Skript ist archiviert; die gemessenen Ergebnisse darunter bleiben
als frühere Beobachtungen erhalten und sind keine neue Messung des heutigen Codes.

[compare_optimization_runtime.py](https://github.com/ghackenberg/SpineML/blob/fc63fdd082f0c33c85a81920b80190749a2292ea/sources/tools/compare_optimization_runtime.py)
führt die gesamte Optimierung sequenziell und parallel aus, nacheinander
in frischen Python-Programmen. Standardmäßig beginnt der sequenzielle Lauf.

```console
.\.venv\Scripts\python.exe sources/tools/compare_optimization_runtime.py
```

Beide übernehmen Modell und Parameter der App: Baseline, alle Suchiterationen
und Testvergleich der drei Steuerungen.

- **Sequenziell:** Der direkte Runner führt einen Lauf nach dem anderen aus.
- **Parallel:** Der Prozesspool bearbeitet unabhängige Läufe gleichzeitig.
- **Prüfung:** Konfiguration, Quellstand, Produktions-/Optimierungsergebnisse
  und Laufanzahl müssen übereinstimmen. Nur dann wird der Zeitvorteil berechnet.
- **Zeit:** Vom Start des Hintergrundlaufs bis zum geschlossenen Pool.
  Vorheriger Programmstart und Importe sowie spätere Berichterstellung und
  JSON-Ausgabe zählen nicht mit.
- **Bericht:** `optimization_timing_comparison.json` enthält beide Ablaufberichte
  und den Vergleich. Fertige Teilberichte bleiben bei späteren Fehlern erhalten.

Beim Vergleich von Ausführungsarten dieselben Einstellungen und denselben
optionalen Benchmark verwenden. Die Historie zeigt Phasen- und Gesamtzeiten;
der JSON-Download enthält die Berichte. Ein Lauf mit reinem Heuristikbenchmark
ist nicht dieselbe Arbeitslast wie der normale Weblauf ohne diesen Zusatz.

Während der Messung keine anderen Simulationen oder Optimierungen starten.
`--order parallel-first` kehrt die CLI-Reihenfolge um.

<a id="gemessene-gesamtzeit-der-vollständigen-optimierung"></a>

#### Gemeldete Gesamtzeit der vollständigen Optimierung

Für `example_5.py` wurden in einem **früheren Webablauf mit automatischem
reinem Heuristikbenchmark** diese Gesamtzeiten gemeldet, einschließlich
Baseline, Suche, Testvergleich und Poolende. Sie sind keine Laufzeitmessung
des heutigen gemeinsamen Vierervergleichs:

| Ausführungsart | Gesamtzeit | Ungefähr in Minuten |
| --- | ---: | ---: |
| `Sequential (previous execution)` – ohne Prozesspool | `4291.7 s` | `71.5 min` |
| `Parallel (process pool)` – bis zu 20 Prozesse | `1399.5 s` | `23.3 min` |

`4291.7 / 1399.5 ≈ 3.07`: Parallel dauerte dieser Vergleich ungefähr ein Drittel so lange.

Ohne exportierte Rohberichte ließ sich nachträglich nicht prüfen, ob Aufgaben
und Ergebnisse identisch waren. Der obige Vergleichsbefehl dokumentiert und
prüft neue Läufe.

**Frühere Einzelmessungen garantieren keine Beschleunigung.** Modell, Umfang
und Rechnerlast beeinflussen die Zeit. Der Vorteil des 20-Läufe-Stapels gilt
nicht automatisch für die vollständige Optimierung.

<a id="rlcontrol-erste-rl-umgebung"></a>
<a id="rlpolicy-erste-rl-umgebung"></a>

## RLPolicy: neuronale Kandidatenauswahl und Training

Dieser Bereich enthält ausschließlich den
**[Monte-Carlo-Trainingspfad mit REINFORCE](#was-lernt-reinforce)**.
Tianshous Lernalgorithmus trainiert den Actor direkt aus vollständigen
Salabim-Episoden; die Fabrik wird weiterhin in Salabim simuliert.

Die Monte-Carlo-Steuerung nutzt die Simulationsanbindung aus `Shared` für Beobachtungen, Aktionskandidaten und Produktionsziele. Die Simulation, der ActionGenerator sowie Heuristik und
Zufallspolicy bleiben unverändert. Alte Netzstände vor der aktuellen
Schema-6-Kodierung müssen neu trainiert werden.

### Zuständigkeiten

| Datei oder Bibliothek | Aufgabe |
| --- | --- |
| [MonteCarloPolicy.py](sources/SpineML/Control/RLPolicy/MonteCarlo/MonteCarloPolicy.py) | Eigener Actor für die Dict-Beobachtung, Kandidaten und Aktionsmaske. |
| [MonteCarloModel.py](sources/SpineML/Control/RLPolicy/MonteCarlo/MonteCarloModel.py) | Enthält den Ablauf in `learn(total_episodes)`: Training vorbereiten, Episoden sammeln und lernen lassen, Abschlusskennzahlen zählen, Prozesse schließen. Lädt und speichert außerdem die Netzgewichte. |
| [ReinforceTrainingComponents.py](sources/SpineML/Control/RLPolicy/MonteCarlo/ReinforceTrainingComponents.py) | Erstellt Lernalgorithmus, Simulationsprozesse, Episodensammler und Tianshou-Trainer. Prüft, dass nur vollständige Episoden zum Lernen verwendet werden. |
| [train_monte_carlo.py](sources/apps/_internal/training/train_monte_carlo.py) | Liest die Trainingsparameter und bereitet Fabrikmodell und globale Bewertung vor. |
| [monte_carlo_training.py](sources/apps/_internal/training/monte_carlo_training.py) | Bereitet das Modell vor, startet `learn()` und speichert den fertigen Netzstand. |
| [monte_carlo_reports.py](sources/apps/_internal/training/monte_carlo_reports.py) | Schreibt das zum Laden benötigte Manifest und den Abschlussbericht. |
| [Shared](sources/SpineML/Control/RLPolicy/Shared) | Gemeinsame Kandidatenauswahl, Beobachtungsencoder, Reward, Gymnasium-Umgebung und Einsatz trainierter Netze. |
| [Tianshou `Reinforce`](https://tianshou.org/en/stable/03_api/algorithm/modelfree/reinforce.html) und [`OnPolicyTrainer`](https://tianshou.org/en/stable/03_api/trainer.html) | Fertige Return-Berechnung, Policy-Gradient-Lernregel und Trainingssteuerung. |

### Was lernt REINFORCE?

REINFORCE ist **modellfreier Monte-Carlo-Policy-Gradient** und lernt
**on-policy**: Der Actor lernt direkt die Auswahlwahrscheinlichkeiten der
Aktionen aus vollständigen neuen Episoden. Eine Episode ist ein Simulationslauf
bis zum regulären Ende oder einem Sicherheitslimit.

Das ist **keine Monte-Carlo-Q-Control** mit Q-Schätzung, Policy Evaluation,
Policy Improvement und Epsilon-Greedy. Es gibt keinen Critic, keine Q-Targets
und kein erneutes Lernen aus alten Replay-Episoden.

Die folgenden Standarddarstellungen verwenden `gamma=1.0`, wie auch das
gespeicherte Modell MC201. Für getrennte Entwicklungsversuche ist Gamma nun
über `--gamma` einstellbar. Der [kontrollierte Gamma-Vergleich](#historische-trainingsversuche)
beschreibt identische Startgewichte, getrennte Entwicklungs-Seeds und die
Prüfung beider Auswahlmodi. Ein kurzer Vorversuch ist kein Nachweis besserer Endqualität.

Für einen getrennten Versuch mit `gamma=1` gibt es außerdem eine optionale
[Return-Lernbaseline](#historische-trainingsversuche). Sie vergleicht den
Return mit dem Mittelwert früherer Trainingsepisoden; sie ändert weder die
Produktionsbelohnung noch die Heuristik-Zeitreferenzen. Standard und MC201
verwenden weiterhin `--baseline-mode none`.

Ein weiterer, standardmäßig ausgeschalteter Versuch ist der
[Reward-Abzug bei freiwilligem Warten](#historische-trainingsversuche):
`--voluntary-wait-penalty` bestraft eine gewählte Warteaktion nur, wenn
zugleich ein gültiger Nicht-Warten-Kandidat angeboten wird. Warten bleibt
erlaubt. Im [progressiven Modus](#historische-trainingsversuche)
steigt der Abzug bei wiederholtem freiwilligem Warten desselben Objekts
bis zu einer Obergrenze. Dieser Abzug ändert den Trainingsreward, nicht die globalen Kosten.

```mermaid
flowchart TD
    A["Aktueller Actor wählt gültige Kandidaten"]
    B["Salabim: vollständige neue Episoden sammeln"]
    C["Tianshou: beobachtete Returns berechnen, gamma = 1"]
    D["Tianshou: Actor mit Policy-Gradient und Adam anpassen"]
    E["Aktuelle Datengruppe verwerfen"]
    A --> B --> C --> D --> E --> A
```

### Trainingsablauf als Pseudocode

Der Pseudocode beschreibt den Ablauf von
[`MonteCarloModel.learn(total_episodes)`](sources/SpineML/Control/RLPolicy/MonteCarlo/MonteCarloModel.py)
und dem [Tianshou-Trainer](sources/SpineML/Control/RLPolicy/MonteCarlo/ReinforceTrainingComponents.py).
Die Zahlen sind ein Beispiel mit vier Simulationsprozessen. Sie lassen sich
über die angegebenen [Trainingsparameter](#training-starten) ändern.
**Das Gesamtbudget bestimmt die Anzahl aller Episoden. Die Episoden pro
Lernphase bestimmen, nach wie vielen neuen Episoden der Actor trainiert wird.**

```text
Gesamtbudget = 100 Episoden         # --episodes
Episoden_pro_Lernphase = 4          # --episodes-per-update
Worker = 4                         # --workers
Minibatchgröße = 64                 # --batch-size
Lernrate = 0.0001                   # --learning-rate
gamma = 1                         # --gamma; Standard ohne zeitliche Abwertung
Gesammelte_Episoden = 0

Actor-Netz mit zufälligen Parametern erstellen
Adam einmal mit der vorgegebenen Lernrate erstellen
Sammelpuffer und Worker-Prozesse einmal erstellen

SOLANGE Gesammelte_Episoden < Gesamtbudget:

    Verbleibende_Episoden = Gesamtbudget − Gesammelte_Episoden
    Anzahl_dieser_Gruppe =
        Minimum(Episoden_pro_Lernphase, Verbleibende_Episoden)

    Actor-Parameter während der folgenden Sammlung unverändert lassen

    FÜHRE Anzahl_dieser_Gruppe Episoden AUS,
    mit höchstens Worker Simulationen gleichzeitig:

        Simulation mit einem Trainings-Seed starten
        Erste Beobachtung erhalten

        SOLANGE die Episode nicht beendet ist:

            Aktionskandidaten aus der Beobachtung lesen

            Actor berechnet einen Logit pro Kandidat
            Leere Kandidatenplätze maskieren
            Logits in Auswahlwahrscheinlichkeiten umrechnen

            Eine Aktion zufällig gemäß diesen Wahrscheinlichkeiten ziehen
            NICHT automatisch die höchste Wahrscheinlichkeit wählen

            Neue_Beobachtung, Belohnung, Episodenende =
                Simulation führt die Aktion aus

            Im Sammelpuffer speichern:
                bisherige Beobachtung mit Kandidaten und Masken
                gewählte Aktion
                erhaltene Belohnung
                Episodenende-Markierung

            Beobachtung = Neue_Beobachtung

        Gesammelte_Episoden += 1

    Prüfen, dass alle Episoden dieser Gruppe vollständig gespeichert sind
    Bei fehlenden Episodenteilen: Fehler melden, NICHT trainieren

    FÜR jede Episode dieser Gruppe:

        Return G für jede gespeicherte Entscheidung berechnen
        Bei uns: G = Endbelohnung dieser Episode,
                 weil gamma = 1 und Zwischenbelohnungen = 0 sind

        Return der jeweiligen gespeicherten Entscheidung zuordnen

    Gesammelte Entscheidungen mischen und anhand der Minibatchgröße aufteilen
    Einen letzten Rest gegebenenfalls dem vorherigen Minibatch zuordnen

    FÜR jeden Minibatch, mit genau einem Durchlauf über die Daten:

        Actor mit den gespeicherten Beobachtungen erneut auswerten
        Wahrscheinlichkeit der damals gewählten Aktionen bestimmen

        Loss = −Mittelwert(G × log(Wahrscheinlichkeit der gewählten Aktion))

        Gradienten des Loss berechnen
        Adam passt die Actor-Gewichte und Bias-Werte an

    Sammelpuffer logisch leeren; erreichte Kapazität für die nächste Sammlung behalten

Worker-Prozesse schließen
Trainiertes Actor-Netz speichern
```

Mit diesen Werten wird nach den Episoden **1–4** gelernt, danach nach **5–8**
und so weiter bis **97–100**. Das sind 25 Lernphasen, nicht erst eine Lernphase
nach allen 100 Episoden. Jede Lernphase kann mehrere Adam-Schritte enthalten,
weil jeder Minibatch eine Parameteranpassung auslöst.

Der Actor liegt im Hauptprozess; die Worker führen die Simulationen aus.
Die [RL-Umgebung](#reward-und-episodenende) übernimmt Einzelkandidaten automatisch
und meldet dem Netz nur Entscheidungen mit mehreren Kandidaten. Eine Episode
endet regulär oder durch ein Sicherheitslimit. Ihre Endbelohnung ist **nicht**
die unmittelbare Belohnung jeder vorherigen Aktion, sondern deren später
berechneter Return.

Im Training gibt es keine zusätzliche Epsilon-Greedy-Regel: Es wird aus den
Actor-Wahrscheinlichkeiten gezogen. Erst bei der
[späteren Auswertung](#auf-getrennten-test-seeds-vergleichen) wird standardmäßig
die Aktion mit der höchsten Wahrscheinlichkeit gewählt. Unser
`GrowingVectorReplayBuffer` erweitert Tianshous Puffer bei Bedarf und enthält
nur die aktuelle Datengruppe, keine alten Trainingsgruppen zum späteren Wiederverwenden.

### Kandidaten, Beobachtung und Aktionsmaske

**Das Netz wählt aus einer Liste. Die Policy sammelt diese Auswahlen, bevor
die Simulation sie ausführt.** Das Netz erfindet dabei keine neuen Aktionen.

Die Policy ist hier die Steuerung. Der Trainer verbindet das Netz mit der
Trainingsumgebung. Die Bridge gibt die gewählten Aktionen an die Simulation
weiter. Ein **Snapshot** ist eine gemeinsame Momentaufnahme der Daten, die
die Fabrik gerade bereitstellt.

1. **Der Index bezeichnet nur einen Listenplatz.**

   Aktuelle Kandidaten:

   ```text
   0: Job A abholen
   1: Warten
   ```

   Das Netz liefert `0`; der Trainer ruft `step(0)` auf. Bei einer späteren
   Anfrage kann auf Platz `0` beispielsweise „Job B ablegen“ stehen.

2. **Gibt es für ein Objekt nur einen Kandidaten, braucht man keine Auswahl.**

   Die [`RLSimulationPolicy`](sources/SpineML/Control/RLPolicy/Shared/RLSimulationPolicy.py)
   übernimmt diese einzige Aktion automatisch, ohne das Netz zu fragen.

3. **Warten mehrere Objekte, können mehrere Auswahlen nötig sein.**

   Beispielsweise warten zwei Roboter:

   ```text
   Auswahl für Roboter A → step(0) → Aktion für A vormerken
   Auswahl für Roboter B → step(1) → Aktion für B vormerken
   Alle Auswahlen fertig → Aktionen an die Bridge zurückgeben
   Bridge stellt jedem Objekt seine Aktion zu → Simulation läuft weiter
   ```

**Wichtig:** Ein `step()` kann bei uns zunächst nur die nächste Auswahl für
denselben Snapshot zurückgeben. Die zuvor gewählte Aktion ist dann vorgemerkt,
aber noch nicht ausgeführt.

**Schutz vor den untersuchten Pufferblockaden:** Der gemeinsame Generator
bietet einem Roboter eine Aufnahme nur an, wenn er den Job im aktuellen
Zustand anschließend regulär ablegen könnte. Bereits zugesagte Lieferungen
belegen außerdem einen freien Zielplatz, auch solange der Roboter noch
unterwegs ist. Das gilt für Monte Carlo, Heuristik und Zufallssteuerung.
Es verhindert nicht jede denkbare Blockade; die Regeln und ihre Grenzen
stehen unter [Pufferabsicherung](#pufferabsicherung-und-pilot).

Für die Auswahl braucht das Netz Zahlen. Der
[Encoder](sources/SpineML/Control/RLPolicy/Shared/RLObservationEncoder.py) ist
der Programmteil, der die bereitgestellten Daten in Zahlen umrechnet.
**Kodierung** bedeutet hier genau diese Umrechnung.

Die Regeln dafür stehen in einer gemeinsamen
[Feldbeschreibung](sources/SpineML/Control/RLPolicy/Shared/ObservationSchema.py).
Der Encoder berechnet keine zusätzlichen Dringlichkeitswerte, Entfernungen
oder Produktionsquoten. Er bewertet auch keine Aktion.

Ein **Dictionary** speichert benannte Werte, zum Beispiel `{"released": True}`.
Eine **ID** ist die Kennung eines bestimmten Objekts, zum Beispiel
`"Main robot"`. Der **Payload** enthält die Angaben zu einer Aktion:
Beim Abholen steht dort etwa, welcher Job aus welchem Store geholt werden soll.
Ein Store ist ein Lager oder Puffer.

Das Netz für die Aktionsauswahl heißt bei uns **Actor**. Es bekommt ein
`observation`-Dictionary mit drei Gruppen:

| Gruppe | Was steht darin? |
| --- | --- |
| `context` | Angaben zur aktuellen Auswahl: Zeit, ID des gerade betrachteten Objekts (`current_object_id`) und die IDs der Objekte, die den Snapshot ausgelöst haben. |
| `entities` | Tabellen mit Objektzuständen, Stores, Konfigurationen, Rest-Routen und bereits vorgemerkten Aktionen. Die ID aus `context` führt zur passenden Objektzeile. |
| `candidates` | Die angebotenen Aktionen. Jede hat einen Aktionstyp (`action_type`) und ihren Payload. Eine Maske zeigt, welche Plätze wirklich belegt sind. |

Eine **Maske** ist hier eine Folge von `0` und `1`: `1` bedeutet „dieser Platz
ist belegt“, `0` bedeutet „dieser Platz ist nur zum Auffüllen da“.
Die Heuristik liest die bereitgestellten Angaben direkt aus Dictionaries.
Das Netz erhält sie als Zahlen. Es erhält keine laufenden Salabim-Objekte und
keine unverarbeiteten Textwerte.

#### Vom DecisionRequest zur numerischen Netzeingabe

**Der Encoder rechnet nach festen Regeln um. Er lernt dabei nichts.** Erst
danach verarbeitet der Actor die Zahlen mit seinen trainierbaren Netzschichten.

Die Anfrage an den Encoder heißt im Code `DecisionRequest`. Sie enthält:

- `observation`: den Snapshot und die ID des Objekts, das eine Aktion braucht,
  zum Beispiel `"Main robot"`.
- `candidates`: die aktuell angebotenen Aktionen mit Aktionstyp und Payload.
  Eine Aktion kann „Job A abholen“ sein, eine andere „Warten“.
- `selected_actions`: die schon für **denselben Snapshot** gewählten Aktionen
  anderer Objekte. Das ist nicht die gesamte Aktionsgeschichte der Episode.

Im Training sendet die Simulation diese Anfrage an `SpineRLEnv`, unsere
Trainingsumgebung. Deren Methode `_next_transition()` ruft
`self.encoder.encode(value)` auf. `value` ist dabei die Anfrage mit den
ursprünglichen Daten. Es ist noch kein Zahlenarray.

Ein **Array** ist ein Speicher für Zahlen. Ein 1D-Vektor ist hier eine Reihe
von Zahlen. Eine 2D-Matrix hat Zeilen und Spalten wie eine Tabelle.
Die Python-Bibliothek NumPy stellt diese Arrays bereit. `np.float32` ist ihr
Zahlenformat mit 32 Bit; es hat eine begrenzte Genauigkeit.

Die folgenden Aufrufe zeigen, wie aus der Anfrage die Zahlen entstehen:

```text
RLObservationEncoder.encode(request)
└─ _encode(request, allow_empty_candidates=False)
   ├─ _source_rows(request)
   │  └─ (snapshot, rows): Daten prüfen und den Tabellen zuordnen
   ├─ empty_observation(): Nullarrays und Zeilenmasken vorbereiten
   ├─ FieldEncoder.encode(CONTEXT_FIELDS, context)
   ├─ für jeden Datensatz jeder Entitätstabelle:
   │  └─ FieldEncoder.encode(Tabellenschema, Datensatz)
   └─ für jeden Kandidaten in seiner Angebotsreihenfolge:
      └─ FieldEncoder.encode(ACTION_FIELDS, Kandidat)

FieldEncoder.encode(schema, value)
├─ width(schema): benötigte Zahlenspalten bestimmen
├─ np.zeros(..., dtype=np.float32): einen 1D-Vektor mit Nullen anlegen
└─ _write(...): Felder und Unterfelder in diesen Vektor schreiben
```

`_source_rows()` teilt die Daten auf: Objektzustände kommen nach `objects`,
Stores nach `stores`, Konfigurationen in ihre eigenen Tabellen und die
Rest-Routen aller Jobs nach `routes`. Die vorgemerkten Aktionen stehen unter
`selected_actions`.

Derselbe Store kann in mehreren Objektbeschreibungen vorkommen. Seine ID
sorgt dafür, dass er trotzdem nur eine Zeile in der Store-Tabelle bekommt.
Widersprechen sich zwei Beschreibungen desselben Stores, meldet der Encoder
einen Fehler.

Das Ergebnis ist weiterhin ein **Dictionary mit getrennten Arrays**.
Es wird nicht alles zu einem einzigen langen Vektor zusammengeklebt:
`context` ist ein 1D-Vektor. Die Entitätstabellen und die Kandidatentabelle
sind 2D-Matrizen. Ihre Masken sind eigene 1D-Vektoren.

Ein Snapshot kann auch nur den Zustand zeigen, ohne eine neue Aktion
anzufordern. Dafür gibt es `encode_snapshot(snapshot)`. Es verwendet denselben
Aufbau, erlaubt aber `current_object_id=None` und eine leere Kandidatenliste.
Die Kandidatenmaske enthält dann nur Nullen. Aus dieser Eingabe darf keine
neue Aktion gewählt werden.

| Baustein | Aufgabe |
| --- | --- |
| `ObservationSchema.py` | Beschreibt die Felder und ihre Umrechnung: Zahlen, Wahrheitswerte, Kategorien, IDs und erlaubte fehlende Werte. |
| `RLObservationEncoder` | Prüft die Anfrage, ordnet die Daten den Tabellen zu und lässt Kontext, Tabellenzeilen und Kandidaten kodieren. |
| `FieldEncoder` | Rechnet die einzelnen Felder in Zahlen um. `_write()` bearbeitet auch Unterfelder. |
| Gymnasium-`spaces` | Beschreiben die fertige Eingabe: ihre Form, ihren Datentyp und den erlaubten Zahlenbereich. Sie rechnen die Daten nicht selbst um. |
| `network_schema` | Beschreibt, welche Maske zu welcher Tabelle gehört und welche ID-Spalten zusammenpassen. Aktuelle Zustandswerte stehen nicht darin. |

#### Gemeinsame Feldbeschreibung statt ausgewählter Merkmale

Ein **Schema** ist hier ein Bauplan für die Daten. Es sagt zum Beispiel:
„`released` ist ein Wahrheitswert“ oder „`selected_machine_id` verweist auf
eine Maschine“. Dieser Bauplan steht in `ObservationSchema.py`.

Aus ihm entstehen die Reihenfolge der Zahlenspalten, das Eingabeformat und
die ID-Verbindungen für den Actor. Es gibt also nicht für jede Tabelle eine
andere, von Hand geschriebene Umrechnung.

Die Feldbeschreibung besteht aus normalen Python-Dictionaries:

```python
# Ausschnitt aus der Feldbeschreibung, nicht das vollständige Job-Schema.
JOB_FIELDS = {
    "released": bool,
    "queue_priority": float,
    "selected_machine_id": {
        "value": {"id_from": "machines"},
        "allow_none": True,
    },
    "general_state": ("intact", "defect", "scrap"),
}
```

`bool` bedeutet Wahrheitswert: `True` oder `False`. `float` bezeichnet hier
ein Zahlenfeld. Das Tupel bei `general_state` nennt die erlaubten Kategorien:
`"intact"`, `"defect"` oder `"scrap"`. `id_from` nennt das passende
ID-Verzeichnis. Die Hülle aus `value` und `allow_none` erlaubt in diesem
Beispiel auch „noch keine Maschine gewählt“, also `None`.

Für größere Daten gibt es weitere Beschreibungen:

- Ein verschachteltes Dictionary beschreibt Unterfelder.
- `items` beschreibt die Einträge einer Liste.
- `keys_from` und `values` beschreiben ein Dictionary mit IDs als Schlüsseln,
  etwa die Restlebensdauer je Werkzeug.
- `members_from` beschreibt eine ungeordnete Auswahl von IDs, etwa die
  Objekte, die einen Snapshot ausgelöst haben.

Bei den drei Sammlungsarten nennt `max_length` den Schlüssel für die
Kapazität. **Kapazität** heißt: so viele Plätze werden vorbereitet.
Die tatsächlichen Größen stehen gemeinsam in `capacities`. Der
`FieldEncoder` braucht dafür keine zweite Liste nach ID-Verzeichnissen.

`allow_none` erlaubt einen ausdrücklich gesetzten Wert `None`.
`allow_missing` erlaubt, dass das Feld fehlt. Das ist nicht dasselbe.
Die Zahlenbeispiele dazu stehen weiter unten.

Beim Speichern muss die Beschreibung als JSON darstellbar sein. Deshalb
werden `float` und `bool` als Textnamen gespeichert und Tupel als Listen.
Die übrige Dictionary-Struktur bleibt erhalten. Beim Laden werden Felder,
Datentypen und Reihenfolge mit der erwarteten Beschreibung verglichen.
Die frühere Beschreibung mit `{"kind": ...}` sowie Funktionen wie `record()`
oder `enum()` wird nicht mehr als aktuelles Format akzeptiert.
Diese andere Schreibweise der Beschreibung allein ändert weder die
Zahlenkodierung noch den Netzaufbau.

`observation_schema()` beschreibt nur die drei Eingabegruppen `context`,
`entities` und `candidates` mit ihren Masken. Die Felder einer Tabelle gelten
für jede ihrer Zeilen. Erklärtexte und Prüfregeln sind keine zusätzlichen
Eingabewerte für das Netz.

Der Encoder ignoriert keine unbekannten Felder. Er meldet das betreffende
Feld, zum Beispiel `objects[...].selected_machine_id`. Neue Observer-Felder
müssen deshalb zuerst in der zentralen Beschreibung ergänzt werden.
Auch unbekannte IDs oder zu kleine Kapazitäten führen zu einem Fehler.
Es werden keine Daten still abgeschnitten.

Das Schema beschreibt die bereitgestellten Daten. Es wählt nicht einige
wenige Dispatching-Merkmale aus, also selbst zusammengestellte Kriterien
für die nächste Aktion. Trotzdem müssen die Feldnamen und Datentypen im
Schema gepflegt werden. Neue Daten werden nicht automatisch übernommen.

#### Entitäten, aktuelles Objekt und Aktionen

**Entitäten** sind hier die Dinge und Datensätze, die das Netz betrachtet.
Unter `entities` stehen getrennte Tabellen für laufende Objekte, Stores und
Rest-Routen. Dazu kommen die Konfigurationen von Produkten, Werkzeugen,
Operationen, Maschinen, Korridoren, Layouts, Aufträgen und Szenarien.

Eine Angabe behält dabei ihre Bedeutung. Die Liste der erlaubten Werkzeuge
einer Maschine bleibt diese Liste. Sie wird nicht durch das gerade montierte
Werkzeug ersetzt. Ebenso sind Produktzustand und Qualität getrennt:
Ein poliertes Teil kann gleichzeitig defekt sein.

Jobs und ihre Zusammenfassungen enthalten die tatsächlichen Zähler aus dem
Job: `defect_count`, `rework_count` und `scrap_count` für Defekte, Nacharbeit
und Ausschuss. Die beiden Restanzahlen stehen dagegen **nur an einer Route**:

- `remaining_operation_count`: so viele Operationen enthält diese Rest-Route.
- `remaining_machine_count`: so viele Maschineneinsätze enthält diese Folge.
  Zwei Operationen auf derselben Maschine zählen als zwei Einsätze, nicht als
  eine unterschiedliche Maschine.

Eine Rest-Route ist ein möglicher weiterer Weg des Jobs durch Operationen
und Maschinen. Unterschiedliche Wege behalten ihre eigenen Anzahlen.
Hat eine Route zwei Operationen und eine andere vier, werden beide Werte
getrennt gespeichert. Die Kapazität der jeweiligen Fabrik muss diese Folgen
aufnehmen können. Es gibt dafür keinen zusätzlichen gemeinsamen Restwert
am Job, am Roboter, an der Maschine oder in einer Jobzusammenfassung.

Der ActionGenerator bereitet die Wege vor der Auswahl auf. Sie stehen im
Snapshot unter `remaining_routes_by_job_id`. Der Encoder übernimmt sie in
`entities["routes"]`, jeweils mit Job-ID, Operationsfolge, Maschinenfolge
und den beiden Restanzahlen. Er sucht keinen besten Weg aus.

**Jede Route steht dort einmal je aktueller Netzeingabe.** Das bedeutet nicht,
dass alle Routen nur am Simulationsanfang berechnet werden. Für einen neuen
Snapshot wird der aktuelle Zustand erneut aufbereitet. Die vollständigen
Folgen werden nicht zusätzlich in jede Jobzusammenfassung oder Storezeile
kopiert.

Für die Routen gelten außerdem diese Regeln:

- Die Routensuche und die Erzeugung von Ablageaktionen teilen sich ihre
  Ergebnisse innerhalb desselben Snapshots. Die Prüfungen auf Kapazität und
  Verfügbarkeit bleiben dabei erhalten.
- Eine laufende Bearbeitung gehört bis zu ihrem tatsächlichen Abschluss
  noch zur verbleibenden Folge. Eine schon gewählte nächste Operation oder
  Maschine wird berücksichtigt.
- Ein Weg muss zu Layout, Maschinentyp und Werkzeug passen. Das sagt noch
  nicht, dass die Maschinen und Puffer gerade frei sind. Ob eine konkrete
  Aktion jetzt möglich ist, prüft weiterhin der ActionGenerator.
- Die normale Suche betrachtet endliche Folgen, in denen sich ein
  Produktzustand nicht wiederholt. Eine ausdrücklich gewählte Nacharbeit
  wird getrennt aufgebaut: Ausgangspunkt ist das Eingangsprodukt der
  Operation, bei der der Defekt entstanden ist.

Diese Daten liegen schon vor der Policy-Auswahl bereit. Sie werden nicht
erst von der Heuristik berechnet. Deren bisherige Bewertungsformeln lesen
die beiden Restanzahlen nicht. Ihre Gewichte und Formeln werden durch diese
Bereitstellung der Daten nicht geändert.

Listen und Unterfelder bleiben nach ihrem Schema zugeordnet. Wiederholte
Storebeschreibungen verweisen über dieselbe Store-ID auf dieselbe
Storezeile. Vorgemerkte Aktionen behalten ihr Zielobjekt und ihren Payload.

`context` enthält keine zweite, von Hand zusammengestellte Kopie des
aktuellen Jobs oder Roboters. Stattdessen verweist `current_object_id` auf
die passende Zeile in `objects`.

Auch ein Kandidat enthält nur seine tatsächlich gelieferten Payload-Felder.
Ein fehlendes Feld ist nicht dasselbe wie `None` und nicht dasselbe wie eine
noch am Job gespeicherte Route. Die Konfiguration zeigt grundsätzlich
vorhandene Möglichkeiten. Sie ersetzt nicht die Prüfung, welche Aktionen
im aktuellen Zustand tatsächlich möglich sind.

#### Zahlen, fehlende Werte und Masken

Jedes Feld beginnt mit zwei Kennzeichnungen:

- **`present`**: Ist das Feld vorhanden?
- **`known`**: Hat es einen Wert, der nicht `None` ist?

Danach folgen die Zahlen für den Feldinhalt. Das gilt auch für ein ganzes
Dictionary oder eine Liste mit Unterfeldern. Eine Hülle mit `allow_none`
oder `allow_missing` fügt keine weiteren Kennzeichnungen hinzu. Sie erlaubt
nur den jeweiligen Sonderfall.

Ein einzelnes Zahlenfeld hat diese fünf Spalten:

```text
[present, known, skalierter_Wert, positiv_unendlich, negativ_unendlich]
```

**Skalieren** heißt hier, einen Zahlenwert nach einer festen Formel in
einen kleineren Zahlenbereich umzurechnen. Für jede endliche Zahl gilt
**`x / (1 + abs(x))`**. `abs(x)` ist der Betrag ohne Vorzeichen.
Zum Beispiel wird `3` zu `3 / 4 = 0,75`, und `−3` wird zu `−0,75`.
Auch `1 → 0,5` folgt derselben Regel.

Diese Umrechnung wird nicht gelernt. Der Encoder berechnet dafür keine
Mittelwerte oder Standardabweichungen aus Trainingsdaten. Durch `float32`
bleibt die Genauigkeit der gespeicherten Zahl begrenzt.

| Quellwert und Feldtyp | Kodierter Ausschnitt |
| --- | --- |
| Zahlenfeld mit `1.0` | `[1, 1, 0.5, 0, 0]` |
| Zahlenfeld mit `0.0` | `[1, 1, 0, 0, 0]` |
| Zahlenfeld ausdrücklich `None`, sofern erlaubt | `[1, 0, 0, 0, 0]` |
| Zahlenfeld fehlt, sofern erlaubt | `[0, 0, 0, 0, 0]` |
| Zahlenfeld mit `+inf` | `[1, 1, 1, 1, 0]` |
| Zahlenfeld mit `−inf` | `[1, 1, -1, 0, 1]` |
| Boolean `False` | `[1, 1, 0]` |
| Boolean `True` | `[1, 1, 1]` |
| Zustand `"defect"` bei Kategorien `("intact", "defect", "scrap")` | `[1, 1, 0, 1, 0]` |

`+inf` und `−inf` bedeuten positiv und negativ unendlich. Dafür gibt es
eigene Kennzeichnungen. `NaN` bedeutet keinen gültigen Zahlenwert und wird
abgelehnt. Es wird nicht wie ein unbekannter Wert behandelt.

Die Beispiele zeigen jeweils **nur ein einzelnes Feld**. Vor der ganzen
Objektzeile und vor verschachtelten Datensätzen können weitere
Kennzeichnungen stehen. Ein Boolean braucht drei Spalten, ein Zahlenfeld
fünf. Die Auswahl aus drei Zuständen braucht ebenfalls fünf Spalten:
`present`, `known` und drei Kategorieplätze.

Die Kategorie wird **one-hot** dargestellt: Genau ihr Platz enthält `1`,
die anderen enthalten `0`. Beim Beispiel `"defect"` ist deshalb der mittlere
der drei Kategorieplätze gesetzt.

Für größere Daten gelten feste Regeln:

- Unterfelder eines Datensatzes werden in der Reihenfolge des Schemas
  hintereinander geschrieben.
- Eine Liste hat feste Plätze bis zu ihrer Kapazität. Ihre Reihenfolge
  bleibt erhalten. Nicht benutzte Plätze bleiben null.
- Bei einem ID-zu-Wert-Dictionary bestimmt das ID-Verzeichnis den Platz,
  nicht die Reihenfolge, in der Einträge eingefügt wurden.
- Bei `members_from` gibt es einen `0`/`1`-Platz je möglicher ID. Es zählt nur,
  ob die ID enthalten ist. Reihenfolge und Wiederholungen spielen keine Rolle.

Standardmäßig muss ein Feld vorhanden sein und darf nicht `None` sein.
`allow_missing=True` erlaubt ein fehlendes Feld. `allow_none=True` erlaubt
ein vorhandenes Feld mit `None`. Ein noch nicht gesetzter Terminstatus oder
eine noch nicht gewählte Maschine kann so ausdrücklich `None` sein.
Fehlt dagegen ein Pflichtfeld oder ist `None` dort verboten, meldet der
Encoder einen Fehler mit dem betroffenen Feldnamen.

So bleiben vier Fälle unterscheidbar: **Feld fehlt, Wert ist `None`, Wert
ist `False` und Zahlenwert ist `0`**. Bei Aktionen sind nur die Payload-Felder
belegt, die zu dieser Aktion gehören. Ein unbenutzter Auffüllplatz ist kein
fehlendes Pflichtfeld.

Die Tabellen sind für eine feste Höchstzahl von Zeilen vorbereitet.
**Auffüllen**, auch *Padding* genannt, bedeutet: Nicht benutzte Plätze
bleiben null. Eine Zeilenmaske sagt dem Netz, welche Zeilen echte Daten
enthalten. Sie ist etwas anderes als `present` und `known` eines Feldes.

`candidates["features"]` enthält die Zahlenzeilen der angebotenen Aktionen.
In `candidates["mask"]` bedeutet `1` „angebotener Kandidat“ und `0`
„Auffüllplatz“. Auch die Entitätstabellen haben solche Masken. Ein leerer
Store bleibt eine echte Storezeile mit Belegung `0`; er ist kein Auffüllplatz.

Die Kapazitäten werden aus der Fabrikkonfiguration und dem Produktionsfall
ermittelt und für das Netz gespeichert. `max_routes` ist die Kapazität der
gesamten Routentabelle. `max_route_steps` begrenzt die Länge einer einzelnen
Folge. Unbekannte IDs oder zu viele Einträge werden nicht abgeschnitten,
sondern als Fehler gemeldet.

Sind in einer Konfiguration keine entsprechenden Objekte oder Routen
vorhanden, darf ihre Kapazität `0` sein. Es wird kein Ersatzobjekt angelegt,
nur um eine Zeile zu füllen. Ohne Bearbeitungsfolge kann auch
`max_route_steps=0` sein. Das Netz kann diese leeren Tabellen verarbeiten.

#### Wie Text-IDs und ihre Verweise kodiert werden

Eine ID benennt ein bestimmtes Objekt. Für das Netz wird aus diesem Namen
eine Zahlenkennung. Beim **ersten Kodieren** legt der Encoder dafür pro
ID-Gruppe ein Verzeichnis an, zum Beispiel für Objekte, Stores oder
Werkzeuge. Er sortiert die tatsächlich vorhandenen IDs nach ihren
Textschlüsseln mit `sorted`.

Bei `N` IDs erhält die ID an Position `i` die Kennung
**`(i + 1) / (N + 1)`**. `i` beginnt bei null. Entscheidend ist die Zahl
registrierter IDs, nicht die maximale Kapazität der Tabelle.

Ein bewusst kleines Verzeichnis mit drei IDs sähe so aus:

```text
"Job A" → 0.25
"Job B" → 0.50
"Job C" → 0.75
```

Ein normales ID-Feld mit `"Job B"` wird damit zu `[1, 1, 0.50]`.
Die Kennung bewertet den Job nicht. Sie ist **kein Score und kein Abstand**.
Sie ist auch kein gelerntes Embedding, also kein vom Netz gelernter
Merkmalsvektor. Normale IDs werden nicht wie Zustandskategorien one-hot
kodiert. Null bleibt als nicht belegte Kennung frei.

Einige ID-Felder erlauben außerdem Sondertexte, etwa `"unconfigured"`.
Diese erhalten eigene `0`/`1`-Spalten statt einer normalen ID-Kennung.
Welche Sondertexte erlaubt sind, steht im Schema.

Alle Verweise auf dieselbe ID **desselben ID-Verzeichnisses** erhalten
denselben Zahlenwert. Der gleiche Text in einem anderen Verzeichnis muss
dagegen nicht dieselbe Kennung bekommen.

Diese Zuordnung verbindet die Tabellen. Beispielsweise findet das Netz über
`network_schema` zu `context.current_object_id` die passende Zeile in
`entities["objects"]`. Die Verzeichnisse werden nicht bei jeder Aktion neu
vergeben. Eine später unbekannte ID führt zu einem Fehler.

**Zeilen und Spalten werden unterschiedlich geordnet:** Tabellenzeilen
werden nach ihren ursprünglichen Schlüsseln sortiert. Zahlenspalten folgen
der Reihenfolge des Schemas. Kandidaten werden dagegen nicht sortiert.
Sie behalten die Angebotsreihenfolge. Nur so bezeichnet der zurückgegebene
Index weiterhin genau die angebotene Aktion.

#### Konkrete Eingabeformen für Example 5

Die folgenden Formen gelten für **eine Beobachtung** der aktuellen Datei
`sources/simulationexamples/example_5.py`. Sie wurden mit
`observation_capacities()` und `RLObservationEncoder` aus der Konfiguration
ermittelt. Dafür wurde weder eine Simulation noch ein Netztraining gestartet.
Andere Fabriken können andere Formen brauchen.

Die Schreibweise `(43, 1597)` bedeutet zum Beispiel: 43 vorbereitete Zeilen
mit je 1597 Zahlenspalten. `(55,)` bezeichnet nur eine Reihe mit 55 Zahlen.

| Eingabefeld | Form | Bedeutung |
| --- | --- | --- |
| `context` | `(55,)` | Ein 1D-Vektor mit 55 Zahlen. |
| `entities["objects"]` | `(43, 1597)` | Bis zu 43 Objektzeilen, je ein 1D-Vektor mit 1597 Zahlen. |
| `entities["stores"]` | `(35, 2609)` | Bis zu 35 Storezeilen mit jeweils 2609 Zahlen. |
| `entities["products"]` | `(8, 25)` | Produktkonfigurationen. |
| `entities["operations"]` | `(12, 27)` | Operationskonfigurationen. |
| `entities["machines"]` | `(12, 59)` | Maschinenkonfigurationen; die laufenden Maschinenzustände stehen zusätzlich unter `objects`. |
| `entities["tools"]` | `(5, 20)` | Werkzeugkonfigurationen. |
| `entities["corridors"]` | `(3, 61)` | Korridorkonfigurationen. |
| `entities["layouts"]` | `(1, 31)` | Layoutkonfiguration. |
| `entities["orders"]` | `(8, 26)` | Auftragskonfigurationen. |
| `entities["scenarios"]` | `(1, 31)` | Szenariokonfiguration. |
| `entities["configuration_maxima"]` | `(1, 22)` | Beschriebene Konfigurationsmaxima. |
| `entities["selected_actions"]` | `(43, 144)` | Vorgemerkte Aktionen dieses Snapshots; häufig sind noch keine Plätze belegt. |
| `entities["routes"]` | `(3024, 37)` | Plätze für die Rest-Routen aller Jobs, nicht zwingend 3024 vorhandene Routen. |
| `candidates["features"]` | `(37, 141)` | Bis zu 37 angebotene Aktionen; pro Kandidat ein 1D-Vektor mit 141 Zahlen. |
| `candidates["mask"]` | `(37,)` | Ein Gültigkeitswert pro Kandidatenplatz. |

Jede Entitätstabelle hat zusätzlich eine Zeilenmaske.
`entities["objects_mask"]` hat zum Beispiel die Form `(43,)` und
`entities["routes_mask"]` die Form `(3024,)`.

Die Zahlenarrays verwenden `np.float32`. Masken verwenden `np.int8`, also
ein Ganzzahlformat mit 8 Bit, und enthalten nur `0` oder `1`. Die Zahl der
vorbereiteten Plätze ist nicht die Zahl der gerade vorhandenen Einträge.

Bei vier angebotenen Aktionen sieht die Kandidatenmaske beispielsweise
so aus. Die restlichen 33 Plätze sind keine auswählbaren Aktionen:

```python
np.array([1, 1, 1, 1] + [0] * 33, dtype=np.int8)
```

Eine angebotene Warteaktion ist ein echter Kandidat mit Maske `1`, auch
wenn ihr Payload keine einzelnen Werte braucht. Ein leerer Store bleibt
ebenfalls eine echte Zeile. Die Maske bezeichnet also ganze Zeilen;
`present` und `known` beschreiben einzelne Felder darin.

Ein Feld kann mehrere Zahlenspalten brauchen. Deshalb ist die Spaltenzahl
nicht einfach die Zahl der Feldnamen. Eine Route in Example 5 darf höchstens
drei Operations- und Maschinenschritte enthalten. Daraus entstehen ihre
37 Spalten:

```text
2       Kennzeichnungen des gesamten Routendatensatzes
+ 3     Job-ID: present, known, Kennung
+ 11    Operationsliste: 2 Kennzeichnungen + 3 ID-Plätze mit jeweils 3 Zahlen
+ 11    Maschinenliste:  2 Kennzeichnungen + 3 ID-Plätze mit jeweils 3 Zahlen
+ 5     verbleibende Operationsanzahl als Zahlenfeld
+ 5     verbleibende Maschineneinsätze als Zahlenfeld
= 37    Zahlenspalten je Routenzeile
```

Auch die 55 Zahlen im Kontext lassen sich so zählen: zwei Kennzeichnungen
für den ganzen Datensatz, fünf für `time`, drei für `current_object_id`
und zwei plus 43 Mitgliedschaftsplätze für `policy_trigger_sender_ids`.
Für `time=1.0` stehen darin die fünf Zahlen `[1, 1, 0.5, 0, 0]`.
Das ist nur ein Ausschnitt und nicht der ganze Kontextvektor.

**Spaltennamen und Zahlenwerte sind verschieden.** Am bereits erstellten Encoder
enthält `encoder.field_names["tools"]` die Spaltenüberschriften. Die wirklichen
Zahlen stehen in `observation["entities"]["tools"]`, für dieses Beispiel mit
Form `(5, 20)`. Die Überschriften gelten für jede Werkzeugzeile.
`entity_feature_size=1597` bezeichnet hier dagegen nur die Breite von `objects`,
nicht die Breite aller Entitätstabellen.

Die 20 Werkzeugspalten ergeben sich aus zwei Kennzeichnungen für die gesamte Zeile,
drei für `tool_type_id` und jeweils fünf für `mount_time`, `unmount_time` und
`total_life_units`: `2 + 3 + 5 + 5 + 5 = 20`.
Für `mount_time=1` lautet dessen Abschnitt `[1, 1, 0.5, 0, 0]`.

Ein Kandidat besitzt hier 141 Spalten: zwei Zeilenkennzeichnungen, 18 für
`action_type` (zwei Kennzeichnungen plus 16 One-hot-Plätze) und 121 für `payload`.
Bei `selected_actions` kommen drei Spalten für das Zielobjekt `target_id` hinzu:
`141 + 3 = 144`. Masken bleiben separate Vektoren ohne eigene
`present`-/`known`-Spalten.

Die vollständige aktuelle Reihenfolge lässt sich am verwendeten Encoder auslesen;
eine zusätzliche, mehrere Tausend Zeilen lange Spaltenliste ist dafür nicht nötig:

```python
for index, name in enumerate(encoder.field_names["tools"]):
    print(index, name)
```

#### Von den NumPy-Arrays zum Monte-Carlo-Actor

Bis hier hat die CPU die Daten in NumPy-Arrays umgerechnet. Beim Aufruf des
Actors bringt `MonteCarloPolicy._convert_observation()` die Arrays auf das
Rechengerät des Netzes. Der Code verwendet dafür
`torch.as_tensor(..., device=self.device)`.
Im regulären Trainingspfad ist dieses Gerät die CUDA-GPU.

PyTorch nennt seine Zahlenarrays **Tensoren**. Das Netz verarbeitet die
Zahlen als Gleitkommatensoren und die Masken als Bool-Tensoren, also mit
`True` oder `False`.

Oft werden mehrere Beobachtungen zusammen verarbeitet. Diese Gruppe heißt
**Batch**. Ihre Größe `B` steht als zusätzliche erste Zahl in der Form:
Kontext `(B, 55)`, Objekte `(B, 43, 1597)` und Kandidaten `(B, 37, 141)`.
Beim Sammeln sind das die zusammen ausgewerteten Worker-Beobachtungen.
Beim Lernen sind es die Einträge des jeweiligen Lern-Minibatches.
`B` ist nicht die Zahl der Minibatches.

Nun berechnen gelernte Teilnetze aus den Zahlenzeilen Merkmalsvektoren.
Innerhalb einer Tabelle wird dasselbe Teilnetz für jede Zeile verwendet.
Es wird nicht für jedes Objekt ein neues Netz erzeugt. Die Zeilenmasken
sorgen dafür, dass Auffüllplätze nicht in die Zusammenfassung eingehen.

Am Ende bekommt jeder Kandidatenplatz einen **Logit**, also einen gelernten
Auswahlwert. Das ist noch keine Wahrscheinlichkeit. Ungültige Plätze
erhalten `-inf` und damit bei der Auswahl keine Wahrscheinlichkeit.

Der gewählte Index reicht aus, um die ursprüngliche Aktion wiederzufinden.
Es muss kein Zahlenvektor zurück in einen Payload übersetzt werden.
Liefert das Netz etwa `2`, verwendet `RLSimulationPolicy` die noch vorhandene
Aktion `available_actions[2]` mit ihrem vollständigen Payload.
Das ist die dritte Aktion **dieser Anfrage**, keine dauerhafte Aktionsklasse.

#### Netz und gespeicherte Modelle

Der [Monte-Carlo-Actor](sources/SpineML/Control/RLPolicy/MonteCarlo/MonteCarloPolicy.py)
verarbeitet `context`, `entities` und `candidates` gemeinsam. Seine Teilnetze
lernen Merkmale aus den Zahlen. Die beschriebenen ID-Verbindungen führen
von Kontext und Kandidaten zu den passenden Entitätszeilen. Daraus entsteht
ein Logit pro Kandidat. Trainiert wird dieser Actor mit REINFORCE.

Salabim läuft dabei weiter auf der CPU. Die Berechnungen des Netzes laufen
auf der CUDA-GPU.

Unser Eingabeformat heißt **Schema 6**. Beim Laden eines gespeicherten
Netzes müssen Feldbeschreibung, Formen, Kapazitäten und ID-Verbindungen
dazu passen. Die Restanzahlen stehen in diesem Format nur noch bei den
Routen. Das hat auch die Eingabeformen geändert.
Netze aus Schema 1 bis 5 müssen deshalb neu trainiert werden. Ihre alten
Dateien werden nicht in das neue Format umgeschrieben.

Die Eingabe enthält die fachlichen Daten, die die Bridge bereitstellt.
Sie enthält nicht jedes interne Salabim-Attribut. Technische
Ereigniskennungen und Zustandsversionen sind ausdrücklich davon getrennt
und werden nicht als fachliche Eingabewerte kodiert.

Die Zahlenkodierung ist keine verlustfreie Kopie: Die Skalierung,
die begrenzte Genauigkeit von `float32` und die Zusammenfassung im Netz
können Unterschiede verkleinern oder zusammenfassen. Nicht beobachtete
Restdauern und zukünftige Zufallsergebnisse werden nicht erfunden.
Die [Hinweise zu Netz und gespeicherten Modellen](#netz-und-gespeicherte-modelle) erklären diese Grenzen.
Mehr bereitgestellte Daten garantieren keine bessere Steuerungsqualität.

### Reward und Episodenende

**Die Simulation liefert den Zustand. Der Reward bewertet das Ergebnis.**
Mit Reward ist die Belohnungszahl gemeint, aus der das Netz später lernt.

[`SpineRLEnv`](sources/SpineML/Control/RLPolicy/Shared/SpineRLEnv.py) macht
unsere Salabim-Simulation für den Trainer bedienbar:

- `reset(seed=...)` startet eine neue Episode. Zurück kommen die erste
  Beobachtung und Zusatzinformationen: `(observation, info)`.
- `step(index)` übergibt den gewählten Kandidatenindex. Zurück kommen
  `(observation, reward, terminated, truncated, info)`.
- `terminated` und `truncated` sagen, ob und wie die Episode beendet wurde.
  `info` enthält zusätzliche Angaben, etwa den Abbruchgrund.

Ein `step()` kann zunächst die nächste Auswahl für denselben Snapshot liefern.
Die zuvor gewählte Aktion ist dann erst vorgemerkt. Salabim führt die Aktionen
aus, nachdem die Policy ihre Auswahl für die wartenden Objekte fertig hat.

Ohne den optionalen Warteabzug gibt die Umgebung während der Episode den Reward `0` zurück.
Erst am Episodenende berechnet
[`RLReward`](sources/SpineML/Control/RLPolicy/Shared/RLReward.py) die
Endbelohnung. Es verwendet dieselben globalen Bewertungsgewichte und
Zeitreferenzen wie der Vergleich mit der Heuristik.

| Was ist passiert? | Reward |
| --- | --- |
| Die Episode läuft weiter. | `0` |
| Alle Jobprozesse sind beendet. | `1 / (1 + global_cost)` |
| Das Simulationszeitlimit ist erreicht und Jobs sind noch unfertig. | `-1` |

Die Tabelle beschreibt die frühere **Legacy-Basisbelohnung** von `RLReward`,
nicht pauschal jeden heute gespeicherten Rewardmodus.
Beim aktuellen Webtraining wird am Ende stattdessen `1 / (1 + training_cost)` verwendet.
Die Trainingskosten enthalten die Produktionskosten, einen Zuschlag von
`20 × unfertiger Jobanteil` und bei Zeitlimit zusätzlich `30`.
Das Gewicht der Wartequote ist beim Webstart null; freiwilliges Warten wird
stattdessen durch die feste Wartemaske ausgeschlossen, wenn Nicht-Warteaktionen möglich sind.
Ein Zeitlimit bleibt damit ein schlechter Abschluss, hat in diesem Modus aber nicht den Reward `-1`.
Bei `production_v3` ohne Kostenreward gilt bei einem Zeitlimit die Basis
`-0.5 - 0.5 × unfertiger Jobanteil`.
Der Modus wird im Trainingskontext gespeichert und beim Laden beibehalten.

Bei aktiviertem
`--voluntary-wait-penalty` wird zusätzlich ein Abzug berechnet, wenn
das Netz Warten statt einer ebenfalls gültigen Nicht-Warten-Aktion wählt.
Im Modus `constant` ist es der Grundbetrag; im Modus `progressive` wird er
mit der begrenzten Wartefolge desselben Objekts multipliziert.
Das gilt auch beim letzten Schritt. Erzwungenes Warten bleibt straffrei.
Basisbelohnung, Warteabzug und tatsächlich gelernter Return werden getrennt
in den Abschlussinfos bereitgestellt; siehe
[Warteversuch](#historische-trainingsversuche).
Die Protokollierung ist im heutigen Webtraining umgesetzt:
`episodes.jsonl` erfasst abgeschlossene Episoden, `collections.jsonl` die Lernsammlungen.
Hinzu kommen Zwischenstände und Entwicklungsprüfungen im Abstand von 100 Episoden.
Die [frühere Übergabe](#historischer-1000er-plan) dokumentiert den damaligen Plan;
sie beschreibt keine noch offene Implementierung dieser Protokolle.

`global_cost` ist die gewichtete Gesamtbewertung des Produktionslaufs.
Niedrigere Kosten ergeben eine höhere Endbelohnung:

```text
global_cost = 3  →  Reward = 1 / (1 + 3) = 0.25
global_cost = 1  →  Reward = 1 / (1 + 1) = 0.50
```

**„Regulär beendet“ bedeutet nicht „alle Produkte sind intakt“.** Auch ein
verschrotteter oder herabgestufter Job kann seinen Prozess beendet haben.
Ausschuss und Herabstufung gehen deshalb zusätzlich in die Kosten ein.

Bei den Endflags muss man die eigentliche Umgebung von ihrer Trainingshülle
unterscheiden:

| Situation | Direkte `SpineRLEnv` | Rückgabe der Trainingshülle `EpisodeSeedWrapper` |
| --- | --- | --- |
| Regulärer Abschluss | `terminated=True`, `truncated=False` | dieselben Endflags |
| Simulationszeitlimit mit unfertigen Jobs | `terminated=False`, `truncated=True` | `terminated=True`, `truncated=False`; Reward unverändert aus dem gespeicherten Bewertungsmodus |

Die Trainingshülle behandelt das Zeitlimit also als endgültigen Fehlschlag.
Das bedeutet nicht, dass die Jobs doch fertig geworden sind: Der ursprüngliche
Abbruchgrund bleibt in den Zusatzinformationen erhalten. Das Training rechnet
keinen möglichen späteren Erfolg nach dem Limit hinzu.
Ein technischer Timeout oder ein Simulationsfehler bleibt dagegen ein Fehler.
Er wird nicht als regulärer Produktionsabschluss ausgegeben.

### Kalibrierung und Seeds

**Kalibrierung heißt hier: Vor dem Lernen Vergleichsläufe messen.**
`calibrate_references()` lässt die Standardheuristik vollständige
Produktionsläufe ausführen. Dabei lernt noch kein neuronales Netz.

Aus diesen Läufen entstehen die vier positiven Zeitreferenzen für
Produktionsdauer, Gesamtverspätung, Transportzeit und Werkzeugwechselzeit.
Die Zeitkennzahlen späterer Läufe werden durch diese Referenzen geteilt.
So können die globalen Gewichte verschiedene Zeitgrößen gemeinsam bewerten.
Die Referenzen und Gewichte bleiben für diesen Trainingslauf fest.

Dieselben Heuristikläufe liefern bei einem neuen Training auch die
Simulationszeitgrenze:

```text
Zeitgrenze = längste tatsächliche Heuristik-Endzeit × Reservefaktor
Das Ergebnis wird auf volle Stunden aufgerundet; eine bereits ganze Stundenzahl bleibt unverändert.

Beispiel: 811 simulierte Stunden × 2 = 1622 simulierte Stunden
```

Der Standardfaktor ist `2.0`: Es gibt 100 Prozent Reserve gegenüber dem
längsten gemessenen Heuristiklauf. Dafür werden normalerweise zehn
unterschiedliche Baseline-Seeds verwendet. Mindestens zwei vollständige
Läufe sind für die Automatik nötig. Die Regel ist eine begründete Reserve,
keine Garantie, dass jede unerfahrene Policy innerhalb dieser Zeit fertig wird.
Es wird kein zusätzliches Entscheidungslimit eingeführt.

Eine manuell gesetzte `--max-simulation-time` ersetzt diese Automatik.
Die [Kalibrierungsanleitung](#kalibrierung-und-seeds) zeigt auch,
wie man die Heuristikmessungen ohne Netztraining ausführen kann.

Ein **Seed** ist ein Zufallsstartwert. In diesem Projekt haben die Seed-Gruppen
verschiedene Aufgaben:

| Einstellung | Wofür wird sie benutzt? | Standard bei einem neuen Lauf |
| --- | --- | --- |
| `--train-seeds` | Zufall der Simulationen, aus denen das Netz lernt. | `1` bis `10` |
| `--baseline-seeds` | Heuristikläufe für Zeitreferenzen und automatische Zeitgrenze. | `31` bis `40` |
| `--evaluation-seeds` | Zurückgehaltene Simulationsfälle für spätere Tests, nicht für das Lernen. | `[101, 102, 103, 104, 105]` aus der Anwendung |
| `--seed` | Netz-Anfangsgewichte, zufällige Aktionsauswahl und Mischen der Lerndaten. Nicht der Simulations-Seed. | `0` |

Fabrikdatei, globale Bewertungsgewichte und die voreingestellten Test-Seeds
stammen aus der
[Optimierungsanwendung](sources/apps/web_app.py).
Die Baseline-Seeds neuer Trainings sind unabhängig davon standardmäßig 31–40.

Jede Seed-Liste muss nichtleer sein und darf keine doppelten Werte enthalten.
Trainings-, Baseline- und Test-Seeds werden getrennt gehalten. Die Worker
wiederholen die Trainingsliste zyklisch und beginnen an versetzten Positionen.

**Standardeinstellungen und ein konkreter Lauf sind nicht dasselbe.**
Der dokumentierte [Run 201](#run-201-historischer-abschluss) verwendet
ausdrücklich Trainings-Seeds 1–30 und Test-Seeds 91–100. Seine tatsächlichen
Einstellungen stehen in seinem Manifest, nicht in der Standardspalte oben.

Gleiche Seeds erleichtern das Wiederholen von Versuchen. Sie garantieren aber
nicht auf beliebigen Rechnern und mit verschiedenen Paketversionen bitweise
gleiche Ergebnisse. Auch verschiedene Aktionen können zu verschiedenen
Simulationsabläufen führen. Eine Auswertung verändert die Netzgewichte nicht.

### Training starten

Für den normalen Betrieb wird das Training über die Weboberfläche gestartet.
Die folgenden Parameter und direkten Befehle erklären die **interne Trainingsanbindung**
für eigene Versuche und die Wiederaufnahme; sie sind keine zusätzlichen öffentlichen Startprogramme.
Der Webstart verwendet sein festes 1.000-Episoden-Profil, die interne CLI hat andere Standardwerte.

**Die folgenden Installations- und Startbefehle gelten für einen neuen, getrennten Lauf.**
Während eines laufenden Trainings keine Pakete ändern oder ungeprüft einen zweiten Lauf starten.
Die [Prüf- und Wiederaufnahmeanleitung zu Run 201](#run-201-historischer-abschluss)
und seine [Statusaufnahme](#run-201-historischer-abschluss) dokumentieren
frühere Arbeitsschritte. Sie sind keine Live-Anzeige eines aktuell laufenden Trainings.
Alte Versuchsordner wurden außerhalb des Projekts archiviert; ihre ursprünglichen
und neuen Pfade stehen im dortigen `Archivverzeichnis.json`.

Die [Installationsanleitung in dieser README](#installation-und-start)
enthält die Paketinstallation und den GPU-Test. Den 1.000-Episoden-Lauf startet
im normalen Betrieb der Trainingsknopf der Weboberfläche.
Tianshou `2.0.1` benötigt Python ab `3.11`. Das folgende Installationsbeispiel
verwendet die zuvor getestete Kombination mit Python `3.12` und CUDA-PyTorch
`2.8.0`. Eine getrennte virtuelle Umgebung hält diese Pakete vom übrigen
Python-System fern. Eine vorhandene Python-3.10-Umgebung wird dadurch nicht
umgestellt.

```console
py -3.12 -m venv .venv-reinforce
.\.venv-reinforce\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
.\.venv-reinforce\Scripts\python.exe -m pip install -e .
```

Der [offizielle PyTorch-Befehl für Version 2.8](https://pytorch.org/get-started/previous-versions/#v280)
nennt diese CUDA-Variante. Sie muss zur GPU und zum Treiber passen.
Vor einem echten Training zuerst den GPU-Rechentest und die Funktionstests
aus der Installationsanleitung ausführen. Eine andere bereits geprüfte
Umgebung wird nicht allein wegen anderer Versionsnummern während des Laufens
auf dieses Beispiel zurückgestellt.

Die Installation startet noch kein Training. Dieser zusätzliche Befehl startet
beispielsweise einen **neuen Lauf mit 100 Episoden**, nicht den bestehenden
Run 201:

```console
.\.venv-reinforce\Scripts\python.exe sources/apps/_internal/training/train_monte_carlo.py --algorithm monte-carlo --output rl_runs/reinforce --episodes 100 --workers 4 --episodes-per-update 4 --device cuda
```

Ohne `--model` wird `EXAMPLE_FILE` aus der Anwendung verwendet, derzeit
[example_5.py](sources/simulationexamples/example_5.py). Ohne `--output` wird
`rl_runs/reinforce` verwendet. Der neue Ausgabeordner muss leer oder noch
nicht vorhanden sein. Bereits gespeicherte Netze werden nicht als neue
Ausgabe überschrieben. `--help` zeigt nur die Optionen und startet keine
Simulation. `monte-carlo` ist das voreingestellte Verfahren.

| Einstellung | Standard | Einfach erklärt |
| --- | --- | --- |
| `--episodes` | `100` | Anzahl der Episoden insgesamt, einschließlich Limitabbrüchen. Nicht pro Worker. |
| `--workers` | kleinere Zahl aus `4` und `os.cpu_count()` | Höchstens so viele Simulationsprozesse anfordern. |
| `--episodes-per-update` | `min(workers, episodes)` | Erst so viele neue Episoden insgesamt sammeln, dann daraus lernen. |
| `--batch-size` | `64` | Gewünschte Eintragszahl pro Lern-Minibatch für einen Adam-Schritt. Ein Eintrag gehört zu einer Entscheidung, nicht zu einer ganzen Episode. |
| `--learning-rate` | `0.0001` | Lernrate: Sie skaliert Adams Änderungen an den Netzgewichten. |
| `--gamma` | `1.0` | Gewichtung späterer Belohnungen pro Entscheidung: `1` unverändert, kleinere positive Werte diskontieren. Gamma-Vergleiche sind getrennte Entwicklungsversuche. |
| `--baseline-mode` | `none` | Optional: `past-episode-mean` verwendet frühere terminale Episodenbelohnungen, `past-total-return` frühere Gesamtreturns einschließlich Zwischenrewards. Beide benötigen Gamma 1. Die Lernbaseline ist nicht die Heuristik-Baseline für Zeitreferenzen. Das Webprofil verwendet `past-total-return`. |
| `--voluntary-wait-penalty` | `0.0` | Grundbetrag für gewähltes Warten trotz gültiger Nicht-Warten-Alternative. Mit Lernbaseline `none` oder `past-total-return`, nicht mit `past-episode-mean` oder eingeschalteter Wartemaske. Globale Produktionskosten bleiben unverändert. |
| `--voluntary-wait-penalty-mode` | `constant` | `progressive` erhöht den Abzug bei wiederholtem freiwilligem Warten desselben Objekts. Eine Nicht-Warten-Entscheidung setzt dessen Folge zurück. |
| `--voluntary-wait-penalty-cap` | `10` | Höchster Multiplikator im progressiven Modus: `1×, 2×, …, 10×` Grundbetrag. Siehe [progressive Warte-Strafe](#historische-trainingsversuche). |
| `--seed` | `0` | Zufallsstartwert für das Lernen und die Aktionsauswahl. |
| `--max-simulation-time` | automatisch | Simulierte Stunden pro Episode begrenzen. Ein ausdrücklich gesetzter positiver Wert ersetzt die Kalibrierung. |
| `--limit-safety-factor` | `2.0` | Reservefaktor der automatischen Zeitgrenze; er muss größer als 1 sein. |
| `--device` | `cuda` | Netzberechnungen auf der NVIDIA-GPU. Kein automatischer Wechsel auf die CPU. |
| `--checkpoint-every` | `1` | Nach so vielen vollständig gelernten Sammlungen sichern. Keine feste Minutenzahl. |

Tatsächlich gestartet werden
`min(workers, episodes, episodes_per_update)` Worker-Prozesse.
Beispiel: Acht Worker anzufordern, aber nur zwei Episoden je Lernphase zu
sammeln, ergibt zwei aktive Worker. Tianshous
[`SubprocVectorEnv`](https://tianshou.org/en/stable/03_api/env/venvs.html)
startet und bedient diese Prozesse. Jede Worker-Umgebung simuliert ihre
Episoden auf der CPU. Der gemeinsame Actor und Adam arbeiten im Hauptprozess
auf CUDA. Sammlung und Lernen wechseln sich ab; es gibt hier keinen eigenen
asynchronen Episodenrunner. Mehr Worker sind nicht automatisch schneller.

Der **Sammelpuffer** ist der RAM-Zwischenspeicher für die Entscheidungen der
aktuellen Sammlung. Er wächst, bevor seine bisherigen Einträge überschrieben
würden. So bleiben die vollständigen Episoden für die Return-Berechnung
erhalten. Nach dem Lernen gelten die Einträge als geleert; die bereits
reservierte RAM-Kapazität bleibt für die nächste Sammlung verfügbar.

Die Nullwertprüfung liest die belegten Daten in kleinen Prüfblöcken. Das
vermeidet eine bestimmte große Kopie der ganzen Sammlung. Es werden trotzdem
alle belegten Einträge samt abgeleiteten Folgebeobachtungen geprüft. Diese
Prüfblöcke sind keine Lern-Minibatches. Sie begrenzen weder die Episode noch
die Puffergröße oder die Anzahl der Entscheidungen.

**Mitwachsend heißt nicht unbegrenzt.** Lange Episoden, große Beobachtungen
und viele Episoden je Lernphase benötigen viel RAM. Auch Worker und Kopien
beim Lernen brauchen Speicher. Bei Speichermangel kann der Lauf fehlschlagen;
der Code entfernt nicht heimlich Episodenteile, um doch weiterzulaufen.
Für einen neuen, getrennt geplanten Lauf kann man weniger Worker oder weniger
Episoden pro Lernphase wählen. Bei einer Wiederaufnahme bleiben dagegen die
gespeicherten Einstellungen erhalten; das Manifest nicht nachträglich ändern.

Ohne nutzbares CUDA bricht der Trainingsstart schon vor den Baseline-Läufen
ab. Auch Vorhersagen mit einem geladenen neuronalen Netz verlangen hier CUDA.
Salabim bleibt auf der CPU. Daher garantiert eine schnellere GPU weder ein
entsprechend schnelleres Gesamttraining noch eine bessere Steuerung.
Konsole, freien Speicher, Kühlung und Standby bei langen Läufen überwachen;
ein normaler Startbefehl übernimmt diese Überwachung nicht automatisch.

### Gespeicherte Dateien

**Fabrikdatei und trainiertes Netz sind verschiedene Dateien.**
`example_5.py` beschreibt Layout und Aufträge. `model.pt` enthält die
gelernten Netzgewichte. Der Trainingsordner enthält außerdem die folgenden
Begleitdateien:

| Datei | Wofür braucht man sie? |
| --- | --- |
| `manifest.json` | Beschreibt diesen Lauf: Fabrikdatei und deren SHA-256-Prüfsumme, Eingabeschema, Bewertung, Seeds, Lernparameter, Paketversionen und Rechengerät. `checkpoint_file` zeigt auf `model.pt`. |
| `model.pt` | Enthält den Actor für Vorhersagen: Gewichte, Eingabegrößen und Netzbreiten. Der vollständige Adam- und Trainingszustand ist hier nicht enthalten. |
| `training_checkpoint.pt` | Enthält den letzten sicheren Lernstand zum Fortsetzen: Actor, Adam, Zähler, Lernparameter, Worker-Seed-Fortschritt und Zufallszustände. |
| `training_report.json` | Beschreibt den Abschluss oder einen Fehler: Episodenzahlen, reguläre/Limit-Abschlüsse, Entscheidungen, Adam-Schritte, letzter Loss, mittlere Trainingskosten, Worker-IDs und Laufzeiten. |

Der **Loss** ist die aus der REINFORCE-Lernregel berechnete Zielzahl für die
Gewichtsänderung. Er ist weder die Produktionskostenbewertung noch der Reward.
Die genaue Berechnung steht unten bei den nummerierten Trainingsschritten.

Nach jeder vollständig gelernten Sammlung wird standardmäßig der Checkpoint
gesichert. `--checkpoint-every` kann den Abstand in ganzen Sammlungen vergrößern.
Es entsteht nicht automatisch eine neue Archivdatei pro Sammlung: Die letzte
vollständige Sicherung ersetzt die vorherige.

Der Code schreibt zuerst eine Hilfsdatei. Erst wenn diese vollständig
geschrieben ist, ersetzt sie den bisherigen Checkpoint. Scheitert das
Schreiben, bleibt die vorherige vollständige Sicherung bestehen.
`model.pt` wird am Ende oder bei einer abgefangenen Unterbrechung exportiert;
während eines noch laufenden Trainings kann dieser Vorhersageexport also
noch fehlen.

Beim Laden prüft das Programm Fabrik-Prüfsumme, Eingabeschema und passende
Ein-/Ausgabegrößen. Eine andere Fabrikdatei wird nicht allein deshalb akzeptiert,
weil sie denselben Dateinamen hat. Bei Vorhersagen darf `--model` auf eine
identische Fabrikdatei an einem anderen Ort zeigen. Für `--resume` gelten die
strengeren Pfadbedingungen im nächsten Abschnitt.
Nur eigene oder vertrauenswürdige Netzdateien laden.

#### Ein abgebrochenes Training fortsetzen

**Fortsetzen bedeutet: am letzten vollständig gelernten Checkpoint
weitermachen, nicht wieder mit neuen Gewichten beginnen.**

Zuerst den ursprünglichen Trainer und seine Worker kontrolliert beenden und
Laufordner sowie externe Logs sichern. Danach den tatsächlich vorhandenen
Laufordner angeben. Das folgende Beispiel setzt voraus, dass dieser Ordner
wirklich `rl_runs/reinforce` heißt:

```console
.\.venv-reinforce\Scripts\python.exe sources/apps/_internal/training/train_monte_carlo.py --resume rl_runs/reinforce
```

Für Run 201 den [wirklichen Pfad prüfen](#run-201-historischer-abschluss),
nicht aus dem Seed einen Ordnernamen raten. Zum Fortsetzen gehören
`training_checkpoint.pt` und `manifest.json` desselben Laufs zusammen.
`model.pt` allein reicht nicht aus.

Die Wiederaufnahme berechnet keine neuen Baselines. Sie übernimmt Fabrik,
Prüfsumme, Eingabeschema, Seeds, Workerzahl, Lernparameter, Zeitgrenze und
ursprüngliches Episodenziel. Beispiel: Ein Stand von 38/1000 wird bis zum
Gesamtziel 1000 fortgesetzt, nicht um weitere 1000 Episoden verlängert.
Ein bereits fertiger 50-Episoden-Lauf wird mit `--resume` nicht zu einem
1000-Episoden-Lauf.

Die Gewichte, Adams Zustand, Zähler und Zufallszustände stammen aus der
Sicherung. Die alte Sammlung wird nicht wieder als Trainingsmaterial geladen.
Eine beim Abbruch noch nicht fertig gelernte Sammlung wird stattdessen neu
gesammelt. Der laufende Salabim-Thread selbst wird nicht eingefroren und später
weitergeführt.

Eine Sicherung erfolgt nach fertigen Lernphasen, nicht nach festen Minuten.
Bei einer langen Sammlung kann daher mehr ungesicherte Rechenzeit verloren
gehen. `Strg+C` versucht außerdem, den aktuellen Vorhersageexport zu speichern.
Zum zuverlässigen Fortsetzen zählt trotzdem der letzte vollständige
Trainingscheckpoint, nicht ein Export aus einer möglicherweise noch unfertigen
Lernphase. Nach einem Windows-Neustart muss der Resume-Befehl erneut ausgeführt
werden.

Die Trainings-CLI verlangt denselben absoluten Fabrikdateipfad und dieselbe
Anzahl für PyTorch sichtbarer CUDA-GPUs wie in der Sicherung. Ein anderer
Benutzer- oder Projektpfad wird nicht automatisch umgeschrieben. Ein
Hardwarewechsel garantiert keine bitweise identischen Ergebnisse.
Das Manifest nicht bearbeiten, um diese Prüfungen zu umgehen.

Pro Laufordner darf nur ein Trainingsprozess schreiben. Eine Betriebssystem-
Sperre verhindert gleichzeitige Starts im selben Ordner und wird auch nach
einem Prozessabbruch freigegeben. Ältere Läufe ohne vollständigen Checkpoint
können noch für Vorhersagen geeignet sein, lassen sich dadurch aber nicht
nachträglich zuverlässig fortsetzen.

Beim Resume kann zunächst noch der alte Abschluss-/Fehlerbericht vorhanden
sein. Für den neuen Abschluss zählt erst der frisch geschriebene Bericht.
Seine Zeitangaben beziehen sich auf den jeweiligen Aufruf
(`timing_scope=current_invocation`), nicht automatisch auf alle bisherigen
Versuche zusammen. Die frühere Baseline-Zeit wird getrennt aufbewahrt.

### Auf getrennten Test-Seeds vergleichen

Im normalen Betrieb startet der Button **Steuerungsvergleich** die gemeinsame Auswertung.
Der folgende direkte Evaluator-Aufruf erklärt zusätzlich die interne, getrennt nutzbare Anbindung.

**Ein trainiertes Netz ist noch kein Beleg für eine gute Steuerung.**
Nach dem abgeschlossenen Training wird es auf zurückgehaltenen Simulations-
Seeds mit Random und der Standardheuristik verglichen. Während dieses Tests
werden keine Netzgewichte angepasst.

Zuerst prüfen, dass der Trainer und seine Worker beendet sind und der aktuelle
Abschlussbericht tatsächlich `finished` und das gewünschte Episodenziel meldet.
Nicht während des laufenden Trainings dieselbe GPU für die Auswertung belegen.

Ein einfacher stochastischer Vergleich eines eigenen Trainingsordners lautet:

```console
.\.venv-reinforce\Scripts\python.exe sources/apps/_internal/comparison/evaluate_trained_policy.py --run-dir rl_runs/reinforce --stochastic
```

Der Evaluator lädt `model.pt` anhand von `manifest.json`. Netz, Random und
Standardheuristik verwenden dieselben gespeicherten Test-Seeds,
Bewertungsgewichte, Zeitreferenzen und Simulationsgrenzen. Nur die
Netzvorhersagen benötigen CUDA; ohne nutzbare GPU startet der Vergleich nicht.

**Den Auswahlmodus ausdrücklich nennen:**

- Ohne `--stochastic` wählt das Netz immer den gültigen Kandidaten mit der
  höchsten Wahrscheinlichkeit. Das heißt hier `argmax`.
- Mit `--stochastic`, gleichbedeutend mit `--explore`, wird gemäß den gelernten
  Wahrscheinlichkeiten ein Index gezogen. Das entspricht der Auswahl beim
  Sammeln der Trainingsepisoden.

Die gierige und die stochastische Auswahl sind verschiedene Steuerungsregeln.
Ihre Ergebnisse nicht zu einem gemeinsamen RL-Mittelwert vermischen.

Weitere Optionen:

| Option | Wirkung |
| --- | --- |
| `--seeds ...` | Andere Test-Simulations-Seeds wählen. Sie müssen von Training und Baseline getrennt sein. |
| `--stochastic --policy-seeds 501 502 503` | Jeden Simulations-Seed mit diesen drei unabhängigen Zufallsfolgen für die Netzauswahl prüfen. |
| `--skip-comparisons` | Nur das Netz ausführen, ohne Random und Standardheuristik. |
| `--output datei.json` | Den Berichtspfad festlegen. Vorhandene Berichte nicht überschreiben. |
| `--optimized-weights gewichte.json` | Zusätzlich eine Heuristik mit einem vorhandenen optimierten Gewichtssatz prüfen. Akzeptiert ein `HeuristicWeights`-Dictionary, `best_weights` oder `optimization_result.best_weights`. |

Ohne `--policy-seeds` wird wie bisher derselbe Zahlenwert für Simulations-
und Policy-Seed benutzt. Mit der Option werden **nur die Netzläufe** vervielfacht.
Beispiel: Fünf Simulations-Seeds und drei Policy-Seeds ergeben 15 Netzläufe,
aber weiterhin nur fünf Random- und fünf Standardheuristikläufe.

Die drei Netzläufe werden zuerst innerhalb desselben Simulations-Seeds gemittelt.
Anschließend werden die fünf Simulationsmittelwerte gleich gewichtet gemittelt.
Es sind fünf Umweltfälle, nicht 15 unabhängige Fabrikfälle. Die Referenzen haben
hier nur eine Policy-Zufallsfolge pro Fall; ihre Auswahlvarianz wird nicht
zusätzlich gemessen.

Der Bericht enthält je Lauf Seeds, Kennzahlen, Kosten, Abschlussstatus und
reale Laufzeit. Mittelwerte sind nur gültig, wenn alle geplanten Fälle der
betreffenden Gruppe vollständig vorliegen und regulär beendet sind. Bei einem
fehlenden oder begrenzten Lauf bleiben die Kosten-/Kennzahlenmittelwerte `null`.
Bei Fehlern bleibt der vorhandene Teilbericht erhalten. Einzelne günstige
Restläufe dürfen keinen scheinbar guten Gesamtvergleich ergeben.

Für Run 201 gilt die vorher festgelegte
[50-Läufe-Prüfung mit Seeds 91–100](#run-201-historischer-abschluss).
Der [größere Vergleichsplan](#historische-vergleichsplaene) beschreibt eine
andere Untersuchung mit mehreren Modellordnern. Er ist kein Nachweis einer
bereits abgeschlossenen Rangfolge und ersetzt nicht den Testplan von Run 201.
Ein kleiner Trainings-Loss oder wenige erfolgreiche Episoden belegen noch
keinen Vorteil gegenüber der Heuristik.

#### Vergleichsergebnisse im Browser ansehen

Es gibt **eine einzige [Weboberfläche](sources/apps/web_app.py)**
für Fabrikauswahl, Gewichtssuche, Speicherung, erforderliches Netztraining und
den anschließenden Steuerungsvergleich. Zuerst wird **„Fabrikkonfiguration
auswählen“** verwendet:

| Beispiel | Aufbau und Produktionsumfang |
| --- | --- |
| `example_1.py` | Kompakte Spine: ein Seitenkorridor, zwei Maschinen, zwei Jobs. |
| `example_2.py` | Verteilte Spine: zwei Seitenkorridore, drei Maschinen, drei Jobs und zwei Endprodukte. |
| `example_5.py` | Umfangreicheres Mischproduktionsbeispiel: drei Seitenkorridore, zwölf Maschinen und 24 Jobs. |

Danach gilt für die gewählte Fabrik derselbe Ablauf:

1. **Heuristische Optimierung:** Workerzahl auswählen und die Gewichtssuche
   mit **„Heuristikoptimierung starten“** beginnen. Im parallelen Modus simuliert
   der CPU-Prozesspool verschiedene Gewichtssätze und Seeds. Fortschritt und
   Produktionskennzahlen erscheinen während der Suche. Die Fabrikdatei wird
   nicht optimiert oder verändert.
2. **Ergebnisse und Gewichte speichern:** Nach erfolgreichem Abschluss werden
   `heuristic_weights.json` und `optimization_report.json` in einem neuen Ordner
   unter `rl_runs/optimization` gespeichert. Beide Dateien sind zusätzlich als
   Download verfügbar. Die Gewichte betreffen die Heuristik, nicht das neuronale Netz.
3. **Passendes neuronales Netz:** Das Werkzeug sucht einen vollständig
   abgeschlossenen Trainingsstand mit passender Fabrikprüfsumme,
   Beobachtungs-/Kodierungsschema und globalen Bewertungszielen. Der Ordnername
   allein ist kein Nachweis der Eignung. Für `example_5.py` wird das vorhandene
   `mc_masked_baseline_1000` verwendet; es wird nicht erneut trainiert.
   Fehlt ein passender Stand, etwa zunächst bei Example 1 oder 2, startet nur
   der ausdrückliche Knopf **„Netz trainieren – 1.000 Episoden“** einen neuen Lauf.
   Dafür müssen noch keine optimierten Heuristikgewichte vorliegen. Nach der
   Fabrikauswahl sind Gewichtssuche und Netztraining unabhängig startbar –
   in beliebiger Reihenfolge, aber nicht gleichzeitig. Sobald eine Aufgabe
   läuft, sperrt die Oberfläche den anderen Startknopf und die Fabrikauswahl.
   Nach dem Ende wird der nächste Schritt wieder freigegeben. So konkurrieren
   die beiden Aufgaben nicht um die CPU-Ressourcen.
4. **Steuerungsvergleich:** Der Knopf **„Steuerungsvergleich“** startet die
   Auswertung von **Zufallssteuerung, Standardheuristik, optimierter Heuristik
   und dem zur gewählten Fabrik passenden fertigen Netz**. Der optimierte
   Gewichtssatz wird automatisch übernommen. Ist die aktuelle Sitzung neu,
   wird der zuletzt gespeicherte passende, erfolgreich abgeschlossene
   Optimierungslauf verwendet. Solange passende Gewichte oder ein fertiges Netz
   fehlen, bleibt der Vergleich gesperrt; es wird kein unbemerkter Teilvergleich gestartet.

Die normale Oberfläche benötigt keine Auswahl beliebiger Netz- oder
Gewichtsdateien. Das passende fertige Netz wählt **deterministisch** den besten erlaubten
Kandidaten. Seine gespeicherten Gewichte werden dabei nicht verändert.
Nur die jeweiligen Startknöpfe beginnen Optimierung, Training oder Vergleich.
Fabrikauswahl, Anzeigen, Berichtsauswahl und Aktualisieren starten keinen solchen Lauf.

##### Wenn ein neues Netz trainiert werden muss

Das Training läuft nach dem Start in einem eigenen Hintergrundprozess mit
isolierten Simulationsworkern. Die Oberfläche zeigt den gespeicherten
Episodenfortschritt, Lernstand, Prüfphasen und Protokolle an. Unter Windows
öffnet sich zusätzlich eine **reine Fortschrittskonsole**. Das Schließen nur
dieser Fortschrittskonsole beendet den Trainer nicht: Sie liest nur seine
Protokolle. Beim verwalteten Start beendet dagegen das Schließen des letzten
zugehörigen Web-Tabs auch einen noch laufenden Trainer und dessen Worker,
wie unter [Starten und sicher beenden](#starten-und-sicher-beenden) beschrieben.
Während des Trainings bleiben Fabrikauswahl, ein zweiter Netztrainingsstart
und der Steuerungsvergleich sowie die Heuristikoptimierung gesperrt.
Umgekehrt sperrt eine laufende Heuristikoptimierung das Netztraining.
Der Vergleich zeigt getrennt, ob optimierte Heuristik
und fertiges Netz bereits bereit sind oder was noch fehlt. Erst wenn beide
vollständig vorliegen und kein Auftrag den Vergleich blockiert, wird dessen
Startknopf aktiv. Fortschritt und Fehler bleiben sichtbar.

Der Webstart verwendet 1.000 Episoden mit Monte Carlo/REINFORCE, Gamma 1,
`past-total-return` als Lernbaseline, `terminal_cost` als Rewardmodus und eine
Aktionsmaske gegen freiwilliges Warten. `training_wait_weight` und
`voluntary_wait_penalty` sind beide null. Es wird kein Dreamer-Training
gestartet. Die Seed-Gruppen haben getrennte Aufgaben:

| Seeds | Verwendung im Webtraining |
| --- | --- |
| 1–30 | Echte Trainingsepisoden. |
| 31–40 | Heuristikläufe für Zeitreferenzen und die automatische Simulationszeitgrenze. |
| 41 und 42 | Entwicklungsprüfungen nach jeweils 100 Episoden. |
| 91–100 | Reservierter gemeinsamer Abschlussvergleich, nicht für die Gewichtssuche oder das Netzlernen. |

Netz und Trainingsdateien liegen in einem neuen Ordner
`rl_runs/training/<eindeutiger_laufname>`. Plan, Prozessstatus und Start-/Fehlerlogs
liegen getrennt unter `rl_runs/training_jobs/<eindeutiger_laufname>`.
Gesichert werden unter anderem `model.pt`, der vollständige Trainingscheckpoint,
100er-Zwischenstände, Episoden-/Lernprotokolle und Prüfberichte. Vorhandene
Modelle werden nicht überschrieben.

Erst ein bestätigter vollständiger Abschluss mit 1.000 Episoden macht den neuen
Stand für den Vergleich bereit. Ein gestoppter, fehlgeschlagener oder nur
teilweise gespeicherter Lauf wird nicht als fertiges Netz ausgegeben. Ein
korrekter technischer Abschluss belegt noch keine gute Steuerungsqualität.
Das Training benötigt die eingerichtete Python-/Paketumgebung und eine
funktionsfähige CUDA-GPU, wie in der [Trainingsanleitung](#installation-und-start)
beschrieben. Es kann mehrere Stunden dauern; der Rechner darf währenddessen
nicht in Standby gehen. Im normalen Webablauf gibt es keinen CPU-Fallback und
keinen stillschweigenden Trainingsstart beim Laden einer Seite.

##### Gemeinsame Bewertung und Ergebnisanzeige

Der Vergleich verwendet für **alle** Steuerungen dieselbe Fabrik, Test-Seeds,
globalen Bewertungsgewichte, Zeitreferenzen und Simulationszeitgrenze. Die
gemeinsame Basis stammt aus dem gespeicherten Trainingskontext des passenden
Netzes und wird angezeigt. Im Webstandard sind die reservierten Test-Seeds **91–100**.
Such-, Trainings- und Entwicklungs-Seeds dürfen nicht in diesen Test gelangen.
Die Heuristik-Suche verwendet ihre eigenen protokollierten Referenzen; ihre
Suchkosten werden nicht mit den neu berechneten Vergleichskosten vermischt.

CPU-Steuerungen laufen über einen begrenzten Prozesspool. Ein zusätzlicher
CUDA-Worker bearbeitet die Netzfälle nacheinander und hält ein Netz geladen.
Die gespeicherte Wartemaske wird beibehalten: Sind Nicht-Warteaktionen möglich,
ist freiwilliges Warten für diese Netzsteuerung ausgeschlossen. Ein gutes
Ergebnis belegt deshalb die Qualität der **Steuerung aus Netz und Maske**,
nicht allein einen Lerneffekt der Netzgewichte.
Lokale Fabrikpfade werden per Dateiprüfsumme geprüft; ausschließlich
LF/CRLF-Zeilenumbruchunterschiede einer Python-Datei sind zusätzlich zulässig.
Originalmanifeste und Fabrikdateien werden dadurch nicht umgeschrieben.

Jeder Vergleich erhält einen neuen Ergebnisordner unter `rl_runs/comparison`,
mit Plan, übernommenen Heuristikgewichten, Ausführungsprotokoll, Fortschritt,
Einzelergebnissen und Gesamtbericht. Vorhandene Berichte und Modelle bleiben erhalten.

Ein bereits laufender oder nicht sicher geklärter Auswertungsprozess sperrt
einen zweiten Start. Optimierung und Vergleich werden in der Oberfläche nicht
gleichzeitig gestartet. Die Startsperre berücksichtigt auch eine zuvor außerhalb
der Oberfläche gestartete Auswertung.
Die Startsteuerung beendet keinen solchen Lauf ungefragt und bietet derzeit
keinen Abbruchknopf. Die Berichtsauswahl darunter dient nur dem Ansehen.

##### Starten und sicher beenden

Im Projektordner im Terminal ausführen:

```powershell
.\.venv-reinforce\Scripts\python.exe sources/tools/start_web.py
```

Dieser verwaltete Windows-Starter öffnet den Browser automatisch unter
`http://127.0.0.1:8501`. **Port 8501 ist im Werkzeug fest für diese Oberfläche
vorgesehen; es gibt keinen Wechsel auf andere Ports.** Ist er bereits belegt,
erscheint eine Fehlermeldung. Der bisherige eigene Server muss dann erst beendet
werden. Ein fremder Server wird weder übernommen noch beendet. Nach dem
Sitzungsende ist der Port frei; es wird keine dauerhafte systemweite Sperre
eingerichtet. Die Oberfläche ist nur auf diesem Rechner erreichbar, nicht
öffentlich im Internet.

**Das Schließen des letzten zu diesem Start gehörenden Web-Tabs beendet die
verwaltete Sitzung.** Auch das Schließen des Browserfensters zählt, wenn darin
der letzte zugehörige Tab lag. Es gibt etwa acht Sekunden Wiederverbindungsfrist:
Ein gewöhnliches Neuladen oder ein kurzer Verbindungswechsel beendet den Lauf
nicht sofort. Solange noch ein zugehöriger Tab verbunden ist, bleibt die
Sitzung bestehen. Andere Browser-Tabs und der Browserprozess werden nicht beendet.

Beim Sitzungsende werden der eigene Webserver sowie seine Optimierungspools,
Vergleichsworker, Trainingsprozesse und Fortschrittskonsolen beendet und der
Port wieder freigegeben. Ein laufendes Training wird dadurch abgebrochen.
Der zuletzt vollständig gespeicherte Trainingscheckpoint und vorhandene
Protokolle bleiben erhalten; die gerade laufende Sammlung oder Lernphase kann
verloren gehen. Ein solcher Teilstand gilt nicht als fertig trainiertes Netz.
Zum Weiterlaufen des Trainings muss der zugehörige Web-Tab deshalb offen bleiben.
Auch `Strg+C` im Starter-Terminal beendet die eigenen verwalteten Prozesse.

Falls der eigene Server nicht startet oder keine zugehörige Browserverbindung
zustande kommt, räumt der Starter seine gestarteten Prozesse wieder auf.
Er beendet keine fremden Python-Prozesse anhand ihres Namens und greift nicht
auf alte Prozessnummern als vermeintliche Identität zurück.

Ein direkter Aufruf von `python -m streamlit run ...` ist dagegen ein
**manueller Betrieb ohne diese Browser-gebundene Prozessverwaltung**. Dabei
müssen Server und gegebenenfalls gestartete Hintergrundläufe ausdrücklich
selbst beendet werden; bloßes Schließen des Browsers reicht dort nicht.
Für den beschriebenen normalen Ablauf daher den obigen Starter verwenden.

##### Was während der Ausführung angezeigt wird

Die Oberfläche zeigt den Status,
die abgeschlossenen und noch fehlenden Testläufe, Kosten, Produktionskennzahlen
und Abbrüche. Standardmäßig aktualisiert sie sich alle fünf Sekunden.
Zusätzlich zeigt sie alle gerade aktiven Worker mit Steuerung, Prozess-ID,
Simulations-/Policy-Seed, Entscheidungszahl, Simulationszeit und Laufzeit.
Die Fortschrittsmeldungen werden periodisch aktualisiert; sie sind keine
Vorhersage der verbleibenden Episodendauer. Ein neuer Ergebniseintrag erscheint erst,
wenn der jeweilige Simulationslauf beendet ist. Nach dem Start zeigt die Seite
den neuen Vergleich; die Berichtshistorie gehört zur gewählten Fabrik und
ihrem eingesetzten Netz. Die gespeicherten Testbedingungen jedes Berichts bleiben sichtbar.

Der Ergebnisbericht zeigt Status, geplante und erfasste Läufe, reguläre
Abschlüsse, Zeitlimits und technische Fehler für dieses Netz. Fehlende
Mittelwerte erscheinen als „—“ mit einer konkreten Begründung, etwa
„2 Zeitlimit-Läufe“; das bedeutet nicht, dass das Netz keine Aktion ausgewählt hat.
Die Detailansicht gehört immer nur zum ausgewählten Bericht, nicht automatisch zur
gerade geladenen Fabrik oder zu einem neuen Lauf. Ältere Berichte mit anderen
Netzen sowie Diagnoseprotokolle bleiben auf der Festplatte erhalten, werden
aber nicht in diesen vereinfachten Ablauf eingeblendet oder zu dessen Ranking addiert.

Ältere Berichte werden nicht nachträglich zu einem gemeinsamen Ranking
zusammengesetzt. Der normale Webablauf führt keinen zusätzlichen, getrennten
Heuristik-Endvergleich auf anderen Seeds aus: Die vier Steuerungen werden am
Ende gemeinsam neu ausgewertet.

Gesamtmittelwerte werden nicht aus günstigen Restläufen gebildet. Die
Simulations-Seeds werden gleich gewichtet. Die Einzelwerte und fehlende oder
abgebrochene Fälle bleiben sichtbar.
Technische Fehler erhalten eigene Fehlerzeilen ohne erfundene Nullwerte.
Globale Produktionsmittelwerte erfordern vollständig reguläre Abschlüsse.
Die gesonderten `total_cost`-Gesamtkosten dürfen bei einer vollständig erfassten
Testgruppe auch die ausdrücklich definierten Zeitlimit-Strafkosten enthalten;
Erfolgsquote, Jobzahlen und Zeitlimits bleiben daneben sichtbar. Ein technischer
Fehler macht auch diesen Gruppenmittelwert ungültig. Das Kostenformat wird genannt.
Herunterladbare Berichte enthalten keine Modellgewichte.

Webserver und Rechenläufe bleiben technisch getrennte Prozesse. Der verwaltete
Starter fasst aber seine eigenen Prozesse zu einer gemeinsamen Sitzung zusammen;
das oben beschriebene Beenden betrifft nur diesen Prozessverbund.

**Übertragbarkeit:** Schnittstelle, Runner und heuristische Gewichtssuche sind
für weitere Fabrikkonfigurationen innerhalb des von SpineML unterstützten
Spine-Layout- und Szenarioschemas wiederverwendbar. Das bedeutet nicht, dass
beliebige fremde Salabim-Simulationen ohne Anpassung angeschlossen werden können.
Für eine andere Fabrikkonfiguration müssen die Heuristikgewichte erneut gesucht
werden. Ein Netz bleibt an seine gespeicherte Fabrikkonfiguration und die
geprüfte Datenaufbereitung gebunden. Das vorhandene Example-5-Netz wird daher
nicht automatisch auf Example 1 oder 2 übertragen. Dort kann nach der
Heuristikoptimierung ein eigenes Netz trainiert werden. Weitere Konfigurationen
außerhalb des unterstützten Schemas erfordern Anpassungen und neue Prüfungen;
der Ablauf ist keine Zusage für beliebige Salabim-Fabriken. Die Oberfläche
startet keinen Netzvergleich mit einer unpassenden Fabrikdatei.

### Trainiertes Netz im normalen Runner einsetzen

Ein fertiges Netz kann auch ohne eigene Gymnasium-Schleife als normale
Simulations-Policy verwendet werden.
[`TrainedCandidatePolicy`](sources/SpineML/Control/RLPolicy/Shared/TrainedPolicy.py)
bietet dafür dieselbe `make_decision()`-Schnittstelle wie die anderen Policies.
Die Bridge fragt diese Policy nach einer Entscheidung; intern lässt sie das
geladene Netz den Kandidatenindex wählen.

```python
from SpineML.Control.RLPolicy.Shared.TrainedPolicy import TrainedCandidatePolicy
from SpineML.SimulationExecution.FactoryLoader import load_layout_and_scenario
from SpineML.SimulationExecution.SimulationRunner import SimulationRunner

# 501 steuert die zufällige Kandidatenauswahl des Netzes.
policy = TrainedCandidatePolicy(
    "trained_models/monte-carlo/mc_masked_baseline_1000",
    model_file="example_5.py",
    deterministic=False,
    seed=501,
)
layout, scenario = load_layout_and_scenario(policy.model_path)
runner = SimulationRunner(
    layout, scenario,
    till=policy.artifact_context["environment"]["max_simulation_time"],
)
# 83 steuert den Simulationszufall; das ist ein anderer Zweck als Policy-Seed 501.
metrics = runner.run_policy(policy, seed=83)
```

`deterministic=False` zieht Aktionen aus der gelernten Verteilung.
`deterministic=True` nimmt immer den Kandidaten mit der höchsten
Wahrscheinlichkeit. Der Klassenstandard bleibt `True`; das Beispiel wählt
den stochastischen Modus also ausdrücklich.

Auch `TrainedPolicyFactory(..., deterministic=False)` stellt diesen Modus ein.
Die Factory ist ein aufrufbarer Erzeuger: Sie erstellt für jeden Lauf eine neue
Policy und kann in einem Prozesspool verwendet werden. Die Policy hält ihre
GPU-Zufallsfolge getrennt vom Simulationszufall und überwacht die gespeicherte
Simulationszeitgrenze. Ein Lauf mit unfertigen Jobs zählt nicht als gültiges
vollständiges Optimierungsergebnis.

<a id="optionale-installation-und-cli-test"></a>

### Umgebung ohne Training prüfen

**Historischer Prüfhelfer:** `run_rl_episode.py` wurde mit den alten Diagnosewerkzeugen
archiviert. Der Befehl darunter ist deshalb kein aktueller Startbefehl.
Für eine normale visuelle Simulation heute `sources/tools/start_simulation.py` verwenden.
Die Erklärung der Gymnasium-Anbindung und des sauberen `close()` gilt weiterhin.

Damals konnte man nur die Verbindung zur Simulation testen, ohne ein neuronales
Netz zu installieren oder zu trainieren. Die damalige Paketgruppe `rl` enthielt dafür
Gymnasium und die Simulationsanbindung, aber nicht die Trainingspakete.
Im heutigen Projekt installiert `pip install -e .` alle nötigen Bibliotheken;
`rl` und `rl-training` sind nur noch gleichbedeutende Kompatibilitätsnamen.
Der folgende Block bleibt als Dokumentation des früheren Prüfhelfers erhalten:

```console
.\.venv\Scripts\python.exe -m pip install -e ".[rl]"
.\.venv\Scripts\python.exe sources/tools/run_rl_episode.py --seed 1 --output rl_environment_result.json
```

`--policy random` wählt unter den RL-Kandidaten zufällig eine Nicht-Warteaktion
und wartet nur, wenn keine solche Aktion vorhanden ist. `--policy heuristic`
nutzt die Heuristik. Die Zufallsauswahl dieses Umgebungswerkzeugs ist nicht
identisch mit der eigenständigen `RandomPolicy` des Steuerungsvergleichs.

Dieser reine Umgebungs-Prüfbefehl verwendet ohne eigene Zeitvorgabe weiterhin
10.000 simulierte Stunden. Ein neuer Trainingslauf kalibriert seine Grenze
dagegen aus Heuristikläufen. Resume und Auswertung übernehmen unverändert die
gespeicherte Grenze des jeweiligen Netzes. Die Entscheidungsanzahl ist nicht
begrenzt.

Wer die Umgebung direkt im eigenen Code benutzt, muss am Ende immer
`close()` aufrufen, auch nach Fehlern. Einige Salabim- und Python-Zustände
werden innerhalb eines Prozesses geteilt. Deshalb verwenden wir für
gleichzeitig laufende Simulationen getrennte Prozesse.

<a id="monte-carlo-fehlerbehebungen"></a>

## Monte Carlo: Fehlerbehebungen und aktueller Prüfstand

Die folgenden datierten Messungen und Testzahlen bleiben als Entwicklungsgeschichte erhalten.
Sie sind keine Live-Angaben über laufende Versuche. Ältere Prüfskripte sind nicht mehr
Teil des Betriebsprojekts; ihre Links führen zum damaligen Quellstand.
Die aktuellen Dateinamen und der heutige Webablauf stehen in den übrigen Abschnitten.

Stand: **20. Dezember 2026**. Hier steht, welche technischen Probleme wir
gefunden und wie wir sie behandelt haben.

Zwei Dinge sind auseinanderzuhalten: Das Programm kann technisch korrekt
laufen und trotzdem schlechte Aktionen auswählen. Umgekehrt sagt ein
behobener Programmfehler noch nicht, dass die Steuerung danach besser als
die Heuristik ist.

### Was unser Monte-Carlo-Verfahren tatsächlich macht

Der **Actor** ist unser Netz zur Aktionsauswahl. **REINFORCE** ist das
Lernverfahren, das seine Gewichte verändert. Die Wirkung der Aktionen
berechnet weiterhin **Salabim**. Es gibt hier kein gelerntes Weltmodell und
kein zusätzliches Bewertungsnetz, also keinen Critic.

Der Ablauf lässt sich in fünf Schritte teilen:

1. `train_monte_carlo.py` liest die Einstellungen und bereitet Fabrik, Bewertung,
   Zufallsstartwerte und Zeitgrenze vor.
2. Der Collector sammelt vollständige neue Episoden aus den Worker-Prozessen.
   Dabei wählt das zentrale Actor-Netz die Aktionen zufällig aus seinen
   Auswahlwahrscheinlichkeiten. Während dieser Sammlung bleiben seine Gewichte gleich.
3. Nach der Sammlung berechnet REINFORCE den **Return** für jeden Eintrag.
   Bei uns ist das die spätere Endbelohnung seiner Episode: Zwischenschritte
   erhalten `0`, und `gamma=1` verändert die spätere Belohnung nicht.
4. Die Einträge werden gemischt und in kleine Lerngruppen, die **Minibatches**,
   aufgeteilt. Der Actor bewertet ihre gespeicherten Beobachtungen erneut.
   Aus der Wahrscheinlichkeit der damals gewählten Aktionen entsteht der Loss.
   `backward()` berechnet die Gradienten; Adam passt damit die Gewichte an.
5. Die bisherigen Einträge werden aus der nächsten Lernrunde ausgeschlossen.
   Der Collector sammelt neue Episoden mit dem veränderten Actor.
   Eine Trainingssicherung speichert den Stand nach einer fertig gelernten Sammlung.

Die einzelnen Aufrufe stehen im
[Trainingsdiagramm](#zusammenspiel-von-trainer-netz-und-rl-umgebung).
Den gesamten Ablauf zeigt auch der [Pseudocode](#trainingsablauf-als-pseudocode).

### Welche Probleme wir behoben oder abgesichert haben

1. **Die Prüfung des Sammelpuffers benötigte zu große RAM-Kopien.**

   Wir prüfen die belegten Einträge jetzt in Gruppen von höchstens 16.
   Die Datenprüfung bleibt eingeschaltet. Was dabei genau schiefging,
   erklärt der nächste Abschnitt.
   [Code](sources/SpineML/Control/RLPolicy/MonteCarlo/GrowingEpisodeBuffer.py)
   und [sieben Tests](https://github.com/ghackenberg/SpineML/blob/fc63fdd082f0c33c85a81920b80190749a2292ea/tests/test_growing_buffer_nullcheck.py).

2. **Bei der Auswertung wurden unnötig zusätzliche Rohdaten kopiert.**

   Das Netz braucht die kodierten Zahlen, nicht zusätzlich alle rohen
   Debug-Snapshots in `info`. Die Auswertung schaltet diese Zusatzkopien mit
   `include_debug_info=False` ab. Beobachtung, Belohnung, Endstatus und
   Netzgewichte werden dadurch nicht verändert. Ein
   [Test vergleicht beide Varianten](https://github.com/ghackenberg/SpineML/blob/fc63fdd082f0c33c85a81920b80190749a2292ea/tests/test_evaluation_debug_info.py).

3. **Neue Trainings sollten keine frei gewählte Stundenbegrenzung übernehmen.**

   Wir führen zuerst vollständige Heuristikläufe aus. Ihre tatsächlichen
   Endzeiten bestimmen die neue Grenze mit einer zusätzlichen Reserve.
   [Erklärung](#kalibrierung-und-seeds) und
   [Tests](https://github.com/ghackenberg/SpineML/blob/fc63fdd082f0c33c85a81920b80190749a2292ea/tests/test_limit_calibration.py).

4. **Ein gestoppter Evaluator sollte keine eigenen Unterprozesse zurücklassen.**

   Der Evaluator ist das Programm, das die Testläufe ausführt. Bei einem
   realen Timeout versucht der [Prozesshelfer](sources/apps/_internal/web/process_cleanup.py),
   seinen eigenen Prozessbaum zu beenden, bevor der Startprozess geschlossen wird.
   Andere Python-Prozesse werden nicht pauschal beendet. Ist die Bereinigung
   unklar, startet der Vergleich keinen weiteren Evaluator.
   Unter Windows ist das keine Garantie gegen jeden möglichen Sonderfall.
   [Tests](https://github.com/ghackenberg/SpineML/blob/fc63fdd082f0c33c85a81920b80190749a2292ea/tests/test_evaluation_process.py).

5. **Ein unvollständiger Vergleich darf nicht durch günstige Mittelwerte gut aussehen.**

   Der [Evaluator](sources/apps/_internal/comparison/evaluate_trained_policy.py) prüft, ob die geplanten
   Fälle vorhanden, eindeutig und vollständig abgeschlossen sind. Fehlt ein
   Fall oder erreicht er die Zeitgrenze, wird für die betroffene Gruppe kein
   Kostenmittel nur aus den übrigen Fällen gebildet. Vorhandene Teilberichte
   und Fehlermeldungen bleiben erhalten.
   [Tests](https://github.com/ghackenberg/SpineML/blob/fc63fdd082f0c33c85a81920b80190749a2292ea/tests/test_evaluation_policy_seeds.py).

6. **Simulationszufall und zufällige Netzauswahl sollen getrennt prüfbar sein.**

   `--policy-seeds` legt zusätzliche Zufallsfolgen für die Netzauswahl fest.
   Der Simulations-Seed beim Reset bleibt gleich. Nur die Netzläufe werden
   entsprechend oft ausgeführt; die Referenzsteuerungen weiterhin einmal
   pro Simulations-Seed. Diese Möglichkeit wird ausdrücklich zusammen mit
   `--stochastic` gewählt. Sie bedeutet nicht, dass vorher alle Seeds falsch waren.

7. **Ein gespeichertes Netz soll dieselbe Fabrikdatei auch an einem anderen Ort finden können.**

   Für Vorhersagen darf `--model` auf eine lokale Kopie der Fabrikdatei zeigen.
   Inhalt und Eingabeformat müssen weiterhin zum Netz passen. Die SHA-256-
   Prüfsumme prüft den Dateinhalt; sie wird nicht durch einen neuen Pfad ersetzt.
   Für das Fortsetzen eines Trainings gelten zusätzliche Pfadbedingungen.
   [Tests](https://github.com/ghackenberg/SpineML/blob/fc63fdd082f0c33c85a81920b80190749a2292ea/tests/test_training_context_paths.py).

### Der konkrete RAM-Fehler und die Wiederaufnahme

Beim ersten Versuch unseres 50-Episoden-Piloten waren 20 Episoden gesammelt.
Vollständig gelernt und sicher gespeichert waren aber erst **18 Episoden**.
Die zwei weiteren Episoden lagen noch vor ihrer abgeschlossenen Lernphase.

Dann scheiterte die Prüfung auf fehlende oder ungültige Pufferwerte.
`buffer.hasnull()` rief die Tianshou-Prüfung auf. Diese legte mit `deepcopy`
große zusätzliche Datenkopien im Arbeitsspeicher an. Die Fehlermeldung lautete:

```text
MemoryError: Unable to allocate 604. MiB for an array
with shape (1733, 35, 2609) and data type float32
```

Diese eine Kopie betraf 1733 Entscheidungseinträge. Jeder enthielt eine
Store-Matrix mit 35 Zeilen und 2609 Zahlenspalten. Schon diese Kopie benötigte
rund 604 MiB. Der Fehler betraf **CPU-RAM**, nicht den GPU-Speicher.

Jetzt werden dieselben belegten Einträge in kleineren Prüfgruppen verarbeitet.
Auch die daraus abgeleiteten Folgebeobachtungen werden geprüft. Die bisherige
Erkennung von `NaN`, `None` und `NaT` bleibt erhalten. Das sind unter anderem
Kennzeichnungen für ungültige Zahlen, fehlende Werte und fehlende Zeitwerte.

**Die 16 Einträge einer Prüfgruppe sind kein Lernparameter.** Die Lern-
Minibatchgröße wurde nicht geändert. Ebenso wurde keine neue Episoden-,
Entscheidungs- oder Puffergrenze eingeführt.

Wir haben den Fehlversuch archiviert und den sicheren Stand mit 18 gelernten
Episoden geladen. Die zwei noch nicht gelernten Episoden wurden nicht einfach
als Erfolg mitgezählt. Mit unveränderten Lernparametern erreichte die Fortsetzung
schließlich 50 reguläre Abschlüsse.

Die Änderung vermeidet diese konkrete große Kopie. Sie garantiert nicht, dass
der Arbeitsspeicher bei jedem zukünftigen Lauf ausreicht. Lange Sammlungen,
Pufferwachstum und andere Kopien benötigen weiterhin RAM.

### Zeitgrenzen: Was geändert wurde und was nicht

Ohne manuelle Vorgabe berechnet ein neues Training seine Episodenzeitgrenze so:

```text
Zeitgrenze = ceil(längste tatsächliche Heuristik-Simulationsendzeit × Reservefaktor)
```

`ceil` bedeutet: auf volle Stunden aufrunden; eine bereits ganze Stundenzahl bleibt unverändert.

In unseren zehn vollständigen Heuristikläufen mit Seeds 31–40 war die längste
Endzeit **811 Stunden**. Mit Reservefaktor `2` wurden daraus **1622 simulierte
Stunden pro Episode**. Der Faktor verdoppelt also die beobachtete längste Zeit.
Das ist eine Reserve aus Messungen, keine Garantie für jede andere Steuerung.

Gemessen wird `env.now()`, also der tatsächliche Zeitpunkt beim Ende des
Simulationslaufs. `makespan` ist dafür bei unfertigen Läufen nicht ausreichend:
Wenn erst ein Job fertig ist, beschreibt dessen Abschlusszeit nicht den
vollständigen Produktionslauf.

Andere Zahlen haben andere Aufgaben:

| Angabe | Was sie bedeutet |
| --- | --- |
| Simulierte Zeitgrenze | Bis zu diesem Fabrikzeitpunkt darf eine Episode laufen. Unfertige Jobs bedeuten einen Limitabschluss; seine Belohnung richtet sich nach dem gespeicherten Rewardmodus (`-1` nur bei Legacy). |
| `decision_count` | Zählt die Entscheidungen. Es gibt derzeit kein Entscheidungslimit. |
| `max_actions` | Anzahl vorbereiteter Kandidatenplätze je Entscheidung, nicht die Anzahl erlaubter Schritte. |
| `response_timeout=120` | Standardwartezeit in realen Sekunden auf eine Nachricht beziehungsweise das Threadende, nicht die Trainingsdauer. |
| Früheres externes Budget von 1800 Sekunden | Reales Zeitbudget für einen vollständigen Evaluator mit seinen Seeds und Referenzen. Kein allgemeines 30-Minuten-Limit des Trainings. |

Für die Nachrichtenwartezeit kann die Diagnoseoption `SPINEML_WAIT_SECONDS`
eine längere Wartephase nach einer Warnung erlauben. Das ändert die simulierte
Episodenzeitgrenze nicht. Alte Modelle behalten bei Auswertung und Wiederaufnahme
ihre gespeicherten Grenzen; die neue Kalibrierung schreibt sie nicht um.

Auch die Auswahlregel wird ausdrücklich gewählt: `--stochastic` zieht aus der
Actor-Verteilung, im direkten Policy-Einsatz entsprechend
`deterministic=False`. Ohne diese Angabe bleibt der bisherige Standard erhalten.
Für den hier beschriebenen damaligen Prüfstand wurden weder Warten pauschal verboten
noch Reward, Netzaufbau oder Lernrate wegen einer einzelnen ungünstigen Auswertung verändert.
Das spätere Webprofil verwendet inzwischen ausdrücklich die oben beschriebene Wartemaske
und den Kostenreward; es ist von diesen älteren Versuchen zu unterscheiden.

### Tests und verbleibende Grenzen

Beim zuletzt dokumentierten Teststand waren **146 automatisierte Tests**
erfolgreich. Sie prüfen unter anderem die kleinen RAM-Prüfgruppen,
Beobachtungen ohne Debugkopien, Zeitkalibrierung, Prozessbereinigung,
Modellpfade und die Auswertung mehrerer Simulations-/Policy-Seeds.
Sie prüfen auch, dass unvollständige Auswertungen nicht als gültige Mittelwerte
ausgegeben werden.

Die Zahlen 60, 99, 106 und 135 in früheren Berichten gehören zu den damaligen
Testständen. Sie bedeuten nicht, dass heute Tests fehlen oder fehlschlagen.

Was daraus **nicht** folgt: unbegrenzter RAM, garantierter Trainingserfolg oder
eine bessere Steuerung nach jeder zusätzlichen Episode. Für jeden neuen Lauf
werden eigene Berichte erstellt. Alte Gewichte, Grenzen und Ergebnisse werden
nicht stillschweigend durch günstigere ersetzt.

## Zusammenspiel von Trainer, Netz und RL-Umgebung

Das Diagramm zeigt, wer beim Monte-Carlo-Training welche Aufgabe übernimmt.
Unser Trainingsprogramm verwendet dafür **Tianshou 2.0.1**.

Im Trainingsprozess liegen der Trainer, das eine gemeinsame Actor-Netz,
der Collector und der Sammelpuffer. Die Fabriksimulationen laufen dagegen
in getrennten Worker-Prozessen. Jeder Worker besitzt seine eigene RL-Umgebung.

Die Übersicht beschreibt den Trainingscode dieses Repositorys. Sie ist keine
Messung der Geschwindigkeit oder der Güte eines trainierten Netzes.

[![Architektur unseres Monte-Carlo-Trainings mit Tianshou: Trainer, Policy, Actor, REINFORCE, Collector, Teilpuffer und getrennte Worker-Prozesse](docs/diagrams/monte-carlo-tianshou.svg)](docs/diagrams/monte-carlo-tianshou.svg)

[Diagramm in Originalgröße öffnen](docs/diagrams/monte-carlo-tianshou.svg)

### Die nummerierten Aufrufe im Diagramm

Unser eigener Aufruf ist `trainer.execute_epoch()`.
Eine **Epoche** bedeutet bei uns: erst eine Gruppe vollständiger Episoden
sammeln und danach mit diesen Daten lernen.

Die Zeile `collector.collect(...) → Reinforce.update(...)` im Diagramm
zeigt genau diese Reihenfolge:

- `collector.collect(...)` sammelt neue Erfahrungen. Die Netzgewichte bleiben dabei gleich.
- `Reinforce.update(...)` verwendet anschließend die gesammelten Daten zum Lernen.

Diese beiden Aufrufe führt Tianshou innerhalb von `execute_epoch()` aus.
Wir müssen sie nicht zusätzlich selbst in unsere Trainingsschleife schreiben.

1. **Trainer → Collector: eine Gruppe Episoden sammeln.**

   Der Trainer ruft intern `collector.collect(n_step=None, n_episode=N)` auf.
   `N` ist die Zahl der Episoden, die diesmal gesammelt werden sollen.

   Beispiel: `N=4` bedeutet **vier Episoden insgesamt**, nicht vier je Worker.
   Sind am Ende des Trainings nur noch zwei Episoden übrig, wird stattdessen
   `N=2` verwendet.

   Die beiden Argumente legen das Sammelziel fest:

   - `n_step` wäre eine gewünschte Anzahl an Umgebungsschritten aus
     `env.step(action)`, zusammengezählt über alle Worker. Das sind keine Adam-Updates.
   - `n_step=None` bedeutet: Nicht nach einer festen Schrittanzahl mit dem Sammeln aufhören.
     Die normalen `step()`-Aufrufe finden trotzdem statt.
   - `n_episode=N` bedeutet: Stattdessen bis zu insgesamt `N` vollständige Episoden sammeln.

   „Vollständig“ heißt hier: Die Episode hat ihr Ende erreicht, gegebenenfalls
   durch ein Sicherheitslimit. Es heißt nicht, dass die Produktion erfolgreich war.

2. **Collector → Policy → Actor: für jeden aktiven Worker einen Index wählen.**

   Der Collector hat die aktuellen Beobachtungen der Worker erhalten.
   Er gibt sie gemeinsam an die Policy weiter. Vereinfacht heißt dieser
   Tianshou-Aufruf `policy(obs_batch)`.

   `obs_batch` enthält bei vier aktiven Workern vier Beobachtungen:
   eine von Worker 0, eine von Worker 1 usw. Alle vier werden mit
   **demselben Actor-Netz im Trainingsprozess** ausgewertet.

   Die Policy ist hier `DiscreteActorPolicy`. Ihr `forward()` ruft das
   `forward()` unseres Actors `MonteCarloPolicy` auf.
   Der Actor berechnet eine Zahl je Kandidat. Diese Zahlen heißen **Logits**.
   Ein größerer Logit bedeutet: Das Netz bevorzugt diesen Kandidaten stärker.
   Logits sind noch keine Wahrscheinlichkeiten und keine Belohnungen.

   Ein erfundenes Beispiel für einen leeren Roboter:

   | Kandidatenindex | Angebotene Aktion | Logit aus dem Netz | Daraus berechnete Auswahlwahrscheinlichkeit |
   | --- | --- | ---: | ---: |
   | `0` | Job 1 aufnehmen | `2` | ungefähr `66,5 %` |
   | `1` | Job 2 aufnehmen | `1` | ungefähr `24,5 %` |
   | `2` | Warten | `0` | ungefähr `9,0 %` |

   `Categorical(logits=...)` rechnet die Logits in diese Auswahlwahrscheinlichkeiten um.
   Zusammen ergeben die Wahrscheinlichkeiten `100 %`.
   `dist.sample()` zieht daraus einen Kandidatenindex.
   Es kann also `1` ziehen und damit „Job 2 aufnehmen“ wählen,
   obwohl Job 1 die größte Auswahlchance hat.

   Das Netz berechnet dabei nur seine Ausgabe. Das heißt **Vorwärtsdurchlauf**
   oder `forward()`. Seine Gewichte werden dadurch nicht verändert.
   Beim Sammeln folgt darauf kein Lernen.
   Erst später, in der Lernphase, werden nach einem erneuten Vorwärtsdurchlauf
   ein Loss und Gradienten berechnet und die Gewichte mit Adam geändert.

   Bei vier aktiven Workern gibt die Policy zum Beispiel Folgendes zurück:

   ```text
   tensor([2, 0, 1, 2], device='cuda:0')
   ```

   Das sind vier bereits gewählte Indizes auf der GPU: einer je Worker.
   Im Policy-Ergebnis stehen sie im Feld **`act`**, kurz für „action“.
   `act` ist nur der Feldname. Es wählt selbst keine Aktion aus.

3. **Collector → VectorEnv → Worker: die Indizes an die richtigen Umgebungen geben.**

   **Was ist `SubprocVectorEnv`?**

   `SubprocVectorEnv` ist Tianshous Hülle für mehrere RL-Umgebungen,
   die in getrennten Worker-Prozessen laufen.
   Der Collector spricht dieses eine Objekt im Trainingsprozess an.
   Es leitet die Aufträge an die passenden Worker weiter und nimmt deren Antworten entgegen.

   Beim Erstellen erhält es eine Liste von Umgebungserzeugern, `env_fns`.
   Jeder Erzeuger erstellt die Umgebung für einen Worker.
   Die Klasse erbt von `BaseVectorEnv` und bietet `reset()`, `step()` und `close()`
   für die Umgebungsgruppe an. Diese gemeinsame Bedienung mehrerer Umgebungen
   heißt hier **vektorisiert**. Es bleibt trotzdem eine eigene Umgebung je Worker.
   Siehe auch die [Tianshou-API-Dokumentation](https://tianshou.org/en/latest/03_api/env/venvs.html).

   **Was steckt in einem Worker?**

   Von außen nach innen ist die Umgebung so aufgebaut:

   ```text
   _EpisodeInfo → EpisodeSeedWrapper → SpineRLEnv → Salabim-Simulation
   ```

   - `SpineRLEnv` ist die eigentliche RL-Umgebung. Ihre Methoden verbinden
     Gymnasium mit unserer Simulation. Sie startet für jede Episode einen neuen Simulationsthread.
   - `EpisodeSeedWrapper` ist eine Hülle um diese Umgebung. Sie wählt die
     Trainings-Seeds aus und zählt die beendeten Episoden.
   - `_EpisodeInfo` ist die äußere Hülle. Sie misst die reale Episodenlaufzeit
     und bereitet die Abschlussinfos auf.

   Die VectorEnv bedient also **mehrere Worker**. Die beiden Gymnasium-Hüllen
   umgeben dagegen jeweils **nur eine Worker-Umgebung**.
   Innerhalb eines Workers folgen die Episoden aufeinander.
   Die Simulationen verschiedener Worker können parallel laufen.

   **Eine Episode mit `reset()` starten**

   Der Collector ruft `SubprocVectorEnv.reset(...)` auf.
   Die VectorEnv schickt den Auftrag an die ausgewählten Worker.
   In jedem dieser Worker werden dann nacheinander drei Methoden aufgerufen:

   1. `_EpisodeInfo.reset()` merkt sich den Startzeitpunkt und ruft die innere Hülle auf.
   2. `EpisodeSeedWrapper.reset()` wählt den nächsten Trainings-Seed aus seiner Liste.
      Damit ruft es `SpineRLEnv.reset(seed=...)` auf.
   3. `SpineRLEnv.reset(seed=...)` startet die neue Simulationsepisode.
      Es wartet auf die erste Entscheidungsanfrage und liefert die erste kodierte Beobachtung zurück.

   Die Beobachtung geht denselben Weg zurück: durch die Hüllen und über die
   VectorEnv zum Collector. `_EpisodeInfo.reset()` gibt dazu
   `{"episode_summary": ""}` als Reset-Info zurück.
   Die gemessene Laufzeit beginnt in `_EpisodeInfo.reset()`.
   Das ist reale verstrichene Zeit einschließlich Wartezeiten, nicht die simulierte Fabrikzeit.

   Beispiel mit vier Workern, vier Episoden pro Sammlung und
   `train_seeds=(10, 20, 30, 40)`: Jeder Worker liefert in diesem Beispiel
   eine Episode je Sammlung. Dieselben Worker und Umgebungen bleiben bestehen.
   Nur die Episoden und ihre Seeds wechseln:

   | Sammlung | Worker 0 | Worker 1 | Worker 2 | Worker 3 |
   | --- | --- | --- | --- | --- |
   | Erste Sammlung | `10` | `20` | `30` | `40` |
   | Nächste Sammlung | `20` | `30` | `40` | `10` |

   Der nächste Seed wird beim nächsten **Reset nach dem Episodenende** gewählt.
   Ein Adam-Update wählt keinen neuen Seed aus.
   Der Collector kann die Umgebung schon vor der Lernphase für die nächste Episode zurücksetzen.

   **Die Indizes mit `step()` weitergeben**

   Der Collector liest die Indizes aus `act`, beispielsweise
   `tensor([2, 0, 1, 2], device='cuda:0')`.
   Er überträgt diesen Tensor auf die CPU und wandelt ihn in ein NumPy-Array um.
   Der anschließende Aufruf an die VectorEnv entspricht vereinfacht diesem Beispiel:

   ```python
   indizes = np.array([2, 0, 1, 2])  # ausgewählte Kandidatenindizes, jetzt auf der CPU
   worker_nummern = np.array([0, 1, 2, 3])  # zugehörige aktive Worker
   vector_env.step(indizes, worker_nummern)
   ```

   Worker 0 erhält damit Index `2`, Worker 1 Index `0`, Worker 2 Index `1`
   und Worker 3 Index `2`. Jeder Index gehört zur Kandidatenliste seines Workers.
   Derselbe Index kann in einem anderen Worker eine ganz andere Aktion bezeichnen.

   Im Worker geht der Aufruf wieder von außen nach innen:
   `_EpisodeInfo.step(index)` → `EpisodeSeedWrapper.step(index)` → `SpineRLEnv.step(index)`.
   Die Hüllen reichen den Index unverändert weiter.
   `SpineRLEnv` übergibt ihn an den Simulationsthread und wartet auf die nächste
   Entscheidungsanfrage oder das Episodenende.
   Diese nächste Anfrage kann noch zum selben Snapshot gehören,
   wenn erst die Auswahl für ein weiteres wartendes Objekt benötigt wird.

   **Fünf Ergebnisse zurückgeben**

   `SpineRLEnv.step(index)` liefert diese fünf Angaben zurück:
   Beobachtung, Belohnung, `terminated`, `truncated` und `info`.

   Auf dem Rückweg bearbeiten die Hüllen sie so:

   - `EpisodeSeedWrapper.step()` erhöht am Episodenende den Episodenzähler.
     Eine neue Episode beginnt dadurch noch nicht; dafür ist der nächste `reset()` nötig.
     Bei einem Zeitlimit meldet die direkte Umgebung `truncated=True`.
     Für das Training setzt die Hülle stattdessen `terminated=True, truncated=False`.
     Das bedeutet einen endgültigen Fehlschlag für das Lernen, keinen erfolgreichen Fabrikabschluss.
     Der Abbruchgrund bleibt in `info`; die Hülle lässt den Reward der inneren Umgebung unverändert.
   - `_EpisodeInfo.step()` gibt Beobachtung, Reward und Endflags unverändert weiter.
     Es ersetzt nur `info` durch `{"episode_summary": ...}`.
     Während der Episode steht darin leerer Text.
     Am Ende steht darin ein JSON-Text mit den Abschlussinfos,
     der Prozess-ID `worker_pid` und der gemessenen realen Laufzeit.
   - `SubprocVectorEnv` wartet bei unserer synchronen Sammlung auf die Antworten
     aller angesprochenen Worker. Dann gibt es die Antworten gemeinsam an den Collector zurück.

   Der Collector erhält dabei **fünf getrennte Gruppen**:
   Beobachtungen, Rewards, `terminated`, `truncated` und Infos.
   Bei vier angesprochenen Workern enthält jede Gruppe vier Einträge,
   jeweils in der Reihenfolge der übergebenen Worker-Nummern.
   Jede Beobachtung behält ihre eigene Struktur mit `context`, `entities` und `candidates`.

   <details>
   <summary>Visualisierung: ein step()-Aufruf mit vier Workern</summary>

   Die äußere Methode ist `vector_env.step(indizes, worker_nummern)`.
   Daraus wird im jeweiligen Worker ein eigenes `env.step(index)`.
   Im mit `par` bezeichneten Teil arbeiten die Worker parallel:

   ```mermaid
   %%{init: {"sequence": {"useMaxWidth": true, "wrap": true, "width": 110, "height": 50, "actorMargin": 25, "messageMargin": 20, "mirrorActors": false}}}%%
   sequenceDiagram
       participant C as Collector
       participant V as Subproc<br/>VectorEnv
       participant W0 as Worker 0
       participant W1 as Worker 1
       participant W2 as Worker 2
       participant W3 as Worker 3

       C->>V: step([2, 0, 1, 2], [0, 1, 2, 3])
       par Parallel: Umgebung in Worker 0
           V->>W0: env.step(2)
           W0-->>V: Ergebnis 0
       and Umgebung in Worker 1
           V->>W1: env.step(0)
           W1-->>V: Ergebnis 1
       and Umgebung in Worker 2
           V->>W2: env.step(1)
           W2-->>V: Ergebnis 2
       and Umgebung in Worker 3
           V->>W3: env.step(2)
           W3-->>V: Ergebnis 3
       end
       Note over V: Alle vier Antworten abwarten
       V-->>C: Beobachtungen, Rewards, terminated, truncated, infos
       Note over C,V: Jede Gruppe hat einen Eintrag pro Worker
   ```

   </details>

   `reward` ist dabei ein Rückgabewert von `step()`, keine eigene Methode.
   Die Methoden der Umgebung heißen unter anderem `reset()`, `step()` und `close()`.

   **Die Erfahrungen im Puffer speichern**

   Der Collector erstellt aus jedem Worker-Schritt einen Erfahrungseintrag:
   die Beobachtung davor, den gewählten Kandidatenindex, die Belohnung,
   die Endflags und `info`. Er bündelt diese Einträge in einem `Batch`
   und speichert sie mit `buffer.add(..., buffer_ids=...)`.

   Der **Puffer** ist ein Zwischenspeicher im RAM.
   Er enthält die Erfahrungen der aktuellen Sammlung, damit REINFORCE danach daraus lernen kann.
   Tianshou liefert dafür `VectorReplayBuffer`.
   Unsere Erweiterung [`GrowingVectorReplayBuffer`](sources/SpineML/Control/RLPolicy/MonteCarlo/GrowingEpisodeBuffer.py)
   kann diesen Speicher bei Bedarf vergrößern. `create_collector()` erstellt sie so:

   ```python
   buffer = GrowingVectorReplayBuffer(worker_count)
   ```

   Bei vier Workern enthält dieses eine Pufferobjekt vier Teilpuffer.
   Worker 0 schreibt in Teilpuffer 0, Worker 1 in Teilpuffer 1 usw.
   `buffer_ids` gibt beim Speichern an, welcher Eintrag zu welchem Teilpuffer gehört.
   **Alle Teilpuffer liegen im Trainingsprozess**, nicht in den Worker-Prozessen.

   Die Einträge eines Workers bleiben in seinem Teilpuffer in ihrer Reihenfolge.
   Eine Sammlung kann dort auch mehrere nacheinander beendete Episoden enthalten.
   „Replay“ heißt hier nur: Die gespeicherten Einträge werden nach dem Sammeln zum Lernen gelesen.
   Wir mischen nicht zusätzlich alte Sammlungen aus früheren Lernphasen darunter.

   So könnte ein Zwischenschritt mit vier laufenden Episoden aussehen:

   | Teilpuffer | Beobachtung davor (`obs`) | Gewählter Index (`act`) | Belohnung (`rew`) |
   | --- | --- | ---: | ---: |
   | Puffer 0 | `obs_0` | `2` | `0.0` |
   | Puffer 1 | `obs_1` | `0` | `0.0` |
   | Puffer 2 | `obs_2` | `1` | `0.0` |
   | Puffer 3 | `obs_3` | `2` | `0.0` |

   `obs_0` bis `obs_3` stehen jeweils für die vollständige kodierte Beobachtung
   eines Workers mit `context`, `entities` und `candidates`.
   Endflags und `info` gehören ebenfalls zu den Einträgen; sie sind in der Tabelle nur weggelassen.
   **Ein Pufferplatz speichert einen Entscheidungseintrag, nicht eine ganze Episode.**

   **Warum speichern wir `obs_next` nicht zusätzlich?**

   `obs` ist die Beobachtung vor einem `step()`-Aufruf.
   `obs_next` wäre die danach zurückgegebene Beobachtung.
   Beispiel mit zwei aufeinanderfolgenden Schritten desselben Workers:

   | Schritt | Gespeichertes `obs` | Gespeicherte Aktion | Danach erhaltene Beobachtung |
   | --- | --- | ---: | --- |
   | 1 | `S0` | `2` | `S1` |
   | 2 | `S1` | `0` | `S2` |

   Nach Schritt 1 erhält der Collector `S1` und verwendet es für die nächste Auswahl.
   Im nächsten Eintrag wird `S1` dann als `obs` gespeichert.
   Mit `ignore_obs_next=True` speichern wir `S1` nicht noch ein zweites Mal
   als `obs_next` im ersten Eintrag. Das spart RAM.
   **Der Collector und das Netz erhalten die nächste Beobachtung trotzdem.**

   Nach dem Episodenende gibt es keine weitere Aktion dieser Episode.
   Unser REINFORCE-Verfahren braucht aber auch dort kein separat gespeichertes `obs_next`:
   Es berechnet Returns aus Belohnungen und Endflags und lernt mit
   der gespeicherten Beobachtung, Aktion und dem Return.

   **Was bedeutet „Growing“?**

   Bevor die Plätze eines Teilpuffers aufgebraucht sind, verdoppelt unser Code
   die Kapazität aller Teilpuffer und übernimmt die bisherigen Einträge.
   Dadurch bleiben auch die frühen Entscheidungen einer langen Episode erhalten.
   Dafür muss genügend freier RAM vorhanden sein; „mitwachsend“ heißt nicht „unbegrenzt“.

   Auswählen, `step()` ausführen und Speichern wiederholen sich bis zum Sammelziel.
   Wenn weitere Episoden benötigt werden, startet der Collector beendete
   Umgebungen mit `reset()` erneut.

4. **Trainer → REINFORCE: Returns berechnen.**

   Sobald insgesamt genügend vollständige Episoden gesammelt sind,
   beginnt der Lernteil desselben `trainer.execute_epoch()`-Aufrufs.
   Vier angeforderte Episoden bei vier Workern sind weiterhin vier insgesamt,
   nicht vier pro Worker und damit 16.

   Tianshou ruft intern
   `Reinforce.update(buffer=..., batch_size=..., repeat=1)` auf.
   Der Algorithmus liest mit `buffer.sample(0)` **alle belegten Einträge
   aus allen Worker-Teilpuffern**. Die `0` bedeutet hier „alle Einträge“,
   nicht „keine Einträge“. Leere Reserveplätze werden nicht gelesen.

   `repeat=1` bedeutet: einmal über diese Sammlung lernen.
   Das kann viele Minibatches und damit viele Gewichtsänderungen bedeuten.

   Zuerst erhält jeder Eintrag einen **Return**.
   Das ist die Summe der Belohnungen ab diesem Eintrag bis zum Episodenende.
   Bei uns wird mit `gamma=1` nichts zeitlich abgewertet.
   Weil nur am Ende eine Belohnung vergeben wird, gilt zum Beispiel:

   ```text
   Gespeicherte Belohnungen: [0,   0,   0.8]
   Zusätzlich berechnete Returns: [0.8, 0.8, 0.8]
   ```

   Die ursprünglichen Belohnungen werden nicht durch `0.8` ersetzt.
   Die Returns kommen als zusätzliche Angaben hinzu.
   **Erst nach dieser Berechnung werden die Einträge gemischt.**

5. **REINFORCE → Policy → Actor: den Loss eines Minibatches berechnen.**

   Tianshou mischt die vorbereiteten Einträge und teilt sie mit `batch.split(...)`
   in kleinere Gruppen auf. Diese Gruppen heißen **Minibatches**.
   `batch_size` gibt ihre gewünschte Eintragszahl an, nicht die Pufferkapazität.

   Ein konkretes, erfundenes Beispiel:

   - Bei der Datensammlung war ein Roboter leer.
   - Er hat Kandidat `1`, „Job 2 aufnehmen“, gewählt.
   - Seine Beobachtung, die angebotenen Kandidaten und die gewählte Nummer `1` wurden gespeichert.
   - Die Episode endete mit Reward `0.8`. Dieser Eintrag erhält also Return `0.8`.

   Beim Lernen wird die Aktion **nicht noch einmal in Salabim ausgeführt**.
   Tianshou ruft `policy(minibatch)` auf und gibt dem Actor die gespeicherten Beobachtungen.
   Das Netz berechnet damit erneut seine Auswahlwahrscheinlichkeiten.
   Die Frage für diesen Eintrag lautet:
   **„Wie wahrscheinlich ist mit den jetzigen Gewichten die damals gewählte Aktion?“**

   Für unsere gespeicherte Beobachtung könnten die aktuellen Wahrscheinlichkeiten so aussehen:

   | Kandidatenindex | Damals angebotene Aktion | Aktuelle Wahrscheinlichkeit |
   | --- | --- | ---: |
   | `0` | Job 1 aufnehmen | `60 %` |
   | `1` | Job 2 aufnehmen — damals gewählt | **`30 %`** |
   | `2` | Warten | `10 %` |

   Im Eintrag steht die gewählte Nummer `1`.
   REINFORCE verwendet deshalb die **`30 %`** und den Return **`0.8`**.
   Es verwendet nicht die `60 %` der anderen Aktion und ersetzt die gespeicherte
   Wahl auch nicht durch einen neu gezogenen Index.

   Daraus wird ein **Loss-Beitrag** berechnet. Ein Loss ist die Rechengröße,
   aus der das Netz sein Lernsignal bekommt. Er ist nicht die Produktionsbelohnung.
   Die REINFORCE-Regel für einen Eintrag lautet:

   ```text
   Loss-Beitrag = -Return * ln(Wahrscheinlichkeit der gespeicherten Aktion)
   ```

   Für unser Beispiel ist das `-0.8 * ln(0.30)`. Die Teile bedeuten:

   - `0.8` ist der Return der Episode. Er gewichtet den Lernbeitrag dieser Entscheidung.
   - `0.30` ist die jetzige Wahrscheinlichkeit der damals gewählten Aktion,
     nicht deren Index `1`.
   - `ln` ist der natürliche Logarithmus. Damit kann die Lernregel aus der
     Wahrscheinlichkeit einen Gradienten berechnen. Es wird nicht durch die
     zufällig gezogene ganze Kandidatennummer gerechnet.
   - Das Minus übersetzt unser Ziel in einen Loss: Wir wollen den erwarteten
     Return möglichst groß machen, während Adam einen Loss möglichst klein machen soll.

   Die [REINFORCE-Erklärung von PyTorch](https://docs.pytorch.org/docs/stable/distributions.html#score-function)
   beschreibt diese Lernregel ebenfalls.

   Konkret gilt `ln(0.30) ≈ -1.204` und damit
   `-0.8 * (-1.204) ≈ 0.963`.
   Bei gleichem positivem Return `0.8` sieht der Vergleich so aus:

   | Wahrscheinlichkeit derselben gespeicherten Aktion | Loss-Beitrag |
   | --- | ---: |
   | `10 %` | `1.842` |
   | `30 %` | `0.963` |
   | `60 %` | `0.409` |

   Wird diese Aktion wahrscheinlicher, wird ihr Beitrag kleiner.
   Ein positiver Return liefert so ein Lernsignal zugunsten der gewählten Aktion.
   Bei einem negativen Return zeigt das Signal in die andere Richtung.

   Der Wert `0.963` ist keine neue Belohnung und keine Produktionskostenkennzahl.
   REINFORCE mittelt die Beiträge aller Einträge zum **Loss des Minibatches**.
   Daraus werden im nächsten Schritt die Gradienten berechnet.
   Die Endbelohnung bewertet trotzdem nur die ganze Episode.
   Sie beweist nicht, dass jede einzelne Aktion darin die beste war.

6. **REINFORCE → Optimierer → Actor: die Gewichte ändern.**

   REINFORCE gibt den berechneten Loss mit `self.optim.step(loss)`
   an Tianshous Optimierer-Anbindung weiter.
   Diese führt die folgenden Schritte nacheinander aus:

   - `zero_grad()` entfernt die Gradienten des vorherigen Minibatches.
     Es löscht nicht die Netzgewichte.
   - `loss.backward()` berechnet neue Gradienten.
     Sie beschreiben, wie Änderungen der Netzparameter den Loss beeinflussen.
     Die Gewichte bleiben dabei noch gleich.
   - Adam-`step()` verwendet diese Gradienten, die Lernrate und seine gespeicherten
     Rechenwerte, um die Gewichte und Biaswerte anzupassen.

   **Ein Minibatch führt hier zu einem Adam-Gewichtsupdate.**
   Der nächste Minibatch wird schon mit den aktualisierten Gewichten ausgewertet.
   Deshalb wiederholen sich Schritte 5 und 6, bis die Sammlung einmal verarbeitet ist.

   <details>
   <summary>Mathematisch: Was berechnen backward() und Adam?</summary>

   Wir betrachten nur einen Netzparameter `w`, also ein Gewicht oder einen Bias.
   `L` bezeichnet den gemeinsamen Loss des Minibatches.

   **1. Alte Gradienten leeren**

   PyTorch würde neue Gradienten sonst zu vorhandenen addieren.
   `zero_grad()` leert deshalb diese Angaben vor der neuen Berechnung.
   Ein leerer Gradient kann technisch `None` sein, nicht nur die Zahl `0`.
   Weder `w` noch Adams gespeicherte Rechenwerte werden damit gelöscht.

   **2. Die Änderung des Loss berechnen**

   `loss.backward()` berechnet die Ableitung für jeden Parameter:

   ```text
   g = ∂L / ∂w
   ```

   `g` beantwortet vereinfacht die Frage:
   „Wie verändert sich der Loss, wenn ich dieses Gewicht ein wenig verändere?“
   PyTorch verfolgt dafür die Netzberechnungen rückwärts und verwendet die Kettenregel.

   Für unseren REINFORCE-Loss mit `N` Einträgen ergibt sich:

   ```text
   g = -(1/N) * Summe_i [(Return_i / p_i) * (∂p_i / ∂w)]
   ```

   `p_i` ist die Wahrscheinlichkeit der gespeicherten Aktion von Eintrag `i`.
   Die Returns gelten dabei als feste Zahlen. `backward()` berechnet nur die
   Gradienten; es ändert noch keine Gewichte.

   **3. Mit Adam das Gewicht anpassen**

   Adam merkt sich pro Parameter zwei geglättete Verläufe:
   `m` für die bisherigen Gradienten und `v` für ihre Quadrate.
   „Geglättet“ bedeutet: Der neue Wert berücksichtigt auch vorherige Werte.
   Ein neuer Optimierer beginnt mit `m_0 = v_0 = 0`.

   Für den Gradienten `g_t` des aktuellen Minibatches rechnet Adam:

   ```text
   m_t = beta1 * m_(t-1) + (1 - beta1) * g_t
   v_t = beta2 * v_(t-1) + (1 - beta2) * g_t²

   m_hat = m_t / (1 - beta1^t)
   v_hat = v_t / (1 - beta2^t)

   w_t = w_(t-1) - alpha * m_hat / (sqrt(v_hat) + epsilon)
   ```

   - `t` zählt die Adam-Updates, nicht die Episoden.
   - `alpha` ist die Lernrate.
   - `beta1=0.9` und `beta2=0.999` legen bei uns fest, wie stark frühere Werte einfließen.
   - `m_hat` und `v_hat` gleichen aus, dass die Verläufe mit Nullen begonnen haben.
   - `epsilon=0.00000001` stabilisiert die Division.

   `m` und `v` bleiben nach dem Minibatch erhalten.
   Adam verwendet beim nächsten Update also auch die bisherige Entwicklung.
   Hier ist kein zusätzlicher Gewichtszerfall eingeschaltet: `weight_decay=0`.
   Siehe die [mathematische Adam-Beschreibung von PyTorch](https://docs.pytorch.org/docs/stable/generated/torch.optim.Adam.html).

   Ein erfundenes Beispiel für das **erste** Update eines Gewichts:
   `w_0=0.5`, `g_1=0.2`, `alpha=0.0001`.
   Nach der Startkorrektur gilt `m_hat=0.2` und `v_hat=0.04`.
   Daraus folgt ungefähr:

   ```text
   w_1 = 0.5 - 0.0001 * 0.2 / (0.2 + epsilon) ≈ 0.4999
   ```

   Adam berechnet damit eine Gewichtsänderung mit dem Ziel, den Loss zu verringern.
   Das garantiert nicht, dass der gemessene Loss nach jedem einzelnen Update
   sinkt oder jede einzelne zuvor gewählte Aktion wahrscheinlicher wird.

   </details>

7. **Trainer → Puffer: die nächste Sammlung vorbereiten.**

   Nach dem Lernteil ruft Tianshou
   `collector.reset_buffer(keep_statistics=True)` auf.
   Die Einträge der vergangenen Sammlung werden danach nicht mehr zum Lernen verwendet.

   Der Puffer wird dabei **logisch geleert**.
   Das heißt: Seine Plätze sind wieder für neue Einträge frei, die schon reservierte
   RAM-Kapazität bleibt aber bestehen. Es wird nicht jedes Mal ein neuer Puffer angelegt.

   `keep_statistics=True` behält interne Episodenstatistiken.
   Es behält nicht die alten Einträge als weiterverwendbare Lerndaten.
   Falls noch Episoden fehlen, startet der nächste `trainer.execute_epoch()`-Aufruf
   eine neue Sammlung mit den nun aktualisierten Gewichten.

### Wiederholungen innerhalb der Abfolge

Die Reihenfolge lässt sich in vier Teile zusammenfassen:

1. **Schritt 1:** Eine Sammlung starten.
2. **Schritte 2 und 3:** Indizes auswählen, `step()` aufrufen und Ergebnisse speichern.
   Das wiederholt sich, bis die gewünschte Episodenzahl erreicht ist.
3. **Schritte 4–6:** Returns ergänzen, Minibatches bilden und daraus lernen.
   Jeder Minibatch erhält einen Vorwärtslauf, einen Loss und ein Adam-Update.
4. **Schritt 7:** Die Sammlung logisch aus dem Puffer entfernen.

Danach beginnt der nächste Durchlauf mit den **aktualisierten Netzgewichten**.
Das wiederholt sich bis zum gesamten Episodenbudget.

### Was ist Tianshou, was ist unsere Anbindung?

Tianshou liefert die allgemeinen RL-Bausteine.
Unser Code stellt das Actor-Netz und die Verbindung zur Fabriksimulation bereit:

| Baustein | Herkunft | Aufgabe |
| --- | --- | --- |
| `OnPolicyTrainer` | Tianshou | Erst sammeln, dann lernen lassen. |
| `DiscreteActorPolicy` | Tianshou | Unseren Actor aufrufen und aus seiner Ausgabe einen Kandidatenindex ziehen. |
| `Reinforce` mit Adam | Tianshou / PyTorch | Returns, Loss und Gradienten verwenden, um die Gewichte anzupassen. |
| [`MonteCarloPolicy`](sources/SpineML/Control/RLPolicy/MonteCarlo/MonteCarloPolicy.py) | Eigener Code | Das trainierbare Actor-Netz auf CUDA. |
| [`CompleteEpisodeCollector`](sources/SpineML/Control/RLPolicy/MonteCarlo/ReinforceTrainingComponents.py) | Erweiterung von Tianshous `Collector` | Neue Episoden sammeln und auf vollständige Speicherung prüfen. |
| `SubprocVectorEnv` | Tianshou | Worker-Prozesse starten und deren Umgebungen bedienen. |
| [`GrowingVectorReplayBuffer`](sources/SpineML/Control/RLPolicy/MonteCarlo/GrowingEpisodeBuffer.py) | Erweiterung von Tianshous `VectorReplayBuffer` | Entscheidungseinträge je Worker speichern und bei Bedarf mehr RAM-Plätze anlegen. |
| [`SpineRLEnv`](sources/SpineML/Control/RLPolicy/Shared/SpineRLEnv.py) | Eigener Code | Unsere Salabim-Simulation über Gymnasium-Methoden bedienen. |
| [`EpisodeSeedWrapper`](sources/SpineML/Control/RLPolicy/Shared/TrainingSetup.py) und [`_EpisodeInfo`](sources/SpineML/Control/RLPolicy/MonteCarlo/ReinforceTrainingComponents.py) | Eigene Gymnasium-Hüllen | Seeds auswählen, Episoden zählen und Abschlussinfos mit Laufzeit bereitstellen. |

### Abschluss und gespeicherte Dateien

Vor dem Lernen schreibt das Programm die Einstellungen nach `manifest.json`.
Nach einem erfolgreichen Training speichert es das Actor-Netz und seinen Aufbau
in `model.pt`. Die Abschlusszahlen stehen in `training_report.json`.

Bei einer Unterbrechung mit `Strg+C` versucht es ebenfalls,
den aktuellen Vorhersage-Netzstand und einen Unterbrechungsbericht zu speichern.
Für die Wiederaufnahme zählt aber weiterhin der letzte vollständige
`training_checkpoint.pt` mit dem zugehörigen Manifest.
Ein Export allein enthält nicht den vollständigen Zustand zum Weiterlernen.
Bei anderen Fehlern während des Lernens wird ein Fehlerbericht geschrieben.

Am Ende ruft `MonteCarloModel.learn()` im `finally`-Block `collector.close()` auf.
So werden die Worker-Umgebungen nach dem Lernen und auch bei einem Fehler geschlossen.

### Zugehörige Code-Dateien

- [`ReinforceTrainingComponents.py`](sources/SpineML/Control/RLPolicy/MonteCarlo/ReinforceTrainingComponents.py):
  `create_algorithm()`, `create_collector()` und `create_trainer()` verbinden
  Lernalgorithmus, Sammler und Trainer.
- [`MonteCarloModel.py`](sources/SpineML/Control/RLPolicy/MonteCarlo/MonteCarloModel.py):
  `learn()` wiederholt die Sammlung und die anschließende Lernphase.

<a id="mitgelieferte-modelle"></a>

## Mitgelieferte Modelle und Entwicklungsstände

Die folgenden Angaben stammen aus den jeweiligen gespeicherten Berichten.
Die Netzgewichte und Manifeste werden durch die Zusammenfassung der Dokumentation nicht geändert.

| Modellordner | Dokumentierter Stand |
| --- | --- |
| [`mc_masked_baseline_1000`](trained_models/monte-carlo/mc_masked_baseline_1000) | 1.000 Episoden und 500 Sammlungen mit je zwei Episoden. Ein Actor-Kopf, feste Wartemaske und Return-Baseline `past-total-return`; beide Wartegewichte null. Diesen passenden Stand verwendet die Weboberfläche für die Mischproduktionsfabrik. |
| [`mc_201`](trained_models/monte-carlo/mc_201) | Früherer Lauf mit 1.000 Episoden: 993 reguläre Abschlüsse und sieben Zeitlimits. Kein Nachweis für eine bessere Steuerung; diese Zahlen gehören zum Training. |

Für `mc_masked_baseline_1000` wurden nach 1.000 Episoden auf den
**Entwicklungs-Seeds 41 und 42** jeweils 24 von 24 Jobs beendet:

| Netzauswahl | Mittlere Gesamtkosten über diese beiden Entwicklungsfälle |
| --- | ---: |
| Deterministisch | 10,637 |
| Stochastisch, Policy-Seed 501 | 11,265 |

Das sind Entwicklungsprüfungen, kein unabhängiger Abschlussvergleich auf den Seeds 91–100.
Die Wirkung der festen Wartemaske ist im Ergebnis enthalten und darf nicht als
reiner Lerneffekt der Netzgewichte ausgegeben werden.
Dateien und Einstellungen stehen unmittelbar bei den Netzen, etwa im
[Manifest](trained_models/monte-carlo/mc_masked_baseline_1000/manifest.json)
und [Trainingsbericht](trained_models/monte-carlo/mc_masked_baseline_1000/training_report.json).
Zum Anwenden oder Fortsetzen weiterhin die dazugehörigen Dateien gemeinsam verwenden.

<a id="historische-trainingsversuche"></a>

## Frühere Trainingsversuche und ihre Grenzen

Die folgenden kleinen Versuche gehören zur Entwicklung vom Dezember 2026.
Sie sind keine Live-Anzeige und keine Empfehlung, diese alten Abläufe erneut zu starten.
Alle vollständigen ursprünglichen Berichte bleiben im externen Dokumentationsarchiv erhalten.
Die zentrale README enthält ihre wesentlichen Ergebnisse; wiederholte
Installationsanleitungen und erzeugte Spaltenlisten werden nicht mehrfach geführt.

Die stochastischen Kostenmittel der folgenden Tabelle gehören zu den
Entwicklungs-Seeds 41 und 42 mit Policy-Seed 501. Ein kurzer deterministischer
Diagnoseverlauf liefert dagegen noch keine vollständigen Produktionskosten.

| Versuch | Umfang und damaliger Befund |
| --- | --- |
| Gamma `1` gegen `0.999` | Vier Episoden je Variante, 48 Adam-Schritte. Stochastische Kostenmittel `17.1529` gegen `16.4710`. Beide deterministischen Präfixe gaben 24 Jobs frei und wählten danach 176-mal `wait_main_robot`, ohne Jobabschluss. Das belegt keine Lösung des Warteproblems durch Gamma. |
| Return-Baseline | Zwölf Episoden je Variante, 148 Adam-Schritte. Ohne Baseline `16.0444`, mit `past-episode-mean` `16.4306`. Deterministisches Warten blieb bestehen; die kleine Prüfung zeigte keinen überzeugenden Gesamtnutzen dieser damaligen Variante. |
| Konstanter Warteabzug `0.0001` | Zwölf Episoden. Stochastisches Kostenmittel von `16.044357` auf `17.260220` gestiegen, also um etwa 7,58 %. Das deterministische Warten verlagerte sich vom Job zum Hauptroboter; die Diagnosepräfixe beendeten keine Jobs. |
| Progressiver Warteabzug | Grundbetrag `0.0001`, Multiplikator höchstens zehn pro Wartefolge desselben Objekts. Stochastisches Mittel `14.988773` statt `17.260220` im konstanten Pilot, rund 13,16 % niedriger. Deterministische vollständige Prüfungen erreichten trotzdem das Zeitlimit: Seed 41 mit 9/24, Seed 42 mit 0/24 fertigen Jobs. |

Ein kleiner Vorversuch mit einem Netz-Seed ist kein belastbarer Langzeitvergleich.
Auch ein günstigeres stochastisches Mittel beweist weder eine verlässliche
deterministische Steuerung noch allgemeine Überlegenheit.
Der damals diskutierte feste 50-Episoden-Vergleich der Warteabzüge wurde nicht gestartet.

**Lernbaseline und Heuristikreferenz sind verschiedene Dinge.**
Die Lernbaseline zieht einen Vergleichswert aus früheren Trainingsepisoden
vom Return ab. Dieser Wert bleibt während einer Sammlung und ihrer Minibatches fest;
die aktuelle Sammlung beeinflusst erst die nächste.
`past-total-return` berücksichtigt dabei auch Zwischenrewards.
Die Standardheuristik-Läufe liefern dagegen die Zeitreferenzen und die
Simulationszeitgrenze; sie sind keine solche Return-Baseline.

<a id="historischer-1000er-plan"></a>

### Frühere 1.000er-Planung und heutiges Webprofil

Die frühere Übergabe plante lange Versuche mit progressivem Warteabzug.
Die damaligen Anforderungen an Episodenprotokolle, Sammlungsprotokolle,
100er-Zwischenstände und Entwicklungsprüfungen sind inzwischen umgesetzt.

Das **heutige Webprofil ist davon zu unterscheiden**:
1.000 Episoden, Gamma 1, `past-total-return`, Kostenreward `terminal_cost`
und eine feste Wartemaske. `training_wait_weight` und `voluntary_wait_penalty`
sind null. Das Netz lernt also nicht mit der progressiven Strafe aus dem alten Pilotplan.
Die Einzelheiten des heutigen Betriebs stehen unter
[Wenn ein neues Netz trainiert werden muss](#wenn-ein-neues-netz-trainiert-werden-muss).

<a id="pufferabsicherung-und-pilot"></a>

### Pufferabsicherung und Pilot

Die gemeinsame Absicherung betrifft Generator, Policy und Bridge:
Ablegen und Verarbeiten reservieren tatsächlich benötigte Zielkapazität vor
der Zustellung. Während der Verarbeitung hält die Maschine ihre Ausgabereservierung.
Bereits vorgemerkte Aktionen reduzieren die verfügbare Kapazität im kopierten
Snapshot sofort. Bei Ankunft wird die Reservierung entfernt, damit der Job nicht
doppelt gezählt wird; eine beliebige Zustandsmeldung entfernt sie nicht einfach.
Eine neue Aktionsanforderung kann verbliebene eigene Reservierungen aufräumen.

Die Bridge prüft den vollständigen Aktionssatz vor der Zustellung.
Ungültige Sätze führen zu einem Fehler, nicht zu einer heimlich ersetzten Route.
Eine Pick-Prüfung reserviert aber nicht schon jeden späteren Ablageplatz.
Diese Absicherung ist deshalb **keine allgemeine Garantie gegen Deadlocks**.

Beim damaligen erneuten Test unveränderter Pilotgewichte wurden auf beiden
Entwicklungs-Seeds 21 von 24 Jobs vor dem Zeitlimit beendet.
Auf Seed 42 schafften Standardheuristik und Zufallssteuerung dagegen 24/24 Jobs
nach 774 beziehungsweise 964 simulierten Stunden.
Unvollständige Teilkosten sind mit diesen vollständigen Läufen nicht als fairer
Kostenmittelwert vergleichbar.

Der anschließend frisch gestartete Pilot war auf 24 Episoden geplant und wurde
auf Wunsch bei **20 gespeicherten Episoden, zehn Sammlungen und 246 Adam-Schritten**
gestoppt. Er ist nicht als abgeschlossener 24er-Pilot zu lesen.
Die letzte vollständig beobachtete deterministische Prüfung bei Episode 16,
Seed 41, beendete 0/24 Jobs und wählte 1.570-mal `wait_main_robot`.
Ein gesonderter Diagnoseeingriff mit fünf erzwungenen Pick-Entscheidungen
konnte 24/24 Jobs beenden. Das war eine manuelle Intervention in einen
nachgespielten Verlauf, keine Leistung der unveränderten trainierten Policy.

Die damalige Zeitgrenze von 1.622 Stunden entstand aus zehn vollständigen
Heuristikläufen mit Endzeiten zwischen 715 und 811 Stunden:
`ceil(811 × 2) = 1622`. Nach späterer Pufferabsicherung wurde lokal auch
eine Grenze von 1.570 Stunden kalibriert.
Neue Läufe kalibrieren neu; alte Netze und Wiederaufnahmen behalten ihren gespeicherten Kontext.
Details stehen unter [Kalibrierung und Seeds](#kalibrierung-und-seeds).

<a id="gesamtkosten-und-fruehere-rewardvarianten"></a>

### Gemeinsame Gesamtkosten und frühere Rewardvarianten

Die Dokumente zur Rewardentwicklung beschrieben unterschiedliche, versionierte
Bewertungen. Sie liefern keine zusätzlichen gemessenen Rangfolgen.

Für `production_v3` lautet die gemeinsame Kostenbewertung:

```text
total_cost = P + 20 × U/N + W/D + 30 × A
```

`P` sind die globalen Produktionskosten, `U/N` ist der unfertige Jobanteil,
`W/D` der Anteil freiwilliger Wartewahlen an Entscheidungen mit Auswahl,
und `A` ist eins beim Zeitlimit, sonst null. Bei null Entscheidungen ist der
Warteanteil null. Technisch fehlgeschlagene oder fehlende Fälle ergeben keinen gültigen Gesamtmittelwert.

Beim Kostenreward lautet die Trainingsbewertung entsprechend
`P + 20 × U/N + b × W/D + 30 × A`, mit Endreward `1/(1+training_cost)`.
Das aktuelle Webprofil verwendet `b=0` und die Wartemaske.
Frühere Versuchspläne stellten auch `b=1` und `b=0.1` gegenüber;
aus solchen Plänen allein folgt noch kein Ergebnis.

Die ältere Bewertung `completion_v2` verwendete dagegen
`1 - Basisendbelohnung + 0.0001 × freiwillige Wartewahlen`.
Vergleichswerte unterschiedlicher Kostenversionen dürfen nicht zu einer Rangliste vermischt werden.
Die Zuschläge garantieren bei beliebig großen Produktionskosten keinen
mathematischen Vorrang erfolgreicher Läufe. Abschlussquote und Produktionskennzahlen
müssen deshalb zusätzlich zu den Gesamtkosten berichtet werden.

<a id="run-201-historischer-abschluss"></a>

### Run 201: historischer Abschluss

Der frühere Lauf `mc_201` wurde am **21. Dezember 2026 um 01:53 MEZ**
mit 1.000 Episoden abgeschlossen: 993 regulär, sieben am Zeitlimit,
500 Sammlungen und 12.961 Gradientenupdates.
Er verwendete Gamma 1, keine Return-Baseline, keinen Warteabzug und
eine gespeicherte Simulationszeitgrenze von 1.622 Stunden.

Die alten Statusaufnahmen mit zwölf beziehungsweise 38 Episoden beschreiben
frühere Zwischenstände, nicht den Abschluss.
Die Trainingszahlen sagen nicht, wie gut die Steuerung auf unangetasteten Testfällen ist.

Der damalige stochastische Auswertungsplan sah zehn Simulations-Seeds 91–100
mit drei Policy-Seeds 501–503 vor: 30 Netzläufe plus je zehn Läufe mit Zufall
und Standardheuristik, zusammen 50 Läufe.
Zuerst sollten die Policy-Wiederholungen je Simulations-Seed gemittelt werden,
danach die zehn Simulations-Seeds gleichgewichtet.
Dieser historische Plan ist nicht der heutige deterministische Vierervergleich
mit optimierter Heuristik in der Weboberfläche.

<a id="historische-vergleichsplaene"></a>

### Frühere Vergleichspläne

Ein noch älterer Plan sollte fünf separat trainierte Netze mit einer
Simulationszeitgrenze von 10.000 Stunden vergleichen.
Der Pilot verwendete Seeds 61 und 62; für einen anschließenden Hauptvergleich
waren 61–80 vorgesehen. Der erste Pilot wurde technisch gestoppt,
bevor der erste Seed vollständig ausgewertet war.
Daraus ergibt sich keine abgeschlossene Rangfolge der fünf Netze.

Heute verwendet die normale Weboberfläche stattdessen **eine passende fertige
Netzsteuerung** sowie Zufall, Standardheuristik und optimierte Heuristik.
Es wird beim Ansehen oder Vergleichen kein Netz trainiert.
Den aktuellen Ablauf beschreibt [Vergleichsergebnisse im Browser ansehen](#vergleichsergebnisse-im-browser-ansehen).

Alle hier zusammengefassten Originalnotizen, Protokolle und erzeugten Spaltenlisten
wurden unverändert außerhalb des Projekts archiviert. Sie sind keine zusätzlichen
Programmdateien oder Startvoraussetzungen. Im Projekt bleibt diese README die
zentrale Markdown-Dokumentation; die verlinkte SVG-Datei bleibt als Diagramm erhalten.
