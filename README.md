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
Ein Fabrikwechsel allein startet kein Training.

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

  - [1. Grundidee](#was-lernt-reinforce)
  - [2. Beobachtung und Aktionsauswahl](#kandidaten-beobachtung-und-aktionsmaske)
  - [3. RL-Umgebung, Belohnung und Seeds](#reward-und-episodenende)
  - [4. Trainingsablauf](#zusammenspiel-von-trainer-netz-und-rl-umgebung)
  - [5. Trainieren, speichern und vergleichen](#vergleichsergebnisse-im-browser-ansehen)
  - [6. Ergebnisse und Grenzen](#mitgelieferte-modelle)
  - [Entwicklungsgeschichte (optional)](#anhang-entwicklungsgeschichte)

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

| Bereich                                                                                                 | Verantwortung                                                                                             |
| ------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------- |
| [apps/web_app.py](sources/apps/web_app.py)                                                               | Gemeinsame Weboberfläche für Fabrikauswahl, Heuristikoptimierung, Netztraining und Steuerungsvergleich. |
| [tools](sources/tools)                                                                                   | Die beiden normalen Startprogramme: Weboberfläche und Simulation mit Visualisierung.                     |
| [apps/_internal](sources/apps/_internal)                                                                 | Interne Helfer für Websitzung, Optimierung, Netztraining und Vergleich.                                  |
| [Configuration](sources/SpineML/Configuration)                                                           | Fabrik, Produkte, Operationen, Werkzeuge und Aufträge beschreiben.                                       |
| [Simulation](sources/SpineML/Simulation)                                                                 | Jobs, Roboter und Maschinen als Salabim-Prozesse ausführen und Laufzeitdaten ändern.                    |
| [SimulationInterface](sources/SpineML/SimulationInterface)                                               | Zustandsdaten und Entscheidungen zwischen Simulation und Policy austauschen.                              |
| [GlobalEvaluation](sources/SpineML/GlobalEvaluation)                                                     | Produktionskennzahlen zu einer globalen Bewertungszahl zusammenfassen.                                    |
| [Control/ActionGeneration](sources/SpineML/Control/ActionGeneration)                                     | Technisch mögliche Aktionen einschließlich Pick-Priorität erzeugen.                                    |
| [Control/RandomPolicy](sources/SpineML/Control/RandomPolicy)                                             | Ohne Aktionsscores zufällig unter den angebotenen Nicht-Warteaktionen wählen.                           |
| [Control/HeuristicPolicy](sources/SpineML/Control/HeuristicPolicy)                                       | Einzelne Kandidaten mit lokalen Gewichten bewerten und daraus heuristisch auswählen.                     |
| [Control/HeuristicPolicy/WeightOptimization](sources/SpineML/Control/HeuristicPolicy/WeightOptimization) | Lokale Gewichtssätze durch Simulationsläufe vergleichen und verbessern.                                 |
| [SimulationExecution](sources/SpineML/SimulationExecution)                                               | Modelle laden und Simulationen einzeln oder parallel ausführen.                                          |
| [Control/RLPolicy](sources/SpineML/Control/RLPolicy)                                                     | Neuronale Aktionsauswahl, RL-Umgebung und gespeicherte Modelle bereitstellen.                             |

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

| Attribut        | Was wird beim Erzeugen gespeichert?                              |
| --------------- | ---------------------------------------------------------------- |
| `layout`      | Das Layout, in dem der Job produziert wird.                      |
| `scenario`    | Das Szenario mit den Produktionsaufträgen.                      |
| `order`       | Der Auftrag dieses Jobs.                                         |
| `number`      | Der Jobindex innerhalb des Auftrags: `0` bis `quantity - 1`. |
| `store_start` | Der Startlager-Store.                                            |
| `bridge`      | Die Verbindung zur Steuerung.                                    |

##### Freigabe, Standort und Abschluss

| Attribut             | Startwert           | Bedeutung                                        | Wer ändert den Wert und wann?                                                                                                                                                        |
| -------------------- | ------------------- | ------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `released`         | `False`           | Freigabeaktion übernommen.                      | `release_job` setzt `True`, bevor der Job bis zur Freigabezeit wartet und ins Startlager gelangt.                                                                                 |
| `queue_priority`   | `0.0`             | Pick-Teilwert und Sortierwert im Store.          | Der [Generator](#berechnung-der-pick-priorität) berechnet den Wert für jeden Pick. Roboter oder Maschine speichern ihn bei der Ausführung. Die Zufallspolicy setzt ihn auf `0.0`. |
| `location`         | `"start_storage"` | Zuletzt gespeicherte Ortskennung.                | Job, Roboter und Maschine aktualisieren sie bei vorgesehenen Ablage- und Aufnahmeschritten; Einschränkungen siehe unten.                                                             |
| `completed_time`   | `None`            | Abschlusszeit für Terminbewertung und Makespan. | `SimRobotMain` ruft `mark_finished()` nach dem Absenken zum Endlager auf, noch vor der letzten Einlagerungszeit und `to_store()`.                                               |
| `due_state`        | `None`            | Abschließender Terminstatus.                    | `complete_job` liefert `"late"` bei `completed_time > latest_end_time`, sonst `"on-time"`. Genau an der Deadline gilt der Job als pünktlich.                                 |
| `process_finished` | `False`           | Jobprozess beendet.                              | Eine Abschlussaktion mit `finish_process=True` setzt das Flag. Der `SimCompletionWatcher` prüft es.                                                                              |

- **Pick-Auswahl:** Entnommen wird genau der von der Policy ausgewählte Job.
  Die Heuristik verwendet `queue_priority` als einen ihrer Teilwerte.
- **Store-Sortierung:** `to_store(..., priority=job.queue_priority)` ordnet
  kleinere Werte weiter vorn ein. Das bestimmt nicht die Reihenfolge der
  Ablageaktionen. Zwischen Picks wird der gespeicherte Wert nicht neu berechnet.
- **Grenze von `location`:** Der Anfangswert gilt schon vor der Freigabe.
  Beim Pick aus dem Maschinenausgang aktualisiert `SimRobotCorridorArm`
  ihn nicht; bis zur nächsten Ablage kann die vorige Store-Kennung stehen.

##### Produktzustand und nächste Verarbeitung

| Attribut               | Startwert          | Bedeutung                                           | Wer ändert den Wert und wann?                                                                                                                                |
| ---------------------- | ------------------ | --------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `processing_state`   | `"unconfigured"` | Aktueller Produkttyp, etwa `"Blank A"`.           | `release_job` setzt den Startprodukttyp. Nach Erfolg setzt die Maschine den Ausgangsprodukttyp der Operation; bei Defekt bleibt der bisherige Typ erhalten. |
| `selected_operation` | `None`           | Gewähltes `OperationType`-Objekt.                | Job oder Roboter übernehmen die Auswahl aus der Aktion der Steuerung.                                                                                        |
| `selected_machine`   | `None`           | Gewähltes `Machine`-Objekt als Bearbeitungsziel. | Job oder Roboter übernehmen die Auswahl aus der Aktion der Steuerung.                                                                                        |

- **Auswahl zurücksetzen:** Nach jeder Bearbeitung setzt die Maschine beide
  Auswahlfelder auf `None`. Herabstufung, Ausschuss und der Transport zum
  Endlager löschen die Auswahl ebenfalls.
- **Produktzustand bei Defektaktionen:** Nacharbeit setzt
  `processing_state` auf `defect_product_state_before`. Herabstufung setzt
  ihn auf `defect_product_state_target`. Eine Ausschussaktion ändert den
  Produkttyp nicht.

##### Qualität und Herabstufung

| Attribut                   | Startwert    | Bedeutung                                                                 | Wer ändert den Wert und wann?                                                                                                |
| -------------------------- | ------------ | ------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| `general_state`          | `"intact"` | Qualität: `"intact"`, `"defect"` oder `"scrap"`.                   | Erfolg oder Herabstufung setzen `"intact"`, `mark_defective()` setzt `"defect"`, Ausschuss setzt `"scrap"`.           |
| `downgraded`             | `False`    | Herabgestuft statt normal weiterbearbeitet.                               | `downgrade_product` setzt `True`. Danach wird der Job zum Endlager transportiert.                                         |
| `downgrade_product_type` | `None`     | Übernommenes `ProductType`-Objekt, gegebenenfalls ein Zwischenprodukt. | Die Aktion liefert die Typ-ID des vorgesehenen Operationsergebnisses. Die Bridge löst sie auf; der Job speichert das Objekt. |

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

| Attribut                        | Startwert | Bedeutung                                                     | Wer ändert den Wert und wann?                                                                                                                          |
| ------------------------------- | --------- | ------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `defect_detected_time`        | `None`  | Zeitpunkt des letzten Defekts.                                | `mark_defective()` speichert `env.now()`.                                                                                                           |
| `defect_operation`            | `None`  | Fehlerhafte Operation als Objekt.                             | Die Maschine übergibt sie an `mark_defective()`.                                                                                                     |
| `defect_machine`              | `None`  | Verursachende konfigurierte Maschine.                         | Die Maschine übergibt sie an `mark_defective()`.                                                                                                     |
| `defect_product_state_before` | `None`  | Eingangsprodukttyp der fehlerhaften Operation.                | Die Maschine übergibt `operation.consumes_product_type.name`; Nacharbeit setzt diesen Produktzustand.                                                |
| `defect_product_state_target` | `None`  | Vorgesehener Ausgangsprodukttyp der Operation.                | Die Maschine übergibt `operation.produces_product_type.name`; Herabstufung setzt diesen Produktzustand.                                              |
| `defect_severity`             | `None`  | Schweregrad des letzten Defekts.                              | Die Maschine übergibt den gezogenen Wert ab `0.001`.                                                                                                 |
| `defect_recovery_strategy`    | `None`  | Nacharbeit, Herabstufung oder Ausschuss.                      | Job oder Main-Roboter speichern die gewählte Strategie. Ein neuer Defekt löscht sie; eine erfolgreiche Bearbeitung löscht eine Nacharbeitsstrategie. |
| `recovery_in_progress`        | `False` | Nacharbeit gewählt oder laufend.                             | Job oder Main-Roboter setzen `True`. Nach der Bearbeitung wird es wieder `False`, auch bei erneutem Defekt.                                         |
| `defect_count`                | `0`     | Anzahl erkannter Defekte dieses Jobs.                         | Jeder Aufruf von `mark_defective()` erhöht den Wert um `1`.                                                                                        |
| `rework_count`                | `0`     | Anzahl gewählter, nicht zwingend erfolgreicher Nacharbeiten. | Der Job zählt jede Nacharbeitsaktion; der Main-Roboter zählt die Übernahme nur ohne bereits gespeicherte Nacharbeitsstrategie.                       |
| `scrap_count`                 | `0`     | Anzahl empfangener Ausschussaktionen.                         | Jede Aktion `job_scrap` erhöht den Wert um `1`.                                                                                                    |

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

| Seite                  | Aufgabe                                                                                          |
| ---------------------- | ------------------------------------------------------------------------------------------------ |
| Simulationskomponenten | Zustände ändern, Aktionen anfordern und empfangene Aktionen ausführen.                        |
| Policy                 | Aus einer `PolicyObservation` eine `PolicyDecision` mit den ausgewählten Aktionen erzeugen. |
| Bridge                 | Beobachtungen zusammenstellen, die Policy aufrufen, IDs auflösen und Aktionen zustellen.        |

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

| ID-Angabe                                   | Was bezeichnet sie?                                                                      |
| ------------------------------------------- | ---------------------------------------------------------------------------------------- |
| `selected_machine_id: "Near basic"`       | Die konfigurierte Maschine, die für die Bearbeitung ausgewählt wurde.                  |
| `target_id: "SimMachine:Near basic:left"` | Die ausführende Maschinenkomponente, wenn eine Aktion an diese Maschine geschickt wird. |
| `target_store_id: "Near basic in"`        | Den Eingangspuffer, in dem ein Job abgelegt oder aus dem er aufgenommen werden soll.     |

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

| Feld                                                        | Inhalt                                                                                                                          |
| ----------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| `time`, `state_version`                                 | Aktuelle Simulationszeit und Version der gemeldeten Zustandsänderungen.                                                        |
| `simulation_object_states_by_id`                          | Zustände aller registrierten aktionsfähigen Komponenten, einschließlich ihrer Store-/Jobdaten und `is_waiting_for_action`. |
| `configuration_model`                                     | ID-basierte Konfiguration von Layouts, Korridoren, Maschinen, Operationen, Produkt- und Werkzeugtypen.                          |
| `remaining_routes_by_job_id`                              | Aktuell vorbereitete technische Rest-Routen je Job mit Operationsfolge, Maschinenfolge und beiden Restanzahlen.                 |
| `policy_trigger_event_ids`, `policy_trigger_sender_ids` | IDs der auslösenden Triggergruppe und ihrer Sender, wenn diese Gruppe übergeben wurde.                                        |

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

| Konkrete Policy                                                                        | Aktionsauswahl                                                                                                                                       |
| -------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| [`HeuristicPolicy`](sources/SpineML/Control/HeuristicPolicy/HeuristicPolicy.py)       | `LocalHeuristicActionEvaluator` berechnet die Scores; `HeuristicActionSelector` wählt anhand dieser Scores aus.                                 |
| [`RandomPolicy`](sources/SpineML/Control/RandomPolicy/RandomPolicy.py)                | Wählt gleichverteilt zufällig unter Nicht-Warteaktionen. Warten ist nur der Fallback; ausgewählte Picks erhalten die neutrale Priorität `0.0`. |
| [`RLSimulationPolicy`](sources/SpineML/Control/RLPolicy/Shared/RLSimulationPolicy.py) | Eine übergebene Entscheidungsfunktion wählt den Index eines Kandidaten. Gibt es nur einen Kandidaten, wird er standardmäßig direkt übernommen.  |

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

| Situation                                                  | `queue_priority`          |
| ---------------------------------------------------------- | --------------------------- |
| Vor oder genau an der Deadline (`r >= 0`)                | `0.5 / (1 + r)`           |
| Nach der Deadline (`r < 0`, Überfälligkeit `u = -r`) | `0.5 + 0.5 * u / (1 + u)` |

**Beispiel mit Deadline `10`:**

| Aktuelle Zeit | Restzeit `r` | Berechnung                   | `queue_priority` |
| ------------- | -------------- | ---------------------------- | ------------------ |
| `8`         | `2`          | `0.5 / (1 + 2)`            | `1 / 6 ≈ 0.167` |
| `10`        | `0`          | `0.5 / (1 + 0)`            | `0.5`            |
| `11`        | `−1`        | `0.5 + 0.5 × 1 / (1 + 1)` | `0.75`           |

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

| Bedingung                                                                               | Erzeugte Aktionen                                                                                                                                                                                                           |
| --------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `completed_time is not None` und `due_state is None`                                | `complete_job`                                                                                                                                                                                                            |
| `general_state == "defect"` und `recovery_in_progress == True`                      | `wait_job`                                                                                                                                                                                                                |
| Job defekt, keine laufende Nacharbeit und Defektschwere unter `0.001` oder ab `0.6` | `job_scrap`                                                                                                                                                                                                               |
| Job defekt, keine laufende Nacharbeit und `0.001 <= defect_severity < 0.6`            | `job_rework_on_alternative_machine` für gefundene Alternativmaschinen;`job_rework_on_defect_machine`, wenn die [Verfügbarkeitsprüfung](#nacharbeitskandidaten) erfolgreich ist;`downgrade_product` und `wait_job` |
| `released == False`                                                                   | `release_job` und `wait_job`                                                                                                                                                                                            |
| Sonst                                                                                   | `wait_job`                                                                                                                                                                                                                |

#### Main-Roboter

- **Kein Job geladen:** `create_main_robot_pick_actions()` erzeugt für jeden
  Job im Startlager und in den Main-Stores der Korridore einen
  `pick_main_robot`-Kandidaten. Dazu kommt `wait_main_robot`.
- **Job geladen:** `create_main_robot_place_actions()` prüft die folgenden
  Fälle in dieser Reihenfolge:

| Zustand des geladenen Jobs                                                      | Ziel der `place_main_robot`-Kandidaten                                               |
| ------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------- |
| Defekt; nächste Operation und Maschine bereits gespeichert                     | Arm-Eingangspuffer der gespeicherten Maschine.                                         |
| Defekt; keine solche Auswahl, aber Defektoperation und Defektmaschine bekannt   | Arm-Eingangspuffer der Defektmaschine sowie der gefundenen Alternativmaschinen.        |
| Defekt; weder diese Auswahl noch beide Defekt-IDs vorhanden                     | Kein Place-Kandidat.                                                                   |
| Nicht defekt; als Ausschuss markiert, herabgestuft oder Zielprodukttyp erreicht | Endlager.                                                                              |
| Sonst                                                                           | Arm-Eingangspuffer der jeweils nächsten Maschine aus `selectable_routes_for_job()`. |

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

| Lage der nächsten Maschine        | Ziel der `place_corridor_arm_robot`-Aktion |
| ---------------------------------- | -------------------------------------------- |
| Vom eigenen Roboter bedient        | Eingangspuffer dieser Maschine.              |
| Im selben Korridor, am anderen Arm | Eingangspuffer des anderen Korridorarms.     |
| In einem anderen Korridor          | Main-Store des aktuellen Korridors.          |

**Kapazität:** Place-Kandidaten benötigen `has_capacity == True` am Zielstore.
`wait_corridor_arm_robot` wird immer angeboten. Für defekte Jobs ohne
gespeicherte Nacharbeitsauswahl entsteht hier keine Ersatzroute aus Defektdaten.

#### Maschine

| Zustand                                                             | Erzeugte Aktionen                                                                                                |
| ------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| Kein Job geladen                                                    | `create_machine_pick_actions()`: je ein `pick_machine_job` pro Job im Eingangspuffer sowie `wait_machine`. |
| Job geladen und Ausgangspuffer hat Platz (`has_capacity == True`) | `create_machine_process_actions()`: nur `process_machine_job`.                                               |
| Job geladen und Ausgangspuffer voll                                 | `create_machine_process_actions()`: nur `wait_machine`.                                                      |

**Werkzeugvorbereitung:** Der Payload übernimmt die gewählte Operation und
Maschine und enthält `tool_setup_action`:

| Prüfung in dieser Reihenfolge                                | `tool_setup_action`                 |
| ------------------------------------------------------------- | ------------------------------------- |
| Werkzeugwechsel nötig, kein Werkzeug montiert                | `unmount_dummy_tool_and_mount_tool` |
| Werkzeugwechsel nötig, anderes Werkzeug montiert             | `unmount_and_mount_tool`            |
| Kein Werkzeugwechsel nötig, Restlebensdauer reicht nicht aus | `replace_tool_same_type`            |
| Sonst                                                         | `keep_tool`                         |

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

| Bewertungsgröße                                                                             | Berechnung des Teilwerts                                             | Gewichtsparameter (Standard)                              |
| --------------------------------------------------------------------------------------------- | -------------------------------------------------------------------- | --------------------------------------------------------- |
| [Maschinenwarteschlange](#3-maschinenwarteschlange-weniger-wartende-jobs-bevorzugen)           | `inverse_scale(Anzahl Jobs im Eingangspuffer)`                     | `defect_recovery_machine_queue_length_weight` (`0.3`) |
| [Transportzeit](#2-verarbeitungs--transport--und-lagerzeiten-kürzere-zeiten-bevorzugen)       | `inverse_scale(geschätzte Transportzeit)`                         | `defect_recovery_transport_time_weight` (`0.2`)       |
| [Werkzeugpassung](#4-werkzeugpassung-ein-bereits-montiertes-passendes-werkzeug-bevorzugen)     | Benötigter Werkzeugtyp montiert: `1`, sonst `0`                 | `defect_recovery_tool_match_weight` (`0.2`)           |
| [Werkzeugreserve](#5-werkzeugreserve-mehr-lebensdauer-im-verhältnis-zum-verbrauch-bevorzugen) | `direct_scale(verbleibende Lebensdauer / Verbrauch der Operation)` | `defect_recovery_tool_reserve_weight` (`0.2`)         |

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

| Deadline | Aktuelle Zeit                     | Endscore                           |
| -------- | --------------------------------- | ---------------------------------- |
| `10`   | `8` – vor der Deadline         | `8 / 9 ≈ 0.889`, kein Abzug     |
| `10`   | `11` – Deadline überschritten | `8 / 9 − 0.5 = 7 / 18 ≈ 0.389` |

###### Nacharbeit auf einer anderen Maschine: `job_rework_on_alternative_machine`

Dieselbe fehlerhafte Operation wird auf einer anderen geeigneten Maschine
wiederholt. Bewertet werden deren Warteschlange, Werkzeug und Werkzeuglebensdauer.

**Bewertungsgrößen und Teilwerte:**

| Bewertungsgröße                                                                             | Berechnung des Teilwerts                                                | Gewichtsparameter (Standard)                              |
| --------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------- | --------------------------------------------------------- |
| [Maschinenwarteschlange](#3-maschinenwarteschlange-weniger-wartende-jobs-bevorzugen)           | `inverse_scale(Anzahl Jobs im Eingangspuffer)`                        | `defect_recovery_machine_queue_length_weight` (`0.3`) |
| [Transportzeit](#2-verarbeitungs--transport--und-lagerzeiten-kürzere-zeiten-bevorzugen)       | `inverse_scale(geschätzte Transportzeit zur ausgewählten Maschine)` | `defect_recovery_transport_time_weight` (`0.2`)       |
| [Werkzeugpassung](#4-werkzeugpassung-ein-bereits-montiertes-passendes-werkzeug-bevorzugen)     | Benötigter Werkzeugtyp montiert: `1`, sonst `0`                    | `defect_recovery_tool_match_weight` (`0.2`)           |
| [Werkzeugreserve](#5-werkzeugreserve-mehr-lebensdauer-im-verhältnis-zum-verbrauch-bevorzugen) | `direct_scale(verbleibende Lebensdauer / Verbrauch der Operation)`    | `defect_recovery_tool_reserve_weight` (`0.2`)         |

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

| Deadline | Aktuelle Zeit                     | Endscore                           |
| -------- | --------------------------------- | ---------------------------------- |
| `10`   | `8` – vor der Deadline         | `7 / 9 ≈ 0.778`, kein Abzug     |
| `10`   | `11` – Deadline überschritten | `7 / 9 − 0.5 = 5 / 18 ≈ 0.278` |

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

| Deadline | Aktuelle Zeit                     | Endscore                                        |
| -------- | --------------------------------- | ----------------------------------------------- |
| `10`   | `8` – vor der Deadline         | `(0.4 × 0.5) / 0.5 = 0.4`                    |
| `10`   | `11` – Deadline überschritten | `(0.4 × 0.5 + 1 × 0.5) / (0.5 + 0.5) = 0.7` |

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

| Aktuelle Zeit                     | Berechnung der EDD-Priorität                | Endscore für Warten            |
| --------------------------------- | -------------------------------------------- | ------------------------------- |
| `8` – vor der Deadline         | `0.5 × inverse_scale(2) = 1 / 6 ≈ 0.167` | `1 − 1 / 6 = 5 / 6 ≈ 0.833` |
| `10` – Deadline erreicht       | `0.5 × inverse_scale(0) = 0.5`            | `1 − 0.5 − 0.2 = 0.3`       |
| `11` – Deadline überschritten | `0.5 + 0.5 × direct_scale(1) = 0.75`      | `1 − 0.75 − 0.2 = 0.05`     |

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

| Aktion                                                                                                                                                                                            | Mathematische Begründung des Standardwerts ab der Deadline                                                                                                                                                         |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Nacharbeit auf [derselben](#nacharbeit-auf-der-defektmaschine-job_rework_on_defect_machine) oder [einer anderen Maschine](#nacharbeit-auf-einer-anderen-maschine-job_rework_on_alternative_machine) | Der gewichtete Durchschnitt ist höchstens `1`. Damit der Endscore höchstens `0.5` ist, wird `1 − 0.5 = 0.5` abgezogen.                                                                                     |
| [Warten](#warten-bei-einem-defekt-wait_job)                                                                                                                                                        | Ab der Deadline gilt `EDD >= 0.5`, also `1 − EDD <= 0.5`. Für einen Endscore von höchstens `0.3` wird `0.5 − 0.3 = 0.2` abgezogen.                                                                      |
| [Herabstufung](#herabstufung-downgrade_product)                                                                                                                                                    | Bei Defektschwere `0` soll der Score `0.5` betragen, bei Defektschwere `1` soll er `1` betragen. Das ergibt `Score = 0.5 + 0.5 × Defektschwere`, umgesetzt mit den beiden Gewichten `0.5` und `0.5`. |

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

| Zeitwert             | Schätzung der Heuristik                                                                                    | Ausführung in der Simulation                                                                                                                               |
| -------------------- | ----------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Bearbeitung          | Konfigurierte Dauer `operation.duration`; bei Freigabe Summe je Route und anschließend Routenmittelwert. | `SimMachine` berücksichtigt zusätzlich die Größe des Eingangsprodukts, den maschinenspezifischen Geschwindigkeitsfaktor und `processing_variation`. |
| Roboterbewegung      | Achsweise Wegstrecke geteilt durch die konfigurierte Grundgeschwindigkeit.                                  | `SimRobot` verändert die Geschwindigkeit für jede Achsbewegung zufällig um bis zu fünf Prozent.                                                       |
| Nacharbeitstransport | Direkter achsweiser Weg vom Jobstandort zum Eingangspuffer der Zielmaschine.                                | Der tatsächliche Transport kann mehrere Roboter, Zwischenpuffer sowie Aufnahme-, Ablage- und Wartezeiten umfassen.                                         |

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

| Bewertungsgröße              | Standardgewicht       | Kandidat A: Rohwert → Teilwert | Kandidat B: Rohwert → Teilwert |
| ------------------------------ | --------------------- | ------------------------------- | ------------------------------- |
| Freie Korridorpufferkapazität | `0.2`               | `4 / 10 → 0.4`               | `2 / 10 → 0.2`               |
| Transportzeit                  | `0.25`              | `4 → 0.2`                    | `1 → 0.5`                    |
| Einlagerzeit                   | `0.15`              | `1 → 0.5`                    | `1 → 0.5`                    |
| Maschinenwarteschlangenlänge  | `0.25`              | `3 → 0.25`                   | `0 → 1`                      |
| Operationsdauer                | `0.15`              | `4 → 0.2`                    | `4 → 0.2`                    |
| **Gewichtete Summe**     | —                    | `0.2975`                      | `0.52`                        |
| **Gesamtscore**          | Gewichtssumme `1.0` | `0.2975 / 1.0 = 0.2975`       | `0.52 / 1.0 = 0.52`           |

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

<a id="ziel-der-optimierung"></a>

#### Ziel und Suchidee

Gesucht werden **lokale Heuristikgewichte**, mit denen die Fabrik günstigere
Produktionsergebnisse erreicht. Die Regeln zur Berechnung der Teilwerte
bleiben gleich; verändert wird ihre Gewichtung bei der Aktionsauswahl.

Ein Aktionsscore bewertet **eine einzelne angebotene Aktion**: höher ist besser.
Die Optimierung bewertet dagegen **vollständige Produktionsläufe**:
Die mittleren globalen Kosten sollen möglichst klein werden.
Die globalen Bewertungsgewichte werden dabei nicht verändert.

Wir verwenden eine **Nachbarschaftssuche mit zusätzlichen Zufallssätzen
und angepasster Schrittweite**. Sie beginnt mit `HeuristicWeights()`.
Jede Iteration prüft Varianten des bisher besten Gewichtssatzes und
wählt anhand der Simulationsläufe aus, wie weitergesucht wird.

#### Ein Ausschnitt der Gewichtslandschaft

Für diesen Ausschnitt werden zwei **lokale** Gewichte variiert:

- **X:** Transportzeitgewicht beim Ablegen (`place_short_transport_time_weight`).
- **Y:** Gewicht der freien Zielkapazität (`target_store_free_capacity_weight`).
- **Z:** mittlere globale Kosten der vollständigen Simulationsläufe.

Alle übrigen 23 lokalen Gewichte, die Fabrikdatei, die Seeds und die
globale Bewertungsgrundlage bleiben fest. Die globale Kostenbewertung
wird für jeden Punkt aus echten Produktionskennzahlen berechnet.

Die Messung verwendet `example_5.py`, fünf Werte je Achse und die Seeds
`1` und `2`. Das sind 25 Gewichtskombinationen mit je zwei Läufen,
zusätzlich zu den beiden Standardläufen für die festen Zeitreferenzen.

[![Gemessene globale Kosten für 25 Kombinationen aus Transportzeitgewicht und Gewicht der freien Pufferkapazität in Example 5; links als 3D-Fläche, rechts als Kostenkarte](docs/diagrams/heuristic-weight-landscape.svg)](docs/diagrams/heuristic-weight-landscape.svg)

[Grafik in Originalgröße öffnen](docs/diagrams/heuristic-weight-landscape.svg)
· [Messdaten und Einstellungen](docs/measurements/heuristic-weight-landscape.json)

<a id="warum-diese-suchstrategie"></a>

#### Was zeigt die Grafik – und warum verwenden wir diese Suchstrategie?

Für die Grafik wurden zwei lokale Gewichte verändert, während die übrigen 23 Gewichte unverändert blieben. Jede der 25 Kombinationen wurde mit denselben zwei Seeds simuliert. Alle 50 Läufe beendeten sämtliche Jobs. Die mittleren globalen Kosten liegen zwischen `11.8424` und `12.7984`.

Die Messung zeigt einen **nichtkonvexen Verlauf**. Bei festem Kapazitätsgewicht `0.05` ergeben sich folgende Kosten:

- Transportzeitgewicht `0.25`: Kosten `12.1395`
- Transportzeitgewicht `0.50`: Kosten `12.3406`
- Transportzeitgewicht `0.75`: Kosten `12.1142`

Bei einem konvexen Verlauf dürften die Kosten der mittleren Einstellung nicht über dem Mittelwert der beiden äußeren Einstellungen liegen. Hier ist jedoch:

```text
12.3406 > (12.1395 + 12.1142) / 2 ≈ 12.1269
```

Damit ist die Konvexitätsbedingung für die untersuchte Bewertung verletzt.

Die Produktionskosten eines Gewichtssatzes erhalten wir erst durch vollständige Simulationsläufe. Veränderte Gewichte beeinflussen dabei zahlreiche aufeinanderfolgende Entscheidungen und damit den gesamten Produktionsablauf. Unsere Simulation liefert die Kostenwerte, aber keine direkt berechenbare Ableitung dieser Kosten nach den Gewichten.

Deshalb verwenden wir eine bewertungsbasierte Suche mit folgenden Bestandteilen:

- **Gezielte Verbesserungsversuche:** Die Nachbarschaftssuche verändert einzelne Gewichte und untersucht damit die Umgebung des bisher besten Satzes.
- **Untersuchung weiterer Kombinationen:** Zufällige Zusatzkandidaten verändern mehrere Gewichte gleichzeitig und ergänzen die lokale Suche.
- **Feinere Suche nach Verbesserungen:** Nach einem besseren Ergebnis wird die Schrittweite halbiert, um kleinere Änderungen zu untersuchen.
- **Breiteres Weitersuchen bei Stillstand:** Bleiben Verbesserungen aus, wird die Schrittweite zurückgesetzt. Der bisher beste Gewichtssatz bleibt dabei erhalten.

So kombiniert das Verfahren gezielte Veränderungen mit der Untersuchung anderer Gewichtskombinationen. Alle Kandidaten werden anhand derselben Seeds und derselben globalen Bewertungsgrundlage verglichen. Iterationsbudget und Abbruchregeln begrenzen den Rechenaufwand; gespeichert wird der beste innerhalb dieser Suche gefundene Gewichtssatz.

<a id="gesamter-optimierungsablauf"></a>

#### Der Suchablauf im Überblick

`h` ist der addierte oder abgezogene Betrag, keine prozentuale Änderung.
Eine **Iteration** prüft alle erzeugten Gewichtssätze und wählt danach den
Satz mit dem kleinsten Kostenmittelwert. Erst dann werden die Zähler
aktualisiert. Sie zählen erfolglose Iterationen, nicht einzelne schlechte Kandidaten.

| Zähler im Diagramm         | Was zählt er?                                                                               | Was passiert an seiner Grenze?                                                                           |
| --------------------------- | -------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| **Rücksetz-Zähler** | Iterationen ohne Verbesserung seit der letzten Verbesserung oder Schrittweiten-Rücksetzung. | Bei **2** wird nur die Schrittweite auf `0.4` zurückgesetzt. Dieser Zähler wird wieder `0`.  |
| **Abbruch-Zähler**   | Iterationen ohne Verbesserung seit der letzten Verbesserung.                                 | Bei **4** wird die Suche beendet und der beste Gewichtssatz aus dem RAM in eine Datei gespeichert. |

Bei einer Verbesserung werden **Rücksetz-Zähler und Abbruch-Zähler auf `0`**
gesetzt. Ohne Verbesserung werden beide um `1` erhöht. Bei einer reinen
Schrittweiten-Rücksetzung läuft der Abbruch-Zähler weiter. Die Abbruchgrenze
wird zuerst geprüft: Ist sie erreicht, gibt es keine weitere Rücksetzung.

[![Gewichtssuche: Varianten simulieren, besten Gewichtssatz im RAM verwalten, Schrittweite nach zwei erfolglosen Iterationen zurücksetzen und Suche nach vier beenden](docs/diagrams/heuristic-weight-search.svg)](docs/diagrams/heuristic-weight-search.svg)

[Suchdiagramm in Originalgröße öffnen](docs/diagrams/heuristic-weight-search.svg)

Die **Schrittweiten-Rücksetzung** ist hier **kein vollständiger Neustart**:
Der bisher beste Satz bleibt im RAM und weiterhin Ausgangspunkt der Suche.
Nur die Änderungen um diesen Satz werden wieder größer.
Die drei Zufallssätze werden unabhängig davon in jeder Iteration erzeugt.

**Aktuelles Webprofil:** Mit `ITERATIONS = 2` endet die Suche schon nach zwei
Iterationen. Die Rücksetzung nach zwei erfolglosen Iterationen kann damit
nicht ausgelöst werden: Die erste Iteration legt zunächst das beste Ergebnis fest.
Das Diagramm zeigt auch die Regeln, die bei einem größeren Iterationsbudget greifen.

<a id="1-produktion-mit-standardgewichten-simulieren"></a>

<a id="1-produktion-mit-dem-standardgewichtssatz-simulieren"></a>

#### 1. Mit Standardgewichten und festen Referenzen beginnen

Zuerst wird `HeuristicWeights()` mit jedem Seed aus `SEEDS` simuliert,
aktuell mit `1` und `2`. Aus diesen Baseline-Läufen entstehen die vier
Zeitreferenzen der globalen Bewertung. Beispielsweise ergeben
`9` und `11` Stunden Produktionsdauer die Referenz `10` Stunden.
Ein Referenzmittelwert von null führt zu einem Fehler.

Diese Referenzen, die globalen Gewichte und die Seed-Liste bleiben während
der gesamten Suche fest. So wird jeder neue Gewichtssatz nach demselben
Maßstab beurteilt.

<a id="baseline-technik"></a>

Ein **Seed** ist der Startwert eines Zufallsgenerators.
Jeder Lauf beginnt neu, mit einer frischen Policy und Simulation.
Gleiche Seeds erleichtern den Vergleich unter wiederholbarem Zufall;
unterschiedliche Entscheidungen können trotzdem unterschiedliche Abläufe erzeugen.

<a id="2-varianten-der-lokalen-gewichte-erstellen"></a>

<a id="2-varianten-des-lokalen-gewichtssatzes-erstellen"></a>

#### 2. Neue Gewichtssätze erzeugen

Ausgangspunkt ist zunächst der Standardgewichtssatz, später der bisher beste.
`neighboring_weights()` erzeugt pro Gewicht zwei Varianten:
`Gewicht − h` und `Gewicht + h`. Alle anderen Gewichte bleiben jeweils gleich.
Werte werden auf den erlaubten Bereich `0.000001` bis `1.0` begrenzt.
Auch der unveränderte Ausgangssatz bleibt als Kandidat enthalten.

Ein Beispiel mit `h = 0.4`, in dem nur zwei der 25 Gewichte gezeigt werden:

| Variante                            | Transportzeitgewicht beim Ablegen | Gewicht der freien Zielkapazität |
| ----------------------------------- | --------------------------------: | --------------------------------: |
| Ausgangssatz                        |                          `0.25` |                           `0.2` |
| Nur Transportzeitgewicht verringern |                      `0.000001` |                           `0.2` |
| Nur Transportzeitgewicht erhöhen   |                          `0.65` |                           `0.2` |
| Nur Kapazitätsgewicht verringern   |                          `0.25` |                      `0.000001` |
| Nur Kapazitätsgewicht erhöhen     |                          `0.25` |                           `0.6` |

Zusätzlich erzeugt `random_local_weight_candidates()` drei neue vollständige
Zufallssätze. Dabei können alle Gewichte gleichzeitig abweichen.
`wait_action_weight` wird höchstens `0.1`, die übrigen höchstens `1.0`.
Ein eigener Zufallsgenerator mit Startwert `0` macht diese Kandidatenfolge
reproduzierbar; er ist von den Simulations-Seeds getrennt.

Mit 25 Gewichten entstehen vor dem Entfernen doppelter Sätze:

```text
1 Ausgangssatz + 2 × 25 Nachbarn + 3 Zufallssätze = 54 Kandidaten
```

In der ersten Iteration sind es 53 unterschiedliche Sätze, weil das bereits
maximale `complete_job_weight=1` beim Erhöhen unverändert bleibt.
Das sind nicht nur zwei Nachbarn insgesamt.

<a id="3-produktion-mit-jedem-gewichtssatz-mehrfach-simulieren-und-bewerten"></a>

<a id="3-produktion-mit-jedem-gewichtssatz-einmal-pro-seed-simulieren-und-bewerten"></a>

#### 3. Jeden Gewichtssatz simulieren und bewerten

Jeder unterschiedliche Satz wird mit jedem Seed vollständig simuliert.
Die Policy verwendet während eines Laufs unveränderte lokale Gewichte.
Danach sammelt `SimulationRunner` die Produktionskennzahlen.
Ein Lauf mit unfertigen Jobs ist kein gültiges Optimierungsergebnis.

<a id="globale-bewertungszahl"></a>

Die globale Bewertung rechnet die vier Zeitkennzahlen relativ zu ihren
festen Referenzen um. Nacharbeits-, Ausschuss- und Herabstufungsquoten gehen
direkt ein. Alle Beiträge werden mit den **globalen** Gewichten multipliziert
und addiert:

```text
Globale Kosten = Summe(umgerechneter Kennzahlwert × globales Gewicht)
```

Anders als beim lokalen Aktionsscore wird nicht durch die Gewichtssumme geteilt.
Die ausführliche Rechnung steht unter
[Produktionskennzahlen und globale Kosten](#globale-gewichte-in-optimizationpy).

<a id="mittelwert-über-die-seeds"></a>

Der Vergleichswert eines Gewichtssatzes ist der Mittelwert seiner Seed-Kosten:

```text
mean_global_cost = Summe(Kosten je Seed) / Anzahl der Seeds
```

Ein erfundenes Zahlenbeispiel:

| Gewichtssatz | Kosten bei Seed 1 | Kosten bei Seed 2 | Mittelwert |
| ------------ | ----------------: | ----------------: | ---------: |
| A            |          `8.65` |          `9.55` |   `9.10` |
| B            |          `8.90` |          `8.70` |   `8.80` |

A ist beim ersten Seed günstiger, B aber im Mittel.
Deshalb wird B bevorzugt. Die Messpunkte einer 3D-Gewichtslandschaft
werden nach genau diesem Prinzip bewertet.

**Beispiel: zwei Gewichtssätze mit denselben Seeds vergleichen**

Jeder Zweig ist ein vollständiger Lauf. Seine Kosten gehen nur in den
Mittelwert seines Gewichtssatzes ein.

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

<a id="4-gewichtssatz-anhand-der-mittleren-produktionsergebnisse-auswählen"></a>

#### 4. Den besten Satz auswählen

`select_best_local_weight_set_across_seeds()` wählt den kleinsten
Kostenmittelwert der Iteration. Bei Gleichstand gewinnt der erste Satz
in Eingabereihenfolge, nicht der zuerst fertig simulierte.

`optimize_iteratively()` übernimmt ihn nur, wenn er den bisher besten
Mittelwert **streng verbessert**. Andernfalls bleibt der bisherige
Ausgangspunkt erhalten. Die erste Iteration legt das erste beste Ergebnis fest.

<a id="weitere-iterationen-neustart-vorzeitiges-ende-und-rückgabewerte-im-code"></a>

<a id="5-weitere-iteration-ausführen"></a>

#### 5. Schrittweite anpassen und über das Weitersuchen entscheiden

Es gibt eine gemeinsame Schrittweite für alle Gewichte.
Ihre Anpassung hängt davon ab, **ob** eine Verbesserung gefunden wurde,
nicht von deren Größe.

| Ergebnis der Iteration                                                     | Was passiert?                                                                                                                                                |
| -------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Erster Iterationssieger oder spätere Verbesserung                         | Sieger als neuen besten Satz im RAM übernehmen und an die Verlaufsliste anhängen. `h` halbieren; Rücksetz-Zähler und Abbruch-Zähler auf `0` setzen. |
| Keine Verbesserung                                                         | Bisher besten Satz im RAM unverändert lassen. Rücksetz-Zähler und Abbruch-Zähler um `1` erhöhen.                                                      |
| Rücksetz-Zähler erreicht `2` und Abbruchgrenze ist noch nicht erreicht | `h` auf `0.4` setzen; Rücksetz-Zähler auf `0` setzen. Abbruch-Zähler und bester Satz bleiben unverändert.                                          |
| Abbruch-Zähler erreicht `4`                                             | Suche beenden und besten Satz aus dem RAM in eine Datei speichern. Diese Prüfung erfolgt vor der Schrittweiten-Rücksetzung.                                |
| Maximale Iterationszahl erreicht                                           | Suche ebenfalls beenden und besten Satz aus dem RAM in eine Datei speichern.                                                                                 |

Beispielsweise wird aus `0.4` nach dem ersten Ergebnis `0.2`,
nach einer weiteren Verbesserung `0.1`.
Nach einer Rücksetzung auf `0.4` entstehen die breiteren Kandidaten
**in der nächsten Iteration**. Der Abbruch-Zähler läuft dabei weiter,
damit erfolglose Rücksetzungen die Suche nicht endlos verlängern.

**Beispielverlauf: Verbesserung, breiteres Weitersuchen und Abbruch**

Dieser illustrative Verlauf verwendet mehr als zwei Iterationen.
Er ist keine Messung des aktuellen Weblaufs:
Verbesserung in Iteration 3, Rücksetzung in 5, Abbruch in 7.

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
        A["<b>Iteration 1</b><br/>Satz mit Mittelwert 8 im RAM merken<br/>Rücksetz-Zähler: 0<br/>Abbruch-Zähler: 0"]
        B["<b>Iteration 2</b><br/>Kein Mittelwert unter 8<br/>Rücksetz-Zähler: 1<br/>Abbruch-Zähler: 1"]
        C["<b>Iteration 3</b><br/><b>Satz mit Mittelwert 7 im RAM übernehmen</b><br/>Rücksetz-Zähler: 1 → 0<br/>Abbruch-Zähler: 1 → 0<br/>Schrittweite: 0.2 → 0.1"]
        A --> B --> C
    end

    subgraph Grenze["Abbruchgrenze: 4 Iterationen ohne einen Mittelwert unter 7"]
        direction LR
        D["<b>Iteration 4</b><br/>Kein Mittelwert unter 7<br/>Rücksetz-Zähler: 1<br/>Abbruch-Zähler: 1"]
        E["<b>Iteration 5</b><br/>Kein Mittelwert unter 7<br/><b>SCHRITTWEITE ZURÜCKSETZEN bei 2</b><br/>Rücksetz-Zähler: 2 → 0<br/>Abbruch-Zähler: 2 bleibt 2<br/>Schrittweite: 0.1 → 0.4"]
        F["<b>Iteration 6</b><br/>Kein Mittelwert unter 7<br/>Rücksetz-Zähler: 1<br/>Abbruch-Zähler: 3"]
        G["<b>Iteration 7</b><br/>Kein Mittelwert unter 7<br/><b>SUCHE BEENDEN bei 4</b><br/>Rücksetz-Zähler: 2<br/>Abbruch-Zähler: 4"]
        D --> E --> F --> G
    end

    Verbesserung --> Grenze
    style Verbesserung fill:transparent,stroke-width:1px
    style Grenze fill:transparent,stroke-width:2px
```

#### Gewichte speichern und Steuerungen vergleichen

Zurückgegeben werden `best_weights` und `best_mean_global_cost`.
Die Weboberfläche speichert die gefundenen Gewichte.
Ein kleinerer Suchkostenmittelwert allein beweist noch keine Verbesserung
auf neuen Produktionsfällen.

Der anschließende [Steuerungsvergleich](#vergleichsergebnisse-im-browser-ansehen)
wird ausdrücklich gestartet, sobald auch ein passendes fertiges Netz vorhanden ist.
Er prüft Zufallssteuerung, Standardheuristik, optimierte Heuristik und Netz
auf getrennten Test-Seeds. Während dieses Vergleichs werden keine Gewichte verändert.

<a id="optimierung-starten"></a>
<a id="0-modell-laden-und-optimierung-starten"></a>

#### Start und technische Einzelheiten

Für den normalen Betrieb genügt die
[gemeinsame Weboberfläche](#installation-und-start).
Nach der Fabrikauswahl startet **„Gewichtsoptimierung starten“** die Suche
mit einem parallelen CPU-Prozesspool. Es läuft dabei keine Fabrikvisualisierung.
Layout und Code sollten während eines Laufs nicht verändert werden.

**Aktuelle Suchparameter und Umfang eines Laufs**

##### Suchparameter

Aktuelle Einstellungen in [web_app.py](sources/apps/web_app.py):

| Parameter                        | Aktueller Wert                                      | Bedeutung                                                                                                         |
| -------------------------------- | --------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| `SEEDS`                        | `[1, 2]`                                          | Gemeinsame Simulations-Seeds für Baseline und jeden Gewichtssatz.                                                |
| `TEST_SEEDS`                   | `[101, 102, 103, 104, 105]`                       | Voreinstellung der internen Trainings-/Auswertungsanbindung. Der gemeinsame Webvergleich verwendet Seeds 91–100. |
| `ITERATIONS`                   | `2`                                               | Höchstens zwei Suchiterationen.                                                                                  |
| `INITIAL_WEIGHT_STEP`          | `0.40`                                            | Anfangs addierter beziehungsweise abgezogener Betrag, keine prozentuale Änderung.                                |
| `EXPLORATION_CANDIDATES`       | `3`                                               | Zusätzliche zufällige Gewichtssätze pro Iteration.                                                             |
| `RESTART_AFTER_NO_IMPROVEMENT` | `2`                                               | Nach zwei erfolglosen Iterationen die Schrittweite zurücksetzen.                                                 |
| `STOP_AFTER_NO_IMPROVEMENT`    | `4`                                               | Nach vier aufeinanderfolgenden erfolglosen Iterationen stoppen.                                                   |
| `MAX_WORKERS`                  | Verfügbare logische Prozessoren, höchstens `20` | Obergrenze gleichzeitiger Prozesse im parallelen Modus.                                                           |

Bei den aktuellen 25 Gewichten werden in zwei Iterationen höchstens
`53 + 54 = 107` unterschiedliche Kandidaten innerhalb ihrer jeweiligen
Iteration geprüft. Mit den zwei Baseline-Läufen sind das höchstens
`2 + 107 × 2 = 216` Simulationen für die Suche.
Der spätere gemeinsame Steuerungsvergleich umfasst separat 40 Läufe.
Der unten dokumentierte frühere Heuristikbenchmark umfasste 15 Läufe.

**Produktionskennzahlen und globale Kosten im Einzelnen**

##### Produktionskennzahlen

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

<a id="globale-gewichte-in-optimizationpy"></a>

##### Globale Gewichte und Rechenbeispiel

Die Tabelle verwendet die globalen Gewichte aus `web_app.py`.
Laufdaten und Referenzen sind erfundene Beispieldaten, keine Messungen
der Gewichtslandschaft. Sie ergeben den Kostenwert `8.65` für A im
Seed-Beispiel oben. Zeiten stehen in Stunden.

| Kennzahl                        | Umrechnung im Beispiel | Globales Gewicht | Beitrag zur Bewertungszahl |
| ------------------------------- | ---------------------- | ---------------- | -------------------------- |
| Produktionsdauer (`makespan`) | `8 / 10 = 0.8`       | `5.0`          | `4.0`                    |
| Gesamtverspätung               | `2 / 4 = 0.5`        | `4.0`          | `2.0`                    |
| Transportzeit                   | `6 / 8 = 0.75`       | `1.0`          | `0.75`                   |
| Werkzeugwechselzeit             | `1 / 2 = 0.5`        | `1.0`          | `0.5`                    |
| Nacharbeitsquote                | `10 / 100 = 0.1`     | `3.0`          | `0.3`                    |
| Ausschussquote                  | `20 / 100 = 0.2`     | `4.0`          | `0.8`                    |
| Herabstufungsquote              | `10 / 100 = 0.1`     | `3.0`          | `0.3`                    |

Die letzte Spalte ergibt zusammen:

`4.0 + 2.0 + 0.75 + 0.5 + 0.3 + 0.8 + 0.3 = 8.65`

Ein höheres globales Gewicht verstärkt den Einfluss der Kennzahl.
Steigt nur die Ausschussquote um `0.1`, steigt die Bewertungszahl bei
Gewicht `4.0` um `0.4`.

**Code-Aufrufe, Prozesspool und Fortschrittsanzeige**

<a id="beteiligte-dateien"></a>
<a id="technische-einbindung-modellladen-worker-thread-und-fortschrittsanzeige"></a>

<a id="modell-und-hintergrundlauf-vorbereiten"></a>

##### Zuständigkeiten im Code

Oberfläche und Hintergrundthread laufen im selben Python-Prozess.
Die Worker des Prozesspools sind eigene Prozesse.

- **Oberfläche:** Startet den Hintergrundthread und liest Fortschritt und
  Ergebnisse aus `state`.
- **Hintergrundthread:** Koordiniert Baseline und Suche.
  Globale Bewertung und Mittelwerte werden hier berechnet, nicht im Pool.
- **Direkter Modus:** [FactoryLoader.py](sources/SpineML/SimulationExecution/FactoryLoader.py)
  lädt Layout und Szenario. `SimulationRunner` führt die Policies nacheinander aus.
- **Paralleler Modus:** `ParallelSimulationRunner` erhält den Modellpfad.
  Beim ersten Laufstapel startet der Spawn-Pool. Jeder Worker lädt das Modell
  einmal; jeder Auftrag erhält eine neue Policy, Bridge und Salabim-Umgebung.
- **Abschluss:** Der Hintergrundthread schließt den Pool auch bei Fehlern.
  Erst danach meldet er das Ende. Fehler erscheinen in der Oberfläche.

Die zugehörigen Aufrufe im Code:

| Aufruf                                  | Aufgabe im Ablauf                                                                                  |
| --------------------------------------- | -------------------------------------------------------------------------------------------------- |
| `_start_optimization()`               | Setzt alte Anzeigeergebnisse zurück und startet den Hintergrundthread.                            |
| `worker()`                            | Koordiniert Vorbereitung, Baseline, Gewichtssuche und Abschluss.                                   |
| `create_optimizer()`                  | Erstellt Runner, globale Bewertung und Optimierer; startet noch keine Simulation.                  |
| `load_layout_and_scenario()`          | Liefert `layout` und `scenario`: direkt bei der Vorbereitung, im Pool einmal beim Workerstart. |
| `optimizer.optimize_iteratively(...)` | Führt die Schritte 2 bis 5 aus.                                                                   |

Weitere [Zuständigkeiten](#projektstruktur-und-zuständigkeiten) stehen oben.
Die Suche steht in
[LocalHeuristicWeightOptimizer.py](sources/SpineML/Control/HeuristicPolicy/WeightOptimization/LocalHeuristicWeightOptimizer.py).

##### Die Diagramme während der Gewichtssuche lesen

- **Fortschritt:** `progress` meldet Iteration und ursprünglichen Kandidatenindex;
  die Oberfläche zählt fertige Sätze separat. `Optimization: iteration 1, 9/53 candidates completed` heißt: neun von 53 Sätzen dieser Iteration sind mit
  allen Seeds geprüft.
- **X-Achse `Candidate`:** Alle folgenden Diagramme nummerieren Gewichtssätze
  fortlaufend über alle Iterationen, in Eingabe- statt Fertigstellungsreihenfolge.
- **Punkte und Linien:** Ein Punkt setzt alle Seed-Ergebnisse voraus.
  Später eingereichte fertige Sätze warten in der Anzeige auf ihre Vorgänger.
  Linien verbinden die Eingabereihenfolge; Kandidat `1` bleibt die Vergleichsbasis.

###### Bedeutung der Kostenkurve

Diese Darstellung ordnet die Versuche nach ihrer Kandidatennummer.
Sie ist kein zweidimensionaler Schnitt durch den Gewichtsraum wie die
oben gezeigte 3D-Messung.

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

Der Ablauf und die Ergebnisreihenfolge sind im direkten und im parallelen
Modus gleich. Parallel dürfen unabhängige Gewichtssatz-Seed-Paare in anderer
Reihenfolge fertig werden; der Vergleich wartet auf alle benötigten Ergebnisse.
Weitere Laufzeitmessungen stehen unter
[Parallele Optimierung](#parallele-optimierung-mit-mehreren-cpu-prozessen).

Im RAM enthält `best_evaluation` den aktuell besten Gewichtssatz mit seiner
Bewertung. Die Verlaufsliste `best_solution_memory` enthält den ersten
Iterationssieger und jede spätere Verbesserung, nicht alle Kandidaten.
Am Ende wird dieser Verlauf unter `evaluations` zurückgegeben.
Die Oberfläche zeigt dagegen alle geprüften Sätze.

**Historisch: separater Vergleich nur zwischen Heuristik und Zufall**

<a id="5-gefundenen-gewichtssatz-mit-standardheuristik-und-zufall-vergleichen"></a>

<a id="6-gefundenen-gewichtssatz-mit-standardheuristik-und-zufall-vergleichen"></a>

##### Früherer Heuristikbenchmark

Dieser frühere Benchmark diente getrennten Laufzeit-/Optimierungsversuchen.
Sein damaliger Helfer ist im heutigen Betriebsprojekt nicht mehr enthalten.
Die Beschreibung dokumentiert die älteren Messungen, keinen aktuellen Startweg.

Jede dieser Steuerungen wird einmal pro Test-Seed aus
`TEST_SEEDS = [101, 102, 103, 104, 105]` simuliert:

| Bezeichnung im separaten Benchmark | Verwendete Steuerung                                                                                  |
| ---------------------------------- | ----------------------------------------------------------------------------------------------------- |
| `Random`                         | [Zufällige Nicht-Warteaktion](#randompolicy-zufällige-vergleichssteuerung); Warten nur als Fallback. |
| `Heuristic (default)`            | Die heuristische Steuerung mit dem Standardgewichtssatz `HeuristicWeights()`.                       |
| `Heuristic (optimized)`          | Dieselbe heuristische Steuerung mit dem besten Gewichtssatz aus der Suche.                            |

- **Bedingungen:** Gleiches Layout und Szenario, gleiche Test-Seeds, globale
  Gewichte und feste Baseline-Referenzen. Der gefundene Gewichtssatz ändert sich nicht.
- **Ausführung:** 15 Läufe, fünf pro Steuerung. Parallel gehen sie gemeinsam
  an denselben Pool; direkt laufen sie nacheinander.
- **Auswertung:** Der Elternprozess berechnet Kosten und Mittelwerte.
  Die Tabelle zeigt je Steuerung die sieben Kennzahlmittelwerte und die
  mittlere Bewertungszahl. Diagramme zeigen einzelne Test-Seeds in Eingabereihenfolge.
- **Urteil:** Der kleinere Kostenmittelwert ist besser. Erst hier zeigt sich,
  ob `Heuristic (optimized)` die anderen auf diesen Testfällen übertrifft.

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

| Feld                | Bedeutung                                                                                                                                                          |
| ------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `metrics`         | Die Produktionskennzahlen dieses Laufs als `GlobalSimulationMetrics`.                                                                                            |
| `elapsed_seconds` | Die verstrichene Zeit im Worker für Policy-Erstellung, Simulation und Kennzahlensammlung. Das vorherige Modellladen und der Poolstart sind darin nicht enthalten. |
| `worker_pid`      | Die Betriebssystem-ID des ausführenden Prozesses, nicht die Nummer eines CPU-Kerns.                                                                               |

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
| ------------ | ---------------------------------------: | ------------------------------------------: |
| `1`        |                              `211.6 s` |                                  `1.00×` |
| `14`       |                               `42.4 s` |                                  `4.99×` |
| `20`       |                               `39.2 s` |                                  `5.40×` |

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

| Ausführungsart                                         |   Gesamtzeit | Ungefähr in Minuten |
| ------------------------------------------------------- | -----------: | -------------------: |
| `Sequential (previous execution)` – ohne Prozesspool | `4291.7 s` |         `71.5 min` |
| `Parallel (process pool)` – bis zu 20 Prozesse       | `1399.5 s` |         `23.3 min` |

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

Hier wird ein neuronales Netz für die Steuerung der Fabrik trainiert.
Die Simulation und der ActionGenerator bleiben für den Fabrikablauf und die
angebotenen Aktionen zuständig. Das Netz lernt, aus diesen Aktionen auszuwählen.

<a id="was-lernt-reinforce"></a>

### 1. Grundidee

Das Netz zur Aktionsauswahl heißt **Actor**. Bei der Heuristik berechnet
der Evaluator Teilwerte nach festgelegten Formeln und kombiniert sie mit
lokalen Gewichten zum Gesamtscore. Der Actor bewertet die angebotenen
Aktionen dagegen mit seinen neuronalen Netzgewichten. Er erhält dafür
die Fabrikdaten und Kandidaten, nicht die Gesamtscores der Heuristik.

Diese Netzgewichte werden mit **REINFORCE** trainiert.
Dieses Lernverfahren verändert sie anhand der
gewählten Aktionen und der später erhaltenen Belohnungen. So lernt das Netz,
welche angebotenen Aktionen es häufiger und welche es seltener wählen soll.

Eine **Episode** ist ein Salabim-Simulationslauf bis zum regulären Ende oder
zur Zeitgrenze. Mehrere neue Episoden werden zunächst gesammelt; erst danach
folgt eine **Lernphase**, in der die Netzgewichte angepasst werden.
Während der Sammlung entscheidet der Actor mit unveränderten Gewichten.

Die fachliche Bezeichnung ist **modellfreier Monte-Carlo-Policy-Gradient**:
Das Lernen verwendet die Belohnungen vollständiger Episoden aus Salabim.
Es wird kein gelerntes Ersatzmodell der Fabrik für diese Berechnungen benötigt.

Das Verfahren lernt **on-policy**: Für jede Lernphase werden neue Episoden
mit dem aktuellen Actor gesammelt. Die Daten früherer Lernphasen werden
danach nicht erneut zum Lernen verwendet.

```mermaid
flowchart TD
    A["Aktueller Actor wählt gültige Kandidaten"]
    B["Salabim: vollständige neue Episoden sammeln"]
    C["Tianshou: beobachtete Returns berechnen, gamma = 1"]
    D["Tianshou: Actor mit Policy-Gradient und Adam anpassen"]
    E["Aktuelle Datengruppe verwerfen"]
    A --> B --> C --> D --> E --> A
```

Der [Trainingsablauf](#zusammenspiel-von-trainer-netz-und-rl-umgebung)
erklärt die einzelnen Aufrufe dieses Kreislaufs.

<a id="kandidaten-beobachtung-und-aktionsmaske"></a>

### 2. Beobachtung und Aktionsauswahl

Bevor ein Netz lernen kann, muss feststehen, wie es eine Aktion an die
Simulation übergibt und welche Daten es für diese Auswahl erhält.
Die folgenden `step()`-Beispiele beschreiben den Trainingspfad.
Wie ein fertiges Netz ohne diesen Trainingsablauf eingesetzt wird, steht
unter [Trainiertes Netz im normalen Runner einsetzen](#trainiertes-netz-im-normalen-runner-einsetzen).

#### Von der Aktionsanfrage zur ausgeführten Aktion

Braucht ein Simulationsobjekt eine Aktion, stellt die Bridge die aktuellen
Fabrikdaten für die Steuerung bereit. Der gemeinsame
[ActionGenerator](#actiongenerator) erzeugt daraus die technisch möglichen
Aktionen für dieses Objekt. Diese angebotenen Aktionen heißen **Kandidaten**.
Netz, Heuristik und Zufallssteuerung verwenden denselben Generator.

Der Actor erfindet keine neue Aktion, sondern wählt einen Listenplatz aus
den angebotenen Kandidaten. Dieser **Index** beginnt bei `0`:

```text
0: Job A abholen
1: Warten
```

Wählt das Netz im Training `0`, erhält die RL-Umgebung den Index über `step(0)`.
Die `RLSimulationPolicy` entnimmt damit die erste Aktion aus der ursprünglichen
Kandidatenliste. Gibt es im normalen Trainings- und Auswertungspfad nur einen
Kandidaten, übernimmt sie ihn automatisch, ohne das Netz zu fragen.

Sind mehrere Objekte gleichzeitig bereit, werden ihre Aktionen nacheinander
ausgewählt und zunächst vorgemerkt. Angenommen, **Roboter A und B tragen je
einen Job und brauchen eine Aktion**. Ein gemeinsamer Puffer hat nur noch
einen freien Platz:

1. Der Generator bietet für **A** unter anderem „Job im Puffer ablegen“ an.
   Das Netz wählt diese Aktion; `step(index)` gibt die Auswahl an die
   `RLSimulationPolicy` zurück.
2. Die Policy merkt die Aktion für A vor und reserviert den letzten freien
   Pufferplatz in ihrer Arbeitskopie der Fabrikdaten. Die Simulation ist
   dabei noch nicht weitergelaufen; A hat seinen Job noch nicht abgelegt.
3. Erst danach erzeugt der Generator die Kandidaten für **B**. Weil der
   letzte Platz schon für A reserviert ist, bekommt B keine zweite
   Ablageaktion für diesen Platz angeboten. Die vorgemerkte Aktion von A
   schränkt damit die verfügbaren Aktionen für B ein.
4. Sind die Aktionen für alle wartenden Objekte gewählt, gibt die Policy
   die gesamte Auswahl an die Bridge zurück. Die Bridge stellt jedem
   Objekt seine Aktion zu; anschließend kann die Simulation sie ausführen.

`step()` übermittelt hier also zunächst eine Auswahl. Als Antwort kann die
Anfrage für das nächste wartende Objekt zurückkommen, bevor eine Bewegung
stattgefunden hat. **Der physische Fabrikzustand ist dann noch derselbe,
aber die bereits gewählten Aktionen und ihre Reservierungen werden für
die nächste Auswahl berücksichtigt.**

Diese Kapazitätsprüfungen gelten für alle drei Steuerungsarten. Keine von
ihnen darf einen Job in einen bereits vollen oder vollständig reservierten
Puffer ablegen. Ein Lager oder Puffer heißt im Code **Store**.

#### Welche Aktionen das Netz wählen darf

Zusätzlich zu den gemeinsamen technischen Regeln verwendet das heutige Netz
eine **Wartemaske**: Wenn eine andere gültige Aktion als Warten möglich ist,
darf das Netz **Warten nicht auswählen**. Nur wenn ausschließlich Warten
möglich ist, bleibt es erlaubt.

Diese Maske sperrt Warten direkt bei der Auswahl. Sie ist keine
Belohnungsstrafe und kein vom Netz gelernter Teilwert. Die Einstellung wird
mit dem Actor gespeichert und bleibt beim späteren Laden dieses Netzes aktiv.
Wie die Belohnung berechnet wird, folgt getrennt in
[RL-Umgebung, Belohnung und Seeds](#reward-und-episodenende).

#### Vom DecisionRequest zur numerischen Netzeingabe

**Encoding bedeutet hier: Die bereitgestellten Daten werden nach festen Regeln
in Zahlenarrays umgerechnet.** Dabei wird weder eine Aktion ausgewählt noch
ein Netz trainiert.

Wir verfolgen durchgehend die **erste Entscheidungsanfrage aus Example 5
mit Simulations-Seed `1`**. Sie wurde mit dem tatsächlichen Encoder geprüft.
Die Simulation wurde nur bis zu dieser Anfrage ausgeführt und danach
geschlossen. Die folgenden Ausschnitte sind zur Lesbarkeit gekürzt; kodiert
wurde die vollständige Anfrage.

**Was kommt an?**

Ein `DecisionRequest` enthält drei Teile:

- `observation`: die Fabrikdaten und die ID des Objekts, das eine Aktion braucht.
- `candidates`: die angebotenen Aktionen in ihrer Listenreihenfolge.
- `selected_actions`: bereits in derselben Auswahlrunde vorgemerkte Aktionen.

Eine **ID** ist eine Kennung, etwa `"Housing batch A:0"`. Der **Payload**
enthält die Angaben zu einer Aktion, beispielsweise Freigabezeit und Zielstore.
Ein **Store** ist ein Lager oder Puffer.

Die ursprüngliche Anfrage sieht als gekürztes Dictionary so aus:

```python
request_als_dict = {
    "observation": {
        "current_object_id": "Housing batch A:0",
        "simulation_configuration_snapshot": {
            "time": 0,
            "simulation_object_states_by_id": {
                "Housing batch A:0": {
                    "released": False,
                    "completed_time": None,
                    "queue_priority": 0,
                    "general_state": "intact",
                    "processing_state": "unconfigured",
                },
                # 42 weitere Objektzustände sind hier ausgelassen.
            },
            # Weitere Fabrikdaten und die 43 auslösenden Objekt-IDs.
        },
    },
    "candidates": (
        {
            "action_type": "release_job",
            "payload": {
                "processing_state": "Blank A",
                "release_time": 0,
                "target_store_id": "start",
                "released": True,
            },
        },
        {"action_type": "wait_job", "payload": {}},
    ),
    "selected_actions": (
        # 18 weitere vorgemerkte Aktionen sind hier ausgelassen.
        {"target_id": "Main robot", "action_type": "wait_main_robot", "payload": {}},
    ),
}
```

Der aktuelle Job ist noch nicht freigegeben. Kandidat `0` würde ihn freigeben;
Kandidat `1` bedeutet Warten. Die 19 vorgemerkten Aktionen wurden in dieser
ersten Auswahlrunde bereits automatisch übernommen.

**Wichtig:** `encode()` erhält den vollständigen `DecisionRequest`,
nicht das gekürzte Dictionary aus der Darstellung.

#### Kodierregeln

Die Umrechnung erfolgt in den folgenden sechs Schritten. Die jeweilige
Feldregel wird direkt dort erklärt, wo sie angewendet wird.

##### 1. SpineRLEnv empfängt die Anfrage

`SpineRLEnv._next_transition()` empfängt die Anfrage aus der Simulation.
Die Variable `value` enthält diesen `DecisionRequest`. Dann wird aufgerufen:

```python
self._observation = self.encoder.encode(value)
```

`self.encoder` ist das
[RLObservationEncoder](sources/SpineML/Control/RLPolicy/Shared/RLObservationEncoder.py)-Objekt
der Umgebung. 

##### 2. RLObservationEncoder ordnet die Rohdaten zu

`RLObservationEncoder` bereitet die Daten vor. **Er kodiert nicht selbst
jeden einzelnen Wert**, sondern verwendet dafür später `FieldEncoder`.

`_source_rows(request)` gibt zwei Dictionaries zurück:

```python
snapshot, rows = self._source_rows(request)
```

- **`snapshot`** enthält die ursprünglichen Fabrikdaten aus der Anfrage.
- **`rows`** ordnet die Daten in Gruppen. Die Werte dieser Gruppen sind
  wiederum Dictionaries, noch keine Zahlenmatrizen.

So sieht `rows` für unser Example-5-Beispiel gekürzt aus:

```python
rows = {                                 # Äußeres Dictionary
    "objects": {                         # Dictionary der Objekte
        "Housing batch A:0": {           # Dictionary für einen einzelnen Job
            "released": False,
            "completed_time": None,
            # Weitere Felder dieses Jobs.
        },
        # Weitere Objekte mit ihren jeweiligen Dictionaries.
    },
    "stores": {                          # Dictionary der Stores
        "start": {                       # Dictionary für einen einzelnen Store
            "store_id": "start",
            "count": 0,
            # Weitere Felder dieses Stores.
        },
        # Weitere Stores mit ihren jeweiligen Dictionaries.
    },
    # Weitere Gruppen: products, operations, machines, tools,
    # corridors, layouts, orders, scenarios, configuration_maxima,
    # routes und selected_actions. Auch sie sind Dictionaries.
}
```

**`objects` und `stores` sind hier also Schlüssel im Dictionary `rows`.**
Ihre Werte sind jeweils weitere Dictionaries:

- `rows["objects"]` enthält die Rohdaten aller Objekte.
- `rows["objects"]["Housing batch A:0"]` enthält die Felder dieses einen Jobs.
- `rows["stores"]["start"]` enthält die Felder des Stores `start`.

Erst später kodiert `FieldEncoder` die Einträge. `RLObservationEncoder`
trägt die Ergebnisse in die Zahlenmatrizen unter `entities` ein:

```text
rows["objects"] → kodieren → result["entities"]["objects"]
Rohdaten-Dictionary          2D-Zahlenmatrix
```

Die Rohdaten bleiben dabei Dictionaries; die Zahlenmatrizen werden separat
gefüllt. Es entstehen keine Datenbanktabellen oder separaten Dateien.

Derselbe Store kann in mehreren Objektbeschreibungen vorkommen. Über seine
ID wird er trotzdem nur einmal in `rows["stores"]` aufgenommen.
Widersprüchliche Angaben zum selben Store führen zu einem Fehler.

**Die Rohdaten sind jetzt geordnet. Als Nächstes wird die Ausgabe vorbereitet.**

`_source_rows()` ist damit fertig und kehrt zu `RLObservationEncoder._encode()`
zurück. Dort folgen diese beiden Aufrufe aufeinander:

```python
# In RLObservationEncoder._encode():

# 1. Rohdaten aus der Anfrage in Dictionaries ordnen:
snapshot, rows = self._source_rows(request)

# 2. Ergebnis-Dictionary mit zunächst nur Nullen vorbereiten:
result = self.empty_observation()
```

**`empty_observation()` ist also eine weitere Hilfsmethode desselben
`RLObservationEncoder`.** Sie erstellt keine neuen Fabrikdaten und startet
keine neue Episode. Sie bereitet nur den Speicherplatz für die kodierte
Ausgabe vor.

„Empty“ bedeutet hier **noch mit Nullen gefüllt**, nicht ein leeres
Dictionary `{}`. Der Aufbau von `result` sieht für Example 5 gekürzt so aus:

```python
import numpy as np

result = {
    "context": np.zeros(55, dtype=np.float32),
    "entities": {
        "objects": np.zeros((43, 1597), dtype=np.float32),
        "objects_mask": np.zeros(43, dtype=np.int8),
        "stores": np.zeros((35, 2609), dtype=np.float32),
        "stores_mask": np.zeros(35, dtype=np.int8),
        # Weitere vorbereitete Tabellen und ihre Zeilenmasken.
    },
    "candidates": {
        "features": np.zeros((37, 141), dtype=np.float32),
        "mask": np.zeros(37, dtype=np.int8),
    },
}
```

`np.zeros()` legt ein Zahlenarray an und füllt es mit Nullen. Die Größen
stammen aus der Fabrikkonfiguration und dem Produktionsfall, nicht aus
einer frei gewählten Anzahl.

Die Bibliothek NumPy stellt diese Arrays bereit. Werte verwenden `float32`
(32-Bit-Zahlen), Zeilenmasken `int8` mit den Werten `0` oder `1`.

**Was haben wir bis hierher?**

- `snapshot` enthält weiterhin die ursprünglichen Fabrikdaten.
- `rows["objects"]` enthält die Zustandsdaten aller Objekte, nicht die
  ganze Entscheidungsanfrage. Weitere Gruppen in `rows` enthalten Stores,
  Konfigurationen, Routen und vorgemerkte Aktionen.
- `result` ist das separate Ergebnis-Dictionary. Seine Zahlenarrays sind
  vorbereitet, enthalten aber noch nur Nullen.

Die ursprüngliche Anfrage ist dabei nicht verschwunden. Insbesondere steht
in `request.observation.current_object_id` weiterhin, **für welches Objekt
gerade eine Aktion gewählt werden soll**. Die Objektzustände in `rows`
beschreiben dagegen alle Objekte.

**Jetzt füllen wir zuerst den bereits vorhandenen Teil `result["context"]`.**

```text
result["context"]     → 55 Nullen       ← Diesen Teil füllen wir jetzt.
result["entities"]    → Null-Matrizen   ← Kommt danach.
result["candidates"]  → Null-Matrix und Maske ← Kommt danach.
```

Für `result["context"]` braucht `FieldEncoder` drei Angaben zusammen:
die Zeit, die ID des aktuellen Objekts und die IDs der auslösenden Objekte.

**Ein Rohdaten-Dictionary namens `context` gibt es bisher noch nicht.**
Es wurde nicht von `_source_rows()` zurückgegeben und liegt auch nicht
fertig in `snapshot`.

**`RLObservationEncoder` erstellt es jetzt selbst in seiner Methode
`_encode()`.** Die Zeit und die Absender-IDs liest er aus `snapshot`;
die aktuelle Objekt-ID aus `request.observation`. Diese drei vorhandenen
Angaben fasst er unter dem neuen Variablennamen `context` zusammen:

```python
# Weiter in RLObservationEncoder._encode():
# Dieses Dictionary wird erst mit dieser Zuweisung neu angelegt.
context = {
    "time": snapshot["time"],  # aus snapshot

    # aus request.observation:
    "current_object_id": request.observation.current_object_id,

    # aus snapshot:
    "policy_trigger_sender_ids": snapshot["policy_trigger_sender_ids"],
}
```

Im Beispiel sind das die Zeit `0`, die ID `"Housing batch A:0"` und die
43 Objekt-IDs, die diese erste Anfrage ausgelöst haben.

**Es kommen dabei keine neuen Fabrikdaten hinzu.** `context` ist nur die
Rohdatensammlung für den Ausgabeplatz `result["context"]`. Im nächsten
Schritt kodiert `FieldEncoder` dieses Dictionary. Sein Zahlenvektor ersetzt
dann die 55 Nullen in `result["context"]`.

##### 3. FieldEncoder kodiert den gesamten Kontext

Der Aufruf im `RLObservationEncoder` lautet:

```python
result["context"] = self.fields.encode(self.context_schema, context, "context")
```

- `self.fields` ist das `FieldEncoder`-Objekt.
- `context` ist das gesamte Dictionary aus Schritt 2.
- `self.context_schema` enthält seine Feldbeschreibung aus
  [ObservationSchema.py](sources/SpineML/Control/RLPolicy/Shared/ObservationSchema.py).

**ObservationSchema beschreibt die Regeln. FieldEncoder führt die Umrechnung aus.**
Für den ganzen Kontext gibt es **einen** Aufruf von `FieldEncoder.encode()`.
Innerhalb dieses Aufrufs geht `_write()` die Felder in Schema-Reihenfolge durch.

<a id="gemeinsame-feldbeschreibung-statt-ausgewählter-merkmale"></a>

Die unterstützten Feldformen begegnen uns dabei an folgenden Stellen:

| Feldtyp | Angabe im Schema | Bedeutung der Angabe | Beispiel aus Example 5 |
| --- | --- | --- | --- |
| Zahlenfeld | `float` | Das Feld enthält eine Zahl. Sie wird nach der festen Zahlenregel skaliert. Auch ganze Zahlen sind erlaubt. | `time`, `queue_priority` |
| Wahrheitswert | `bool` | Das Feld enthält `True` oder `False`. Diese Werte werden als `1` beziehungsweise `0` kodiert. | `released` |
| Kategorie | Tupel erlaubter Werte | Nennt die zulässigen Kategorien. Der ausgewählte Wert erhält seinen eigenen One-hot-Platz. | `general_state`, `action_type` |
| ID | `id_from` | Nennt das ID-Verzeichnis, aus dem die Zahlenkennung nachgeschlagen wird, z. B. `"objects"`. | `current_object_id` |
| Datensatz | Dictionary mit beschriebenen Unterfeldern | Legt für jedes Unterfeld den Namen und seine Kodierregel fest. Die Reihenfolge bestimmt, wie die Zahlenabschnitte hintereinander stehen. | `context`, Objektzeile, `payload` |
| Geordnete Liste | `items` und `max_length` | **`items`** beschreibt, wie ein einzelner Listeneintrag kodiert wird. **`max_length`** nennt den Kapazitätsschlüssel, hier `"max_tools"` für fünf Plätze. | `tool_type_names` |
| ID-zu-Wert-Dictionary | `keys_from`, `values` und `max_length` | **`keys_from`** nennt das ID-Verzeichnis der Schlüssel, hier `"tools"`. **`values`** beschreibt die zugeordneten Werte, hier `float`. **`max_length`** nennt den Kapazitätsschlüssel, hier `"max_tools"`. | `remaining_life_units_by_tool` |
| ID-Sammlung | `members_from` und `max_length` | **`members_from`** nennt das Verzeichnis der möglichen IDs, hier `"objects"`. Pro ID wird nur die Mitgliedschaft mit `1` oder `0` markiert. **`max_length`** nennt den Kapazitätsschlüssel, hier `"max_entities"` für 43 Plätze. | `policy_trigger_sender_ids` |

Diese Schema-Angaben sind **Anweisungen für `FieldEncoder`**, keine
zusätzlichen Zustandsdaten der Fabrik. Bei `max_length` steht der Name eines
Kapazitätswerts, nicht direkt die Anzahl der Plätze.

**Zuerst die beiden Kennzeichnungen**

Jedes beschriebene Feld beginnt mit zwei Zahlen:

```text
present → Ist das Feld vorhanden?
known   → Ist sein Wert gesetzt, also nicht None?
```

Auch der ganze Kontext ist ein Datensatz und beginnt deshalb mit `[1, 1]`.
Danach folgen die Zahlenabschnitte seiner drei Felder.

<a id="zahlen-fehlende-werte-und-masken"></a>

**Das Zahlenfeld time**

Im Schema steht für `time` der Typ `float`. Auch ganze Zahlen wie `0`
sind als Eingabewert erlaubt. Ein Zahlenfeld hat fünf Spalten:

```text
[vorhanden, bekannt, skalierter Wert, positiv unendlich, negativ unendlich]
```

Die Formel `x / (1 + abs(x))` begrenzt den Zahlenbereich mathematisch auf
Werte zwischen `−1` und `1`. Große Beträge werden zusammengedrückt,
nicht abgeschnitten. `abs(x)` steht nur im Nenner; das Vorzeichen von `x`
bleibt erhalten:

```text
0  →  0 / (1 + 0) = 0       → [1, 1, 0,    0, 0]
1  →  1 / (1 + 1) = 0.5     → [1, 1, 0.5,  0, 0]
−3 → −3 / (1 + 3) = −0.75   → [1, 1, −0.75, 0, 0]
```

Für unsere Anfrage ist `time=0`, also wird `[1, 1, 0, 0, 0]` eingetragen.
Diese Umrechnung wird nicht gelernt; es werden keine Mittelwerte oder
Standardabweichungen aus Trainingsdaten berechnet.

Sonderfälle werden ausdrücklich behandelt:

```text
+inf → [1, 1,  1, 1, 0]  # positiv unendlich
−inf → [1, 1, −1, 0, 1]  # negativ unendlich
NaN  → Fehlermeldung
```

Echtes Unendlich und `NaN` werden damit nicht als Zahlen an das Netz
weitergegeben. `1` und `−1` sind normale endliche Eingabewerte.

<a id="wie-text-ids-und-ihre-verweise-kodiert-werden"></a>

**Die ID current_object_id**

Im Schema verweist `id_from="objects"` auf das Objektverzeichnis.
`RLObservationEncoder` legt dieses Verzeichnis beim ersten Kodieren an:
Er sortiert die vorhandenen Objekt-IDs mit `sorted` und vergibt ihre Kennungen
nach `(i + 1) / (N + 1)`. `i` beginnt bei null, `N` zählt die registrierten IDs.

In Example 5 gibt es 43 Objekt-IDs. `"Housing batch A:0"` ist der
16. Eintrag, also an Position `i=15`:

```text
Kennung = (15 + 1) / (43 + 1)
        = 16 / 44
        ≈ 0.36363637

Kodierter Feldabschnitt:
[1, 1, 0.36363637]
```

Der Nenner `44` bedeutet nicht, dass es 44 Objekte gibt. Die Regel verwendet
`N+1`, damit die Kennungen zwischen `0` und `1` liegen. Die Kennung bewertet
den Job nicht und wird nicht trainiert. Gezählt werden die tatsächlich
registrierten IDs, nicht die maximal vorbereiteten Zeilen.

`FieldEncoder` schlägt diese vorbereitete Kennung nach. Alle Objektverweise
auf `"Housing batch A:0"` verwenden dieselbe Kennung. Objektzustände können
sich ändern, ohne dass die Kennung neu vergeben wird. Stores und Werkzeuge
haben eigene Verzeichnisse; IDs aus verschiedenen Verzeichnissen werden
nicht miteinander gleichgesetzt. Eine unbekannte ID führt zu einem Fehler.

Der Kontext enthält nicht noch einmal den ganzen Jobzustand. Seine ID
verweist auf die passende Zeile der Objekttabelle:

```text
ID im Kontext:                  0.36363637
ID in Objektzeile 15:           0.36363637
Zustandsdaten in dieser Zeile:  Housing batch A:0
```

**Die ID-Sammlung policy_trigger_sender_ids**

Hier steht im Schema `members_from="objects"`. Das heißt:
**Für jede Objekt-ID wird nur markiert, ob sie in der gelieferten Sammlung
enthalten ist.** `max_length="max_entities"` verweist auf die Kapazität `43`.

In dieser ersten Anfrage sind alle 43 Objekte enthalten:

```text
[1, 1]        # Sammlung vorhanden und bekannt
43-mal die 1  # Jedes der 43 Objekte ist enthalten.
```

Wäre eine ID nicht enthalten, stünde an ihrem festen Mitgliedschaftsplatz
`0`. Reihenfolge und Wiederholungen in der gelieferten Sammlung ändern
diese Kennzeichnung nicht. Das sind keine 43 skalaren ID-Kennungen,
sondern 43 Ja/Nein-Angaben.

**Der fertige Kontextvektor**

Die vier Abschnitte werden direkt hintereinander geschrieben. Dasselbe
Ergebnis lässt sich mit NumPy so darstellen:

```python
import numpy as np

context_vector = np.array(
    [1, 1]                    # Ganzes Kontext-Dictionary
    + [1, 1, 0, 0, 0]         # time
    + [1, 1, 16 / 44]         # current_object_id
    + [1, 1] + [1] * 43,      # policy_trigger_sender_ids
    dtype=np.float32,
)
```

Das sind **`2 + 5 + 3 + 2 + 43 = 55` Zahlen in einem 1D-Vektor**.
NumPy zeigt dafür die Form `(55,)` an. Die gezeigten Dezimalwerte sind
teilweise gerundet; gespeichert wird mit `float32`.

<a id="entitäten-aktuelles-objekt-und-aktionen"></a>

##### 4. FieldEncoder kodiert die Entitätstabellen zeilenweise

Jetzt werden die Einträge aus `rows` kodiert. **Ein Aufruf verarbeitet eine
ganze Zeile**, zum Beispiel die Daten eines Jobs oder Stores:

```python
for name, table in self.tables.items():
    for index, key in enumerate(sorted(rows[name])):
        source = rows[name][key]
        result["entities"][name][index] = self.fields.encode(
            table["fields"], source, name,
        )
        result["entities"][name + "_mask"][index] = 1
```

Innerhalb jeder Zeile kodiert `FieldEncoder` die Felder nach ihrer
Beschreibung. Beim Job `"Housing batch A:0"` entstehen unter anderem:

| Feld | Rohwert | Zahlenabschnitt |
| --- | --- | --- |
| `released` | `False` | `[1, 1, 0]` |
| `queue_priority` | `0` | `[1, 1, 0, 0, 0]` |
| `completed_time` | `None` | `[1, 0, 0, 0, 0]` |
| `general_state` | `"intact"` | `[1, 1, 1, 0, 0]` |
| `processing_state` | `"unconfigured"` | `[1, 1, 0, 1, 0]` |

- **Boolean:** `False → 0`, `True → 1`, jeweils hinter `present` und `known`.
- **None:** `allow_none=True` erlaubt einen vorhandenen Schlüssel ohne
  gesetzten Wert. Der Schlüssel `completed_time` darf beim Job aber nicht fehlen.
- **Kategorie:** Bei `general_state` stehen nach den beiden Kennzeichnungen
  drei One-hot-Plätze für `intact`, `defect` und `scrap`.
- **ID-Sonderwert:** `processing_state` enthält normalerweise eine Produkt-ID.
  Für `unconfigured` und `defect` gibt es zusätzliche Kennzeichnungsspalten.

**Listen und ID-zu-Wert-Dictionaries**

Dieselbe Anfrage enthält für die Maschine `"SimMachine:Near basic:left"`:

```python
tool_type_names = ["Roughing tool", "Milling tool", "Drill tool"]

remaining_life_units_by_tool = {
    "Roughing tool": 48,
    "Milling tool": 32,
    "Drill tool": 28,
}
```

Beide werden zu **1D-Zahlenabschnitten der Maschinenzeile**. Gerundet:

**`tool_type_names` → 17 Zahlen**

```python
tool_type_names_encoded = np.array([
    1, 1,                    # Liste vorhanden und bekannt
    1, 1, 0.83333331,         # Roughing tool
    1, 1, 0.33333334,         # Milling tool
    1, 1, 0.16666667,         # Drill tool
    0, 0, 0,                 # Freier Platz
    0, 0, 0,                 # Freier Platz
], dtype=np.float32)
```

**`remaining_life_units_by_tool` → 42 Zahlen**

```python
remaining_life_units_by_tool_encoded = np.array([
    1, 1,                                    # Dictionary vorhanden und bekannt
    1, 1, 0.16666667, 1, 1, 0.96551722, 0, 0, # Drill tool: 28
    1, 1, 0.33333334, 1, 1, 0.96969700, 0, 0, # Milling tool: 32
    0, 0, 0, 0, 0, 0, 0, 0,                  # Kein Eintrag für Polishing tool
    0, 0, 0, 0, 0, 0, 0, 0,                  # Kein Eintrag für Precision tool
    1, 1, 0.83333331, 1, 1, 0.97959185, 0, 0, # Roughing tool: 48
], dtype=np.float32)
```

**Routen**

Eine Route des aktuellen Jobs enthält diese beiden geordneten Folgen:

```python
operation_sequence = [
    "Rough blank A", "Basic housing milling", "Housing finishing",
]
machine_sequence = ["Near basic", "Near basic", "Near finishing"]
```

Die Namen werden über das Operations- beziehungsweise Maschinenverzeichnis
in ID-Kennungen umgerechnet. Die Reihenfolge bleibt erhalten. Jede Folge
ergibt hier **11 Zahlen**: zwei Kennzeichnungen für die Liste und drei
Zahlen je ID. Die Feldabschnitte der Routenzeile sehen gerundet so aus:

```python
operation_sequence_encoded = np.array([
    1, 1,                    # Liste vorhanden und bekannt
    1, 1, 0.76923078,         # Rough blank A
    1, 1, 0.23076923,         # Basic housing milling
    1, 1, 0.46153846,         # Housing finishing
], dtype=np.float32)

machine_sequence_encoded = np.array([
    1, 1,                    # Liste vorhanden und bekannt
    1, 1, 0.69230771,         # Near basic
    1, 1, 0.69230771,         # Near basic erneut
    1, 1, 0.84615386,         # Near finishing
], dtype=np.float32)
```

Die vollständige Routenzeile hat **37 Zahlen**. Hinzu kommen die
Jobkennung und die beiden Restanzahlen. Beide Anzahlen sind hier `3`
und werden zu `3 / (1 + 3) = 0.75`:

```python
route_encoded = np.concatenate([
    np.array([1, 1], dtype=np.float32),             # Ganzer Datensatz
    np.array([1, 1, 0.36363637], dtype=np.float32),  # Housing batch A:0
    operation_sequence_encoded,                   # 11 Zahlen
    machine_sequence_encoded,                     # 11 Zahlen
    np.array([1, 1, 0.75, 0, 0], dtype=np.float32),  # 3 Operationen
    np.array([1, 1, 0.75, 0, 0], dtype=np.float32),  # 3 Maschineneinsätze
])
```

Die Routen werden vor der Kodierung vom ActionGenerator bereitgestellt.
Der Encoder übernimmt alle Alternativen und ihre Restanzahlen in `routes`;
er sucht keinen besten Weg aus.

**Übrige Tabellen und Zeilenmasken**

Konfigurationstabellen und `selected_actions` werden durch dieselbe Schleife
kodiert. `machines` enthält Maschinenkonfigurationen, `objects` die laufenden
Zustände. `selected_actions` enthält nur die vorgemerkten Aktionen dieser
Auswahlrunde.

Ein tatsächlich vorhandener Eintrag bekommt Zeilenmaske `1`. Auch der
leere Store `"start"` mit `count=0` ist eine echte Zeile. Unbenutzte vorbereitete
Zeilen bleiben null und bekommen Maske `0`; sie sind keine fehlerhaften Datensätze.

##### 5. FieldEncoder kodiert die angebotenen Aktionen

Die zwei Kandidaten behalten ihre Reihenfolge:
`0 → release_job`, `1 → wait_job`. Jeder Kandidat wird als ganze Zeile kodiert:

```python
for index, action in enumerate(request.candidates):
    result["candidates"]["features"][index] = self.fields.encode(
        self.candidate_schema, action, "candidate",
    )
    result["candidates"]["mask"][index] = 1
```

`action_type` ist eine Kategorie mit 16 möglichen Werten:

```text
release_job → [1, 1, 1, 0, ...]
wait_job    → [1, 1, 0, 1, ...]
```

Nach `present` und `known` folgen 16 One-hot-Plätze. Der Feldabschnitt hat
deshalb 18 Zahlen. `...` kürzt hier nur die weiteren Plätze ab.

Der **Payload** wird wie ein Dictionary mit Unterfeldern kodiert:

| Kandidat | Feld | Zahlenabschnitt |
| --- | --- | --- |
| Freigeben | `released=True` | `[1, 1, 1]` |
| Freigeben | `release_time=0` | `[1, 1, 0, 0, 0]` |
| Warten | `released` fehlt | `[0, 0, 0]` |
| Warten | `release_time` fehlt | `[0, 0, 0, 0, 0]` |

`allow_missing=True` erlaubt einen fehlenden Schlüssel; `allow_none=True`
würde dagegen einen vorhandenen Schlüssel mit Wert `None` erlauben.
Für `release_time` ist `None` nicht erlaubt. Außerdem prüft
`RLObservationEncoder` die Pflichtfelder je Aktion: Eine Freigabe braucht
`release_time`, eine Warteaktion nicht.

Der leere Payload `{}` macht die Warteaktion **nicht** zur Auffüllzeile.
Beide Aktionen sind angeboten und bekommen Belegungsmaske `1`:

```python
# Zwei echte Kandidaten, danach 35 unbenutzte Plätze:
np.array([1, 1] + [0] * 35, dtype=np.int8)
```

Eine Kandidatenzeile hat `2 + 18 + 121 = 141` Zahlen für Datensatz,
Aktionstyp und Payload. Bei `selected_actions` kommen drei Zahlen für
`target_id` dazu: insgesamt 144.

Die Belegungsmaske sagt nur, welche Zeilen vorhanden sind. Die zusätzliche
**Wartemaske des Actors** kann die angebotene Warteaktion später sperren,
weil auch eine andere gültige Aktion möglich ist.

<a id="wie-daraus-die-vollständige-netzeingabe-entsteht"></a>

##### 6. SpineRLEnv speichert das fertige Ergebnis

`encode()` gibt das gefüllte Ergebnis zurück. `SpineRLEnv` speichert es mit
der bereits gezeigten Zuweisung:

```python
self._observation = self.encoder.encode(value)
```

<a id="dasselbe-beispiel-nach-der-kodierung"></a>

Gekürzt sieht das Dictionary so aus. `...` lässt nur lange Zahlenarrays
aus der Darstellung weg:

```text
self._observation = {
    "context": context_vector,              # 1D: 55 Zahlen
    "entities": {
        "objects": array([[...], ...]),     # 43 × 1597
        "objects_mask": array([...]),       # 43 Werte
        "stores": array([[...], ...]),      # 35 × 2609
        "stores_mask": array([...]),        # 35 Werte
        # Weitere Tabellen und ihre Zeilenmasken.
    },
    "candidates": {
        "features": array([[...], ...]),    # 37 × 141
        "mask": array([1, 1, 0, ..., 0]),    # 37 Werte
    },
}
```

**`context` ist ein 1D-Vektor. Die Entitäts- und Kandidatentabellen sind
getrennte 2D-Matrizen mit eigenen 1D-Masken.** Sie werden nicht zu einem
einzigen großen Zahlenvektor zusammengeklebt.

| Daten aus der Anfrage | Stelle im Ergebnis |
| --- | --- |
| `request.observation` | `context` und die Fabriktabellen in `entities` |
| `request.selected_actions` | `entities["selected_actions"]` mit Zeilenmaske |
| `request.candidates` | `candidates["features"]` und `candidates["mask"]` |

Die Anfrage enthält also Rohdaten; `self._observation` enthält die fertige
Netzeingabe. Bei dieser Kodierung wird keine neue Aktion ausgewählt.

#### Konkrete Eingabeformen für Example 5

Die Formen geben die vorbereiteten Plätze an, nicht die aktuelle Belegung.
In unserer Anfrage sind beispielsweise zwei von 37 Kandidatenplätzen und
19 von 43 Plätzen für vorgemerkte Aktionen belegt.

| Eingabefeld                          | Form           | Inhalt                                |
| ------------------------------------ | -------------- | ------------------------------------- |
| `context`                          | `(55,)`      | Kontextvektor                         |
| `entities["objects"]`              | `(43, 1597)` | Laufende Objektzustände              |
| `entities["stores"]`               | `(35, 2609)` | Stores und ihre Inhalte               |
| `entities["products"]`             | `(8, 25)`    | Produktkonfigurationen                |
| `entities["operations"]`           | `(12, 27)`   | Operationskonfigurationen             |
| `entities["machines"]`             | `(12, 59)`   | Maschinenkonfigurationen              |
| `entities["tools"]`                | `(5, 20)`    | Werkzeugkonfigurationen               |
| `entities["corridors"]`            | `(3, 61)`    | Korridorkonfigurationen               |
| `entities["layouts"]`              | `(1, 31)`    | Layoutkonfiguration                   |
| `entities["orders"]`               | `(8, 26)`    | Auftragskonfigurationen               |
| `entities["scenarios"]`            | `(1, 31)`    | Szenariokonfiguration                 |
| `entities["configuration_maxima"]` | `(1, 22)`    | Konfigurationsmaxima                  |
| `entities["selected_actions"]`     | `(43, 144)`  | Vorgemerkte Aktionen                  |
| `entities["routes"]`               | `(3024, 37)` | Rest-Routen aller Jobs                |
| `candidates["features"]`           | `(37, 141)`  | Zahlenzeilen der angebotenen Aktionen |
| `candidates["mask"]`               | `(37,)`      | Belegungsmaske der Kandidaten         |

Wertearrays verwenden `float32`, Zeilenmasken `int8` mit `0` oder `1`.
Die Arraygrößen stammen aus der Fabrikkonfiguration und dem Produktionsfall.
Ungültige Daten führen zu einem Fehler, nicht zu stillen Datenverlusten.
**Der Encoder rechnet Daten um; er trainiert kein Netz.**

<a id="netz-und-gespeicherte-modelle"></a>

#### Von den NumPy-Arrays zum Monte-Carlo-Actor

Der [Actor](sources/SpineML/Control/RLPolicy/MonteCarlo/MonteCarloPolicy.py)
wandelt die NumPy-Arrays mit `torch.as_tensor(..., device=self.device)` in
PyTorch-Tensoren um. Beim CUDA-Training liegen sie auf der GPU.
Zahlen werden als Gleitkommawerte, Masken als `True`/`False` verarbeitet.

Ein **Batch** enthält `B` Beobachtungen. Die Formen sind dann beispielsweise
`(B, 55)` für den Kontext und `(B, 43, 1597)` für die Objekte.

Der Actor hat **eigene gelernte Encoder**, also kleine neuronale Teilnetze:

```text
context                → context_encoder
entities["objects"]    → entity_encoders["objects"]
entities["stores"]     → entity_encoders["stores"]
weitere Entitätstabellen → jeweils eigenes Teilnetz
candidates["features"] → candidate_encoder
```

Der Kontext-Encoder verarbeitet den ganzen Kontextvektor. Die Tabellen-
und Kandidaten-Encoder verarbeiten jeweils die einzelnen Zeilen, mit
**denselben Gewichten innerhalb ihrer Tabelle**. Anders als `FieldEncoder`
lernen diese Teilnetze während des Trainings.

Für jede **Entitätstabelle** werden die gelernten Merkmale anschließend
spaltenweise durch Mittel- und Maximalwerte zusammengefasst.
Ein vereinfachtes Beispiel mit zwei Merkmalen:

```text
Merkmale von Objekt A: [0.2, 0.8]
Merkmale von Objekt B: [0.6, 0.4]
Auffüllzeile:          wird ignoriert, weil ihre Zeilenmaske 0 ist

Mittelwerte:          [0.4, 0.6]  → Durchschnitt je Spalte
Maximalwerte:         [0.6, 0.8]  → größter Wert je Spalte
```

In der ersten Spalte ist der Mittelwert `(0.2 + 0.6) / 2 = 0.4`
und der Maximalwert `0.6`. So entstehen zwei Zusammenfassungen der
Entitätstabelle. **Die Kandidaten bleiben dagegen einzeln erhalten**,
damit der Actor jede angebotene Aktion getrennt bewerten kann.

Über **ID-Verbindungen** nutzt der Actor außerdem passende Zeilen:
Verweist ein Ablagekandidat auf einen Zielpuffer, fließen dessen gelernte
Merkmale in die Bewertung dieses Kandidaten ein.

Daraus berechnet der Actor für jeden Kandidaten einen **Logit**, also einen
gelernten Auswahlwert. Ein Logit ist noch keine Wahrscheinlichkeit.
Auffüllplätze erhalten `-inf` und können nicht gewählt werden.

**Welche Aktionen bleiben auswählbar?**

Wir bleiben bei „Job freigeben“ und „Warten“. Zur Übersicht zeigen die
folgenden Vektoren nur die ersten drei Plätze; die weiteren Auffüllplätze
sind ausgelassen:

```text
Platz 0: Job freigeben
Platz 1: Warten
Platz 2: Auffüllplatz, keine Aktion
```

1. **Der Encoder kennzeichnet die angebotenen Kandidaten.** Beide Aktionen
   sind tatsächlich vorhanden und erhalten `1`. Der Auffüllplatz erhält `0`:

   ```text
   candidates["mask"] = [1, 1, 0]
   ```

2. **Der Actor übernimmt diese Angaben in seine interne Auswahlmaske.**
   `1` wird zu `True`, `0` zu `False`:

   ```text
   action_mask = [True, True, False]
   ```

3. **Die zusätzliche [Wartemaske](#welche-aktionen-das-netz-wählen-darf)
   sperrt freiwilliges Warten.** Weil „Job freigeben“ möglich ist, wird der
   Warteplatz in der internen Auswahlmaske auf `False` gesetzt:

   ```text
   action_mask = [True, False, False]
   ```

   **Die ursprüngliche `candidates["mask"]` bleibt `[1, 1, 0]`.** Sie sagt
   weiterhin nur, welche Aktionen angeboten wurden. Erst die interne
   Auswahlmaske sagt, welche davon das Netz wählen darf.

4. **Der Actor setzt gesperrte Logits auf `-inf`.** Angenommen, der berechnete
   Logit für „Job freigeben“ ist `1.2`; die anderen Plätze werden gesperrt:

   ```text
   Logits nach der Maskierung = [1.2, -inf, -inf]
   ```

5. **Aus diesen Logits entstehen die Auswahlwahrscheinlichkeiten.**
   Softmax ergibt hier:

   ```text
   Wahrscheinlichkeiten = [1.0, 0.0, 0.0]
   Gewählter Index       = 0
   ```

   Sowohl Ziehen aus dieser Verteilung als auch deterministisches `argmax`
   wählen hier Index `0`, weil nur „Job freigeben“ erlaubt ist.

**Ist ausschließlich Warten möglich, sperrt die Wartemaske es nicht.**
Dann bleibt Warten in der internen Auswahlmaske `True` und darf gewählt werden.

**Wie wird aus dem Index wieder die ursprüngliche Aktion?**

Die ursprüngliche Kandidatenliste bleibt in `RLSimulationPolicy` erhalten.
Sie enthält weiterhin die Aktionsnamen und ihre vollständigen Payloads:

```python
available_actions = [
    {  # Platz 0: Job freigeben
        "action_type": "release_job",
        "payload": {
            "processing_state": "Blank A",
            "release_time": 0,
            "target_store_id": "start",
            "released": True,
        },
    },
    {"action_type": "wait_job", "payload": {}},  # Platz 1: Warten
]
```

Das Netz bekommt die kodierten Zahlen dieser Anfrage und liefert hier
den **Index `0`**. `RLSimulationPolicy` übernimmt deshalb
`available_actions[0]`: die Aktion `release_job` mit genau dem oben gezeigten
Payload. **Es wird nichts zurückdekodiert.** Die ursprünglichen Daten
sind noch vorhanden; der Index wählt nur den passenden Listeneintrag aus.
`0` bezeichnet hier den ersten Eintrag dieser aktuellen Liste, nicht eine
fest im Netz hinterlegte Aktionsart.

Der nächste Abschnitt zeigt, wie `SpineRLEnv` Episoden startet und mit
`step(index)` die Auswahl an die Simulation weitergibt. Wie der Actor aus
Logits einen Index auswählt und beim Lernen seine Gewichte verändert,
steht im [Trainingsablauf](#zusammenspiel-von-trainer-netz-und-rl-umgebung).

<a id="reward-und-episodenende"></a>

### 3. RL-Umgebung, Belohnung und Seeds

Der Actor kann nun aus einer Anfrage einen Kandidatenindex auswählen.
Damit daraus ein vollständiger Simulationslauf wird, muss die Umgebung
Episoden starten, Indizes entgegennehmen und Ergebnisse zurückmelden.
Danach lässt sich festlegen, wie lange eine Episode laufen darf, welcher
Zufall verwendet wird und wie ihr Ergebnis belohnt wird.

#### Die Schnittstelle zur Simulation

[`SpineRLEnv`](sources/SpineML/Control/RLPolicy/Shared/SpineRLEnv.py) stellt
die Gymnasium-Schnittstelle für unsere Salabim-Simulation bereit.
Gymnasium legt fest, welche Methoden eine RL-Umgebung anbieten soll.
Dadurch kann der Trainer unsere Fabrik bedienen, ohne die Salabim-Objekte
oder die Roboterklassen kennen zu müssen:

- `reset(seed=...)` startet eine neue Episode und liefert
  `(observation, info)`.
- `step(index)` übergibt den gewählten Kandidatenindex und liefert
  `(observation, reward, terminated, truncated, info)`.
- `close()` beendet die Nutzung der Umgebung und räumt ihre laufende
  Simulation auf. Für die nächste Episode während des Trainings ist
  dagegen `reset()` zuständig.

`observation` enthält die kodierte Beobachtung. `reward` ist die
Belohnungszahl; `info` enthält Zusatzangaben wie den Abbruchgrund.
Solange die Episode weiterläuft, ist die zurückgegebene Beobachtung die
Eingabe für die nächste Auswahl.
Dass zunächst auch ein anderes wartendes Objekt an die Reihe kommen kann, ist unter
[Kandidaten und Aktionsauswahl](#kandidaten-beobachtung-und-aktionsmaske) erklärt.

Für das parallele Sammeln laufen mehrere Python-Prozesse. Ein solcher
Prozess heißt hier **Worker**. Jeder Worker enthält eine eigene `SpineRLEnv`
und führt darin eine Episode nach der anderen aus.

`_EpisodeInfo` und `EpisodeSeedWrapper` sind **Zusatzschichten um deine
eigentliche RL-Umgebung `SpineRLEnv`**. Sie starten keine eigenen zusätzlichen
Simulationen.

```text
_EpisodeInfo
    └── EpisodeSeedWrapper
            └── SpineRLEnv
```

**Beim Start einer Episode läuft es so:**

```text
_EpisodeInfo.reset()
    → startet die Stoppuhr für die reale Laufzeit
    → ruft EpisodeSeedWrapper.reset() auf
        → wählt beispielsweise Simulations-Seed 42
        → ruft SpineRLEnv.reset(seed=42) auf
            → startet die Salabim-Episode
```

**Bei einer Aktionsauswahl wird derselbe Index nach innen weitergegeben:**

```text
_EpisodeInfo.step(0)
    → EpisodeSeedWrapper.step(0)
        → SpineRLEnv.step(0)
```

Das Ergebnis kommt anschließend in umgekehrter Richtung zurück:

```text
SpineRLEnv
    → EpisodeSeedWrapper
        → _EpisodeInfo
            → zurück zum Sammler
```

Dabei erledigen die Hüllen ihre Zusatzaufgaben:

- **`EpisodeSeedWrapper`:** Merkt sich abgeschlossene Episoden, damit beim
  nächsten Start der nächste Seed verwendet wird. Ein Zeitlimit wird für
  das Training ebenfalls als Episodenende behandelt.
- **`_EpisodeInfo`:** Misst die Laufzeit und erstellt die Abschlussinformationen.

  Mit **Laufzeit** ist die **tatsächlich vergangene Zeit für eine Episode auf
  dem PC** gemeint: vom Beginn von `reset()` bis zur Rückgabe des letzten
  `step()`. Dazu gehören Simulation, Aktionsauswahl und Wartezeiten –
  **nicht das anschließende Lernen**.

  **Tatsächliches Messergebnis:** Die erste protokollierte Episode des
  Trainings `mc_masked_baseline_1000` lief mit Worker `1` und Simulations-Seed
  `2`. Sie schloss 24 von 24 Jobs ab. Quelle: erster Eintrag in
  [`episodes.jsonl`](trained_models/monte-carlo/mc_masked_baseline_1000/episodes.jsonl).

  ```text
  In der simulierten Fabrik vergingen:                 863 Stunden
  Auf dem damaligen Trainingsrechner dauerte der Lauf: 90.2343 Sekunden

  episode_elapsed_seconds = 90.2343022999994  # Reale Episodenlaufzeit auf dem Rechner [Sekunden]
  simulation_time         = 863.0             # Simulationsuhr am Episodenende [simulierte Stunden]
  ```

  Das sind ungefähr 1 Minute und 30 Sekunden reale Laufzeit für diese
  einzelne Episode, keine feste Dauer für alle Episoden.

  **`episode_summary` ist der Abschlussbericht dieser einen Episode als
  JSON-Text.** Er enthält die Zusatzinfos der Umgebung und die von
  `_EpisodeInfo` ergänzten Angaben.

  **Die beiden Zeit-Schlüssel haben unterschiedliche Bedeutungen und Einheiten:**

  - **`episode_elapsed_seconds` → reale Episodenlaufzeit in Sekunden.**
    Hier: ungefähr 90 Sekunden auf dem Trainingsrechner. Im gespeicherten
    Episodenprotokoll heißt dieses Feld `elapsed_seconds`.
  - **`simulation_time` → Stand der simulierten Fabrikuhr am Episodenende
    in Stunden.** Hier: 863 simulierte Stunden seit Simulationsbeginn,
    **nicht 863 Sekunden Rechenzeit**. Im gespeicherten Episodenprotokoll
    heißt dieses Feld `simulation_end_time`.

  Gekürzter Ausschnitt mit den protokollierten Werten dieser Episode,
  unter den Feldnamen aus den Abschlussinfos:

  ```json
  {
    "training_worker_number": 1,
    "episode_seed": 2,
    "episode_elapsed_seconds": 90.2343022999994,
    "simulation_time": 863.0,
    "global_cost": 15.47543059743043,
    "metrics": {
      "completed_jobs": 24,
      "unfinished_jobs": 0
    }
  }
  ```

  `training_worker_number` ist die Worker-Nummer. Die Prozess-ID
  (`worker_pid`) wird ebenfalls von `_EpisodeInfo` ergänzt, ist aber im
  gespeicherten Episodenprotokoll nicht enthalten und deshalb hier ausgelassen.

  **Während der Episode:** `episode_summary = ""`

  **Am Episodenende:** JSON-Text mit diesen Abschlussinformationen.

**Kurz: `SpineRLEnv` bedient die Simulation, `EpisodeSeedWrapper` verwaltet
die Seeds und `_EpisodeInfo` die Laufzeit und Abschlussinformationen.**

`SpineRLEnv` startet pro Episode einen Simulationsthread; die Episoden eines
Workers laufen nacheinander. Parallele Simulationen laufen in getrennten
Worker-Prozessen, weil die Simulation auch **prozessweit geteilte
Zufallsgeneratoren** nutzt. So beeinflussen die Worker nicht gegenseitig
diese Zufallszustände.

<a id="kalibrierung-und-seeds"></a>

#### Zeitreferenzen und automatische Zeitgrenze

Vor einem neuen Training führt `calibrate_references()` vollständige
Standardheuristik-Läufe aus. Daraus entstehen die Mittelwerte für vier
Zeitreferenzen: Produktionsdauer, Gesamtverspätung, Transportzeit und
Werkzeugwechselzeit. Spätere Zeitkennzahlen werden durch diese Referenzen
geteilt. Qualitätsquoten gehen direkt in die gewichtete Bewertung ein.

Hier sind **zwei unterschiedliche Zeitgrenzen** zu unterscheiden.

**1. Grenze für die simulierte Fabrikzeit**

Die Standardheuristik simuliert die Fabrik mit mehreren Seeds. Dabei werden
dieselbe Heuristik und dieselben Standardgewichte verwendet. Die längste
gemessene Simulationszeit dieser vollständigen Läufe wird verdoppelt:

```text
Zeitgrenze = ceil(längste tatsächliche Heuristik-Endzeit × 2)
```

`ceil` rundet das Ergebnis gegebenenfalls auf die nächste volle Stunde auf.
`env.now()` ist dabei **die Fabrikuhr am Ende des gesamten Heuristiklaufs**,
nicht der Fertigstellungszeitpunkt eines einzelnen Jobs.

**Die Zeitreserve entsteht durch den Faktor `2`:** Die RL-Steuerung bekommt
zusätzliche simulierte Zeit gegenüber dem längsten Heuristiklauf. Sie muss
die Jobs also nicht genauso schnell fertigstellen wie die Standardheuristik.
Mehr erlaubte Zeit garantiert aber nicht, dass die Steuerung alle Jobs
fertigbekommt.

**Zweck dieser Zeitgrenze:** Sie ist eine Sicherheitsgrenze für unvollständige
RL-Episoden. Die zusätzliche Zeit gibt der RL-Steuerung Spielraum; die Grenze
sorgt dafür, dass ein Lauf nach dieser simulierten Zeit nicht weiterläuft,
wenn noch Jobs unfertig sind.

**Erreicht eine Trainingsepisode die Grenze und sind noch Jobs unfertig,
meldet `SpineRLEnv`: `terminated=False, truncated=True`.** Das ist ein
Zeitlimit-Abbruch, kein regulärer Abschluss aller Jobs. Beim Training wird
dieser Abbruch für die Return-Berechnung als endgültiges Episodenende
behandelt, wie unter [Wie eine Episode endet](#wie-eine-episode-endet) erklärt.

Gemeint sind simulierte Fabrikstunden, nicht Sekunden auf dem PC.
Für die automatische Berechnung dieser Grenze sind mindestens zwei
unterschiedliche Seeds mit vollständig abgeschlossenen Heuristikläufen nötig.

**2. Technische Wartezeit: `response_timeout=120`**

- **Nächste Nachricht:** Der Trainingsprozess wartet standardmäßig höchstens
  **120 reale Sekunden** auf eine Antwort der Simulation.
- **Keine Antwort:** Bleibt die Nachricht aus, wird dies als technisches
  Problem behandelt.
- **Threadende:** Beim Beenden einer Episode wartet die Umgebung ebenfalls
  höchstens **120 reale Sekunden** auf das Ende ihres Simulationsthreads.

Die übrigen Einstellungen bedeuten:

- **Gespeicherte Bewertungsgrundlage:** In `manifest.json` stehen die
  Referenzwerte aus den Heuristikläufen, die globalen Bewertungsgewichte und
  die Simulationszeitgrenze. Beim Fortsetzen des Trainings oder Auswerten
  des Netzes werden diese Angaben aus der Datei geladen. Referenzwerte und
  Zeitgrenze werden dafür nicht durch neue Heuristikläufe neu berechnet.
  So bleibt die Bewertungsgrundlage dieselbe.
- **Kein Entscheidungslimit:** Es gibt keine feste Höchstzahl an Aktionsauswahlen.

#### Welche Seeds wofür verwendet werden

Ein **Seed** ist der Startwert eines Zufallsgenerators.

**Wir verwenden zwei getrennte Seed-Arten gleichzeitig:** einen
**Trainings-Seed für das Lernprogramm** und **Simulations-Seeds für die Fabrik**.
Beispielsweise wird das Netz mit Trainings-Seed `201` erstellt und steuert
anschließend eine Fabrikepisode mit Simulations-Seed `1`.

##### Trainings-Seed `201`: für das Netz und den Lernablauf

Beim Webtraining setzt `MonteCarloModel` beim Erstellen eines neuen
Netzes den Zufall im Lernprogramm auf den Startwert `201`. Dieser Seed gehört also zum
**Erstellen und Trainieren des Netzes**, nicht zur Fabriksimulation.

**Mit `201` möchten wir bei einem neu gestarteten Trainingsversuch konkret Folgendes wiederholbar machen:**

- **Startgewichte:** Bei gleichem Netzaufbau startet das Netz mit denselben Gewichten und Bias-Werten.
- **Aktionszufall:** Die Zufallsfolge für das Ziehen von Aktionen beginnt gleich. Dieselben Aktionen entstehen aber nur bei gleichen Wahrscheinlichkeiten und gleichen Zufallsaufrufen.
- **Mischreihenfolge:** Bei denselben gesammelten Daten kann dieselbe Reihenfolge für die Lern-Minibatches entstehen.

**Wozu?** Wenn wir beispielsweise zwei Lernraten vergleichen, sollen die
Versuche nicht schon mit unterschiedlichen zufälligen Startgewichten
beginnen. Wir wollen den Einfluss unserer Änderung besser erkennen.

**Der Seed garantiert trotzdem keinen vollständig identischen Trainingsverlauf**,
insbesondere nicht über unterschiedliche Rechner und GPUs hinweg.

Die GPU berechnet beispielsweise die Netz-Ausgaben und Gradienten.
Unterschiedliche Geräte oder Softwareversionen können Rechenschritte anders
ausführen. Weil Gleitkommazahlen nur begrenzt genau sind, können dabei
**kleine Rundungsunterschiede** entstehen. Über viele Gewichtsupdates kann
daraus ein anderer Trainingsverlauf entstehen.

##### Simulations-Seeds: für die Fabrikläufe

Diese Seeds bestimmen den Zufall innerhalb der Fabrik, zum Beispiel bei
Defekten. Sie werden unabhängig vom Trainings-Seed `201` festgelegt.
Die Nummern **1 bis 4** unten bezeichnen **Ablaufschritte**, keine Seed-Werte.
Die tatsächlich verwendeten Simulations-Seeds stehen jeweils in der Überschrift:

1. **Vor dem Training: Seeds `31–40`**

   Die zehn vollständigen Simulationsläufe mit derselben Standardheuristik
   liefern die Grundlage für beides:

   - **Referenzwerte:** Für jede der vier Zeitkennzahlen berechnen wir den
     Mittelwert über die zehn Läufe.
   - **Simulationszeitgrenze:** Wir nehmen den **längsten Simulationsendzeitpunkt**
     dieser zehn Läufe und verdoppeln ihn:

     ```text
     Zeitgrenze = ceil(längste Heuristik-Endzeit × 2)
     ```

   **Für die Zeitgrenze verwenden wir also nicht den Mittelwert.** Es entsteht
   eine gemeinsame Grenze für die Trainingsepisoden, nicht zehn verschiedene Grenzen.

2. **Beim Training: Seeds `1–30`**

   Mit diesen Simulations-Seeds sammelt das Netz seine Lernerfahrungen. Sie werden wiederholt verwendet.

3. **Zwischenprüfungen: Seeds `41, 42`**

   **Diese Prüfungen werden tatsächlich während des Trainings ausgeführt.**
   Der Ablauf ist:

   ```text
   100 Episoden lernen mit Seeds 1–30
   → Netz mit Seeds 41 und 42 prüfen
   → Prüfergebnisse speichern
   → weitere 100 Episoden lernen
   → erneut auf denselben Prüffällen prüfen
   ```

   **Was bringen die Ergebnisse?** Wir können die Zwischenstände vergleichen:

   - Werden die Kosten kleiner?
   - Werden mehr Jobs fertig?
   - Gibt es weniger Zeitlimit-Abbrüche?

   **Die Prüfung macht das Netz nicht besser – sie zeigt uns, ob das bisherige
   Lernen etwas gebracht hat.**

   Aktuell werden die Ergebnisse **nur protokolliert**. Schlechte Ergebnisse
   ändern nicht automatisch die Lernrate oder die Gewichte; es wird auch
   nicht automatisch der beste Zwischenstand ausgewählt. Danach läuft das
   Training mit `1–30` weiter, solange das Episodenbudget noch nicht ausgeschöpft ist.

4. **Abschließender Steuerungsvergleich: Seeds `91–100`**

   Diese Fälle bleiben vom Training getrennt. Netz, Heuristik und Zufallssteuerung werden mit denselben Test-Seeds verglichen.

Die konkreten Nummern sind frei gewählt. **Wichtig ist, Lern- und Prüffälle getrennt zu halten.**

#### Wie eine Episode endet

`terminated` und `truncated` sind Wahrheitswerte, die das Episodenende melden:
`terminated` bedeutet reguläres Ende der Aufgabe, `truncated` einen Abbruch
an einer äußeren Grenze, hier der simulierten Zeitgrenze.
Die Trainingshülle passt die Meldung eines Zeitlimits an:

| Situation                               | Direkte `SpineRLEnv`                   | `EpisodeSeedWrapper` beim Training     |
| --------------------------------------- | ---------------------------------------- | ---------------------------------------- |
| Alle Jobprozesse beendet                | `terminated=True`, `truncated=False` | unverändert                             |
| Zeitgrenze erreicht, Jobs noch unfertig | `terminated=False`, `truncated=True` | `terminated=True`, `truncated=False` |

**Die Endflags werden geändert, aber der tatsächliche Abbruchgrund bleibt in `info` erhalten.**

**1. `SpineRLEnv` meldet das Zeitlimit:**

```python
terminated = False
truncated = True
info["truncation_reason"] = "max_simulation_time"
```

**2. `EpisodeSeedWrapper` ändert die Flags für das Lernen:**

```python
terminated = True
truncated = False
info["training_limit_terminated"] = True
```

`info["truncation_reason"]` bleibt dabei unverändert. Wir wissen also weiterhin:
**Die Simulation wurde wegen des Zeitlimits beendet.**

**3. `_EpisodeInfo` verpackt diese Zusatzinfos anschließend als JSON-Text:**

```python
info = {"episode_summary": "...JSON-Text mit den Abschlussinfos..."}
```

Dabei wird zwar das äußere `info`-Dictionary ersetzt, **sein bisheriger
Inhalt steckt aber im JSON-Text**. Die Endflags werden von `_EpisodeInfo`
nicht wieder zurückgeändert.

1. **Der Wrapper verändert den Reward nicht.**

   `SpineRLEnv` hat die Abschlussbelohnung bereits berechnet – einschließlich
   der Abbruchkosten beim Webtraining. `EpisodeSeedWrapper` übernimmt
   diesen Reward und ändert nur die Endflags.

2. **Beim Zeitlimit ist dieser Trainingsversuch vorbei.**

   **Beim Zeitlimit wird der Lauf so bewertet, wie er dann tatsächlich dasteht**
   – einschließlich seiner unfertigen Jobs.

   Beim Webtraining erhalten die Zwischenschritte Reward `0`. Am Ende wird
   der Abschlussreward berechnet:

   ```text
   Aktion 1 → Reward 0
   Aktion 2 → Reward 0
   Zeitlimit erreicht → Abschlussreward

   Return = 0 + 0 + Abschlussreward
   ```

   Das gilt hier mit `gamma=1`.

   **Wir rechnen keine erfundene zusätzliche Belohnung dazu**, nach dem Motto:
   „Wenn die Simulation weitergelaufen wäre, wären die restlichen Jobs
   vielleicht noch fertig geworden.“

   Kurz: **Bewertet wird der tatsächlich beendete Versuch, nicht eine mögliche Fortsetzung.**

3. **Ein technischer Fehler ist etwas anderes als ein Zeitlimit-Abbruch.**

   - **Simulierte Zeitgrenze erreicht:** gültiges Episodenergebnis, das
     bewertet und zum Lernen verwendet wird.
   - **Simulation stürzt ab oder antwortet nicht:** technischer Fehler.
     Daraus wird nicht einfach ein normaler Trainingslauf mit einer
     Abschlussbelohnung gemacht.

**Kurz: Ein erfolgloser Simulationslauf liefert Lerndaten. Eine kaputte
Kommunikation liefert eine Fehlermeldung.**

#### Belohnung beim Webtraining

Während der Episode erhält der Actor bei jedem Schritt den Reward $0$.
Erst am Ende bewertet die RL-Umgebung den Produktionslauf. Je kleiner die
Trainingskosten sind, desto größer ist die Endbelohnung.

$$
K_{\mathrm{Training}} = K_{\mathrm{global}} + 20 \cdot \frac{U}{N} + 30 \cdot I_{\mathrm{Zeitlimit}}
$$

$$
R_{\mathrm{Ende}} = \frac{1}{1 + K_{\mathrm{Training}}}
$$

| Größe | Bedeutung |
|---|---|
| $K_{\mathrm{global}}$ | [Globale Bewertungszahl](#globale-bewertungszahl) aus Produktionsdauer, Verspätung, Transportzeit, Werkzeugwechselzeit und Qualität |
| $U/N$ | Anteil der noch unfertigen Jobs $U$ an allen Jobs $N$ |
| $I_{\mathrm{Zeitlimit}}$ | $1$ bei Abbruch wegen der simulierten Zeitgrenze, $0$ bei regulärem Abschluss |

##### Wann ist eine Episode regulär beendet?

Eine Episode endet regulär, sobald alle Jobs ihren Prozess beendet haben.
Auch ein herabgestuftes Produkt oder ein als Ausschuss ausgeschleuster Job
kann abgeschlossen sein. Die Qualitätsverluste gehen in die globale
Bewertung ein. Bei regulärem Abschluss entfallen beide Zuschläge.

##### Wie wird Warten behandelt?

Die **Wartemaske** sperrt Warten, sobald für das betreffende Objekt mindestens
eine gültige produktive Aktion verfügbar ist. Andernfalls bleibt Warten
erlaubt. Es gibt weder einen direkten Abzug pro Warteschritt noch einen
Zuschlag für die Wartequote im Endreward (`training_wait_weight=0`).
Verlängert sich durch Warten die Produktionsdauer, kann sich das trotzdem
auf die globale Bewertung auswirken.

##### Warum gibt es Zuschläge für Zeitlimit und unfertige Jobs?

Bei einem Zeitlimit erfasst `global_cost` nur die Produktion bis zum Abbruch.
Ein Lauf mit vielen offenen Jobs kann dadurch günstig erscheinen. Der feste
Zuschlag von **30 Punkten** bewertet das Verfehlen des Zeitziels. Weitere
**0 bis 20 Punkte** berücksichtigen, wie viel Arbeit noch offen ist.

In [`example_5.py`](sources/simulationexamples/example_5.py) gibt es 24 Jobs.
Jeder offene Job erhöht die Kosten um $20/24 \approx 0{,}83$ Punkte.
Die [zehn Referenzläufe der Standardheuristik](trained_models/monte-carlo/mc_masked_baseline_1000/manifest.json)
mit den Seeds 31 bis 40 ergaben im Mittel **11,99 Punkte**. Dieser Wert
ergibt sich aus den gespeicherten Produktionskennzahlen, Referenzzeiten
und globalen Bewertungsgewichten.

Für das folgende Rechenbeispiel nehmen wir in allen drei Fällen
**10 Punkte** als globale Kosten an. Dieser frei gewählte Beispielwert
macht die Wirkung der Zuschläge sichtbar und liegt unter dem gemessenen
Mittelwert der Heuristik.

| Ergebnis | Offene Jobs | Zuschlag für offene Jobs | Zuschlag für Zeitlimit | Trainingskosten | Endreward |
|---|---:|---:|---:|---:|---:|
| Regulär beendet | 0 von 24 | 0 | 0 | 10 | 1/11 ≈ 0,0909 |
| Zeitlimit | 6 von 24 | 5 | 30 | 45 | 1/46 ≈ 0,0217 |
| Zeitlimit | 24 von 24 | 20 | 30 | 60 | 1/61 ≈ 0,0164 |

##### Wie wurden 20 und 30 gewählt, und wann müssen sie überprüft werden?

Die [ursprünglichen Versuchsnotizen](https://github.com/ghackenberg/SpineML/blob/fc63fdd082f0c33c85a81920b80190749a2292ea/docs/training/TOTAL_COST_V3.md)
dokumentieren 20 und 30 als **heuristisch gewählte Hyperparameter**.
Das Webtraining verwendet diese Werte für jedes Layout. Es berechnet sie
weder aus den Referenzläufen noch bei der Optimierung der Heuristik.

In der [deterministischen Prüfung nach 1.000 Episoden](trained_models/monte-carlo/mc_masked_baseline_1000/development_1000_deterministic.json)
schloss der Actor auf beiden Entwicklungs-Seeds alle 24 Jobs ab.
Die globalen Kosten betrugen 10,69 Punkte bei Seed 41 und 10,59 Punkte
bei Seed 42. Diese späteren Ergebnisse zeigen die Größenordnung der
Zuschläge. Sie waren **keine Grundlage für die ursprüngliche Wahl**.

##### Wie könnte man die Zuschläge aus Referenzkosten ableiten?

**Vorschlag für weitere Versuche.** Eine mögliche Alternative zu festen
Werten ist, die Zuschläge an den Kosten der Standardheuristik auszurichten.
Dazu berechnet man vor dem Training für dasselbe Layout den Mittelwert
der globalen Kosten aus $n$ vollständig abgeschlossenen Referenzläufen
mit denselben Bewertungsgewichten.

$$
\overline{K}_{\mathrm{Ref}} = \frac{1}{n}\sum_{i=1}^{n} K_{\mathrm{global},i}
$$

Dieser Mittelwert dient hier als Kostenmaßstab. Die Lernbaseline von
REINFORCE hat eine andere Aufgabe. Sie mittelt vergangene Episodenreturns
und wird zur Berechnung des Lernsignals verwendet.

**Faktor 2 – wie viel kostet jeder offene Job?**

Wir nehmen für das Rechenbeispiel mittlere Referenzkosten von **10 Punkten**
an. Der Faktor 2 legt den **maximalen Zuschlag** für unfertige Jobs fest.
Der volle Betrag fällt an, wenn alle Jobs offen sind.

$$
\lambda_{\mathrm{unfertig}} = 2 \cdot \overline{K}_{\mathrm{Ref}} = 2 \cdot 10 = 20
$$

Der **tatsächliche Zuschlag** ergibt sich durch Multiplikation mit dem
Anteil der offenen Jobs. In Example 5 sind das $U$ von insgesamt 24 Jobs.

$$
Z_{\mathrm{unfertig}} = \lambda_{\mathrm{unfertig}} \cdot \frac{U}{N}
= 2 \cdot \overline{K}_{\mathrm{Ref}} \cdot \frac{U}{N}
$$

| Offene Jobs | Anteil | Berechnung | Zuschlag in Punkten | Verhältnis zu den Referenzkosten |
|---:|---:|---:|---:|---:|
| 0 von 24 | 0 % | 2 × 10 × 0 | 0 | 0 % |
| 6 von 24 | 25 % | 2 × 10 × 0,25 | 5 | 50 % |
| 12 von 24 | 50 % | 2 × 10 × 0,50 | 10 | 100 % |
| 18 von 24 | 75 % | 2 × 10 × 0,75 | 15 | 150 % |
| 24 von 24 | 100 % | 2 × 10 × 1 | 20 | 200 % |

**Warum gerade 2?** Eine mögliche Vorgabe ist, dass bei **50 % offenen
Jobs** der Zuschlag genau **einmal** den Referenzkosten entspricht.
Dafür muss der Faktor die Hälfte ausgleichen, denn $2 \cdot 0{,}5 = 1$.
Erst bei **100 % offenen Jobs** beträgt der Zuschlag das **Doppelte** der
Referenzkosten. Wollte man schon bei 50 % offenen Jobs das Doppelte
ansetzen, bräuchte man Faktor 4, denn $4 \cdot 10 \cdot 0{,}5 = 20$.

**Faktor 3 – wann fallen die 30 Punkte für das Zeitlimit an?**

Eine zweite mögliche Vorgabe ist, dass ein Abbruch am Zeitlimit 50 % mehr
kosten soll als der **maximale** Zuschlag für offene Jobs. Bei maximal
20 Punkten sind 50 % davon weitere 10 Punkte. So ergeben sich 30 Punkte
oder das Dreifache der angenommenen Referenzkosten.

$$
\lambda_{\mathrm{Abbruch}} = 1{,}5 \cdot \lambda_{\mathrm{unfertig}}
= 1{,}5 \cdot 2 \cdot \overline{K}_{\mathrm{Ref}}
= 3 \cdot \overline{K}_{\mathrm{Ref}}
$$

Hier beziehen sich die **50 % auf die Höhe des maximalen Zuschlags**.
Wie viele Jobs noch offen sind, spielt für den Zeitlimitzuschlag keine
Rolle. Ausschlaggebend ist allein, warum die Episode endet.

$$
Z_{\mathrm{Zeitlimit}} = \lambda_{\mathrm{Abbruch}} \cdot I_{\mathrm{Zeitlimit}}
$$

| Episodenende | Berechnung | Zeitlimitzuschlag in Punkten |
|---|---:|---:|
| Regulärer Abschluss | 3 × 10 × 0 | 0 |
| Zeitlimit mit einem offenen Job | 3 × 10 × 1 | 30 |
| Zeitlimit mit 12 offenen Jobs | 3 × 10 × 1 | 30 |
| Zeitlimit mit 24 offenen Jobs | 3 × 10 × 1 | 30 |

**Beide Zuschläge zusammen.** Sind beim Zeitlimit 12 von 24 Jobs offen,
fallen 10 Punkte für die offenen Jobs und die vollen 30 Punkte für das
Zeitlimit an. Die Trainingskosten liegen damit **40 Punkte über den
globalen Produktionskosten**.

Die beiden Vorgaben sind Modellierungsentscheidungen. Die Rechnung zeigt,
wie sich daraus die Faktoren 2 und 3 ergeben. Ob diese Gewichtung für die
Produktionsziele geeignet ist, muss experimentell geprüft werden.

Bei anderen Referenzkosten würde die vorgeschlagene Skalierung die
folgenden Gewichte ergeben.

| Mittlere Referenzkosten | Maximaler Zuschlag für unfertige Jobs | Fester Zuschlag für Zeitlimit |
|---:|---:|---:|
| 5 | 10 | 15 |
| 10 | 20 | 30 |
| 11,9875 (Standardheuristik für Example 5) | 23,975 | 35,9625 |
| 15 | 30 | 45 |
| 50 | 100 | 150 |

Mit dem gemessenen Mittelwert für Example 5 würde die vorgeschlagene
Skalierung also rund **23,98 und 35,96 Punkte** ergeben. Im tatsächlichen
Webtraining bleiben die Zuschläge auf **20 und 30 Punkte** festgelegt.

##### Was ist bei einem neuen Fabriklayout zu prüfen?

Für ein neues Layout kann man zunächst mit 20 und 30 starten. Das Webtraining
normiert die Zeitkennzahlen bereits anhand der Referenzläufe für das jeweilige
Layout. Auch der Anteil offener Jobs berücksichtigt die Auftragszahl.
Eine größere Fabrik allein erfordert daher keine höheren Zuschläge.

Wenn sich die globalen Bewertungsgewichte ändern oder die normalisierten
Produktionskosten ungewöhnlich hoch ausfallen, können die festen Zuschläge
zu gering sein. Vergleiche dann die Trainingskosten vollständiger Läufe mit
denen von Läufen am Zeitlimit. Erhalten Episoden mit vielen offenen Jobs
regelmäßig einen höheren Reward als vollständige Episoden, lohnt sich eine
Sensitivitätsanalyse. Dafür kann man die festen Werte und die vorgeschlagene
Skalierung auf denselben Seeds testen und Abschlussquote, offene Jobs und
globale Produktionskosten getrennt auswerten.

##### Wo wird die Belohnung im Code berechnet?

- [`training_jobs.py`](sources/apps/_internal/training/training_jobs.py) legt die Einstellungen des Webtrainings fest.
- [`GlobalSimulationEvaluation.py`](sources/SpineML/GlobalEvaluation/GlobalSimulationEvaluation.py) berechnet `global_cost` aus den Produktionskennzahlen.
- [`TotalCost.py`](sources/SpineML/GlobalEvaluation/TotalCost.py) ergänzt die Zuschläge und berechnet die Endbelohnung.
- [`SpineRLEnv.py`](sources/SpineML/Control/RLPolicy/Shared/SpineRLEnv.py) gibt sie beim letzten Schritt der Episode zurück.

Frühere Rewardvarianten sind im [Entwicklungsanhang](#gesamtkosten-und-fruehere-rewardvarianten) beschrieben.

<a id="zusammenspiel-von-trainer-netz-und-rl-umgebung"></a>
<a id="was-ist-tianshou-was-ist-unsere-anbindung"></a>
<a id="zugehörige-code-dateien"></a>

### 4. Trainingsablauf

Damit ist beschrieben, wie eine einzelne Umgebung Episoden startet,
Aktionen entgegennimmt und Belohnungen zurückgibt. Der Trainingsablauf legt
nun fest, wie viele neue Episoden gesammelt werden und wann der Actor aus
diesen Daten lernt.

[`MonteCarloModel.learn()`](sources/SpineML/Control/RLPolicy/MonteCarlo/MonteCarloModel.py)
wiederholt `trainer.execute_epoch()`, bis das gesamte Episodenbudget erreicht ist.
Eine **Epoche** bedeutet hier: eine Gruppe vollständiger Episoden sammeln
und anschließend mit diesen Daten lernen.

Der **Collector** sammelt die Einträge aus den Worker-Umgebungen.
Der **Trainer** wechselt zwischen dieser Sammlung und dem Lernen.
**REINFORCE** berechnet aus den gesammelten Daten das Lernsignal;
**Adam** passt anschließend die Netzgewichte an.

Trainer, Collector, Policy-Hülle, REINFORCE und die Verwaltung der Worker
stammen aus Tianshou. Die Netzberechnungen, Gradienten und Adam-Schritte
führt PyTorch aus. Unser Code ergänzt das Actor-Netz, die Fabrikumgebung
und den mitwachsenden Puffer. Verbunden werden sie in
[`ReinforceTrainingComponents.py`](sources/SpineML/Control/RLPolicy/MonteCarlo/ReinforceTrainingComponents.py).

Alle Worker verwenden **denselben Actor**. Er rechnet im Trainingsprozess
auf der GPU über CUDA. Auch Collector und Puffer gehören zu diesem Prozess;
die Pufferdaten liegen im CPU-RAM, nicht im GPU-Speicher.
Die Fabriksimulationen laufen dagegen auf der CPU in getrennten Worker-Prozessen.

[![Architektur unseres Monte-Carlo-Trainings mit Tianshou: Trainer, Policy, Actor, REINFORCE, Collector, Teilpuffer und getrennte Worker-Prozesse](docs/diagrams/monte-carlo-tianshou.svg)](docs/diagrams/monte-carlo-tianshou.svg)

[Diagramm in Originalgröße öffnen](docs/diagrams/monte-carlo-tianshou.svg)

#### Die nummerierten Aufrufe im Diagramm

1. **Trainer → Collector: vollständige Episoden sammeln.**

   Tianshou ruft intern `collector.collect(n_step=None, n_episode=N)` auf.
   `N` ist die angeforderte Episodenzahl **insgesamt**, nicht je Worker.
   Bei vier Workern und `N=4` werden also insgesamt vier Episoden gesammelt.
   Für die letzte Sammlung wird nur noch die fehlende Episodenzahl angefordert.

   `n_step=None` deaktiviert eine feste Schrittanzahl als Sammelziel.
   Die gewöhnlichen `step()`-Aufrufe finden trotzdem statt.
   Vollständig heißt: Die Episode hat ihr Ende erreicht, auch wenn sie
   wegen eines Zeitlimits nicht erfolgreich war.
2. **Collector → Policy → Actor: Kandidatenindizes auswählen.**

   Der Collector gibt die aktuellen Worker-Beobachtungen gemeinsam an
   `policy(obs_batch)`. Die Tianshou-Hülle `DiscreteActorPolicy` ruft
   unseren `MonteCarloPolicy.forward()` auf.

   `Categorical(logits=...)` rechnet die Logits in Auswahlwahrscheinlichkeiten
   um und stellt eine Zufallsziehung nach diesen Wahrscheinlichkeiten bereit.
   Ein Beispiel mit drei gültigen Abholaktionen:

   | Kandidat               | Logit | Auswahlwahrscheinlichkeit |
   | ---------------------- | ----: | ------------------------: |
   | `0`: Job 1 aufnehmen | `2` |      ungefähr `66,5 %` |
   | `1`: Job 2 aufnehmen | `1` |      ungefähr `24,5 %` |
   | `2`: Job 3 aufnehmen | `0` |       ungefähr `9,0 %` |

   `dist.sample()` führt diese Ziehung aus und liefert den gewählten Index.
   Es kann auch Kandidat `1` oder `2` auswählen.
   Auffüllplätze und durch die Wartemaske ausgeschlossene Kandidaten
   erhalten keine Auswahlwahrscheinlichkeit.

   Bei vier aktiven Workern enthält das Ergebnisfeld `act` zum Beispiel:


   ```text
   tensor([2, 0, 1, 2], device='cuda:0')
   ```

   `act` ist einfach der Name des Ergebnisfelds für die gewählten Aktionen.
   Der Tensor enthält vier Zahlen: einen gewählten Index je Worker,
   in diesem Beispiel für Worker 0 bis 3 die Indizes `2`, `0`, `1`, `2`.
   **Während der gesamten Sammlung bleiben die Netzgewichte unverändert.**
   Der Vorwärtsdurchlauf berechnet Ausgaben, führt aber kein Lernen aus.
3. **Collector → VectorEnv → Worker: Aktionen ausführen und Einträge speichern.**

   `SubprocVectorEnv` ist die Tianshou-Klasse, über die der Collector mehrere
   RL-Umgebungen in getrennten Worker-Prozessen bedient. Sie bietet dafür
   `reset()`, `step()` und `close()` an und leitet die Aufträge an die
   jeweilige Worker-Umgebung weiter.

   Der Collector überträgt den Indextensor von der GPU auf die CPU
   und wandelt ihn in ein NumPy-Array um.
   Sein anschließender Aufruf entspricht vereinfacht:

   ```python
   indizes = np.array([2, 0, 1, 2])
   worker_nummern = np.array([0, 1, 2, 3])
   vector_env.step(indizes, worker_nummern)
   ```

   Worker 0 führt `env.step(2)` aus, Worker 1 `env.step(0)` usw.
   Der Index gehört immer zur Kandidatenliste des jeweiligen Workers.
   Die beiden [Gymnasium-Hüllen](#reward-und-episodenende) reichen ihn
   an `SpineRLEnv` weiter.

   Die VectorEnv wartet in unserer synchronen Sammlung auf alle
   angesprochenen Worker. Sie liefert fünf getrennte Gruppen zurück:
   Beobachtungen, Rewards, `terminated`, `truncated` und Infos.
   Jede Gruppe hat einen Eintrag je angesprochenem Worker,
   in der Reihenfolge der übergebenen Worker-Nummern.

   **Visualisierung: ein step()-Aufruf mit vier Workern**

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

   Aus jedem Schritt entsteht ein Erfahrungseintrag mit
   `obs` (Beobachtung vor der Auswahl), `act` (gewählter Index),
   `rew` (Belohnung), den beiden Endflags und `info` (Zusatzangaben).
   Der Collector speichert die Einträge mit
   `buffer.add(..., buffer_ids=...)`.

   Unser
   [`GrowingVectorReplayBuffer`](sources/SpineML/Control/RLPolicy/MonteCarlo/GrowingEpisodeBuffer.py)
   liegt im **RAM des Trainingsprozesses**, mit einem Teilpuffer je Worker.
   `buffer_ids` ordnet die Einträge diesen Teilpuffern zu.
   Ein Platz enthält einen solchen Entscheidungseintrag, nicht eine ganze Episode.
   Für jeden Eintrag bleibt erkennbar, welche Entscheidungen davor und danach
   zur selben Episode gehören. Das braucht REINFORCE, um die Belohnungen bis
   zum jeweiligen Episodenende zusammenzufassen.

   Mit `ignore_obs_next=True` wird die nächste Beobachtung nicht zusätzlich
   als eigenes Pufferfeld gespeichert. Sie wird trotzdem an den Collector
   und das Netz geliefert und beim folgenden Schritt als `obs` gespeichert.
   REINFORCE benötigt für den letzten Eintrag keine zusätzliche Folgebeobachtung.

   Werden die Plätze knapp, verdoppelt der Puffer die Teilpufferkapazitäten
   und übernimmt die vorhandenen Einträge. Dafür muss genügend RAM frei sein;
   „mitwachsend“ heißt nicht „unbegrenzt“.

   Auswahl, Umgebungsschritt und Speichern wiederholen sich bis zum Sammelziel.
   Für weitere Episoden setzt der Collector beendete Umgebungen mit `reset()` zurück.
   Vor dem Lernen prüft unser Collector, dass alle Episodendaten vollständig vorliegen.
4. **Trainer → REINFORCE: Returns und Lerngewichte berechnen.**

   Im selben `execute_epoch()` folgt intern
   `Reinforce.update(buffer=..., batch_size=..., repeat=1)`.
   `buffer.sample(0)` liest dafür **alle belegten Einträge aller
   Worker-Teilpuffer**; leere Reserveplätze werden nicht gelesen.

   Der Return fasst die Belohnungen vom jeweiligen Eintrag bis zum
   Episodenende zusammen. Beim heutigen `gamma=1` wird nichts zeitlich
   abgewertet. Ohne Zwischenstrafen ergibt sich zum Beispiel:

   ```text
   Gespeicherte Belohnungen:  [0,   0,   0.8]
   Zusätzlich berechnete Returns: [0.8, 0.8, 0.8]
   ```

   Die ursprünglichen Rewards bleiben erhalten.
   **Erst nach der Return-Berechnung werden die Einträge gemischt.**

   Das Webtraining verwendet außerdem `past-total-return` als **Lernbaseline**.
   Dieser Vergleichswert ist der Mittelwert der aufsummierten Rewards aller
   früheren Trainingsepisoden.

   ```text
   Lerngewicht = Return − Lernbaseline
   ```

   Am Trainingsanfang ist die Baseline `0`. Für eine Sammlung und alle
   zugehörigen Gewichtsupdates bleibt sie gleich. Erst danach fließen die
   gerade gesammelten Episoden in den Mittelwert für die nächste Sammlung ein.

   Die Lernbaseline ändert nur das Lernsignal, weder Reward noch Produktionskosten.
   Anders als die Heuristik-Zeitreferenzen dient sie nicht dazu, Zeitkennzahlen
   durch einen Referenzwert zu teilen.
5. **REINFORCE → Actor: den Loss der Minibatches berechnen.**

   Tianshou mischt die vorbereiteten Einträge und teilt sie mit
   `batch.split(...)` in kleine Gruppen, die **Lern-Minibatches**, auf.
   In einem Minibatch können Einträge verschiedener abgeschlossener Episoden
   und verschiedener Worker stehen. Ganze Episoden müssen nicht zusammenbleiben,
   weil der passende Return schon jedem Eintrag zugeordnet wurde.
   `batch_size` bestimmt ihre gewünschte Eintragszahl, nicht die Pufferkapazität.
   Ein letzter Rest kann mit dem vorigen Minibatch zusammengeführt werden.
   `repeat=1` bedeutet einen Durchgang über die Sammlung, nicht nur ein Gewichtsupdate.

   Für jeden Minibatch wird `policy(minibatch)` erneut aufgerufen.
   Die gespeicherten Beobachtungen laufen durch denselben Actor;
   in Salabim wird dabei keine Aktion noch einmal ausgeführt.
   Für den Loss zählt die aktuelle Wahrscheinlichkeit der **damals gespeicherten Aktion**.

   Beispiel: Im Eintrag steht Kandidat `1`, sein Return ist `0.8`.
   Der Actor gibt diesem Kandidaten jetzt Wahrscheinlichkeit `0.30`.
   Bei einer Lernbaseline von `0.5` ist sein Lerngewicht `0.3`:

   ```text
   Lerngewicht = 0.8 − 0.5 = 0.3
   Loss-Beitrag = −0.3 × ln(0.30) ≈ 0.361
   ```

   `ln` ist der natürliche Logarithmus.
   Der Loss ist die Rechengröße für das Lernen, keine neue Belohnung.
   REINFORCE mittelt die Beiträge aller Einträge zum Minibatch-Loss:

   ```text
   Loss = −Mittelwert(Lerngewicht × ln(Wahrscheinlichkeit der gespeicherten Aktion))
   ```

   Ein positives Lerngewicht liefert ein Signal zugunsten der gespeicherten
   Aktion, ein negatives dagegen. Ohne Lernbaseline ist das Lerngewicht
   einfach der Return. Die Loss-Zeile im Diagramm ist ohne Baseline verkürzt
   dargestellt; das Webtraining verwendet anstelle des Returns `G`
   das Lerngewicht `G − Lernbaseline`.
   Maßgeblich bleibt der Index aus dem Puffer. Ein möglicherweise erneut
   gezogener Index dieses Policy-Aufrufs wird für den Loss ignoriert.
6. **REINFORCE → Adam: die Netzgewichte anpassen.**

   `self.optim.step(loss)` führt intern diese Schritte aus:

   - `zero_grad()`: Gradienten des vorherigen Minibatches leeren.
   - `loss.backward()`: neue Gradienten berechnen; die Gewichte bleiben noch gleich.
   - Adam-`step()`: Gewichte und Biaswerte anhand der Gradienten und Lernrate ändern.

   **Ein Minibatch führt zu einem Gewichtsupdate.**
   Eine Lernphase enthält deshalb meist mehrere Gewichtsupdates,
   nicht genau eines pro Episode oder Sammlung.
   Für den nächsten Minibatch werden bereits die aktualisierten Gewichte verwendet.
   Schritte 5 und 6 wiederholen sich, bis die Sammlung einmal verarbeitet ist.

   Die zugehörigen Formeln werden nach dem vollständigen Ablauf unter
   [Gradienten und Adam](#gradienten-und-adam-im-detail) erklärt.

   <a id="wiederholungen-innerhalb-der-abfolge"></a>
7. **Trainer → Puffer: Platz für die nächste Sammlung freigeben.**

   `collector.reset_buffer(keep_statistics=True)` markiert die bisherigen
   Einträge als nicht mehr belegt. Sie werden nicht noch einmal zum Lernen
   verwendet. Der reservierte RAM bleibt für die nächste Sammlung verfügbar;
   er wird nicht nach jeder Epoche an das Betriebssystem zurückgegeben.
   `keep_statistics=True` behält Episodenstatistiken, nicht alte Lerndaten.
   Ist das gesamte Episodenziel noch nicht erreicht, beginnt die nächste
   Epoche mit dem aktualisierten Actor.

<a id="gradienten-und-adam-im-detail"></a>

#### Wie Gradienten und Adam die Gewichte ändern

Der vollständige Sammel- und Lernzyklus ist oben beschrieben. Hier folgen
die mathematischen Einzelheiten zu Schritt 6; dabei wird keine neue
Simulation ausgeführt.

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
g = -(1/N) * Summe_i [(q_i / p_i) * (∂p_i / ∂w)]
```

`p_i` ist die Wahrscheinlichkeit der gespeicherten Aktion von Eintrag `i`.
`q_i` ist sein Lerngewicht, im Webtraining Return minus Lernbaseline.
Die Lerngewichte gelten dabei als feste Zahlen.
`backward()` ändert noch keine Gewichte.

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

<a id="vergleichsergebnisse-im-browser-ansehen"></a>

### 5. Trainieren, speichern und vergleichen

Die zuvor beschriebenen Trainingsschritte werden im normalen Betrieb von
der gemeinsamen [Weboberfläche](sources/apps/web_app.py) gestartet und
überwacht. Installation und Startbefehl stehen unter
[Installation und Start](#installation-und-start).
Nach der Fabrikauswahl führt die Oberfläche zu diesen drei Aufgaben:

1. **Heuristikgewichte optimieren.** Der Prozesspool prüft Gewichtssätze
   und speichert `heuristic_weights.json` und `optimization_report.json`.
   Die Fabrikdatei bleibt unverändert.
2. **Passendes Netz bereitstellen.** Ein fertiges Netz wird anhand der
   Fabrikprüfsumme, Datenaufbereitung und Bewertungsziele erkannt.
   Die Prüfsumme ist ein Fingerabdruck des Inhalts der Fabrikdatei.
   Für Example 5 ist bereits eines vorhanden. Andernfalls startet
   **„Netz trainieren – 1.000 Episoden“** einen neuen Lauf.
3. **Steuerungen vergleichen.** Sobald optimierte Heuristikgewichte und
   ein fertiges Netz vorhanden sind, wird **„Steuerungsvergleich“** aktiv.
   Verglichen werden Zufallssteuerung, Standardheuristik, optimierte
   Heuristik und das Netz. Passende Heuristikgewichte werden automatisch geladen.

Die ersten beiden Aufgaben dürfen in beliebiger Reihenfolge erledigt
werden, aber nicht gleichzeitig. Während eines Auftrags bleiben
konkurrierende Starts und die Fabrikauswahl gesperrt.
Die Oberfläche zeigt, welche Voraussetzung noch fehlt.
Fabrikauswahl, Anzeigen und Aktualisieren starten keine Berechnung.

<a id="training-starten"></a>
<a id="wenn-ein-neues-netz-trainiert-werden-muss"></a>

#### Ein neues Netz trainieren

Voraussetzung ist funktionsfähiges CUDA. Die Simulation läuft auf der CPU,
das Netz auf der GPU; es gibt keinen automatischen CPU-Ersatz für das Netz.
Der Webstart verwendet 1.000 Episoden, höchstens zwei Worker,
Lernrate `0.0001` und Minibatchgröße `64`.
Die [Wartemaske](#welche-aktionen-das-netz-wählen-darf) gehört zur
Aktionsauswahl. Belohnung und Seeds sind unter
[RL-Umgebung, Belohnung und Seeds](#reward-und-episodenende) beschrieben;
Gamma und Lernbaseline unter [Trainingsablauf](#zusammenspiel-von-trainer-netz-und-rl-umgebung).

Der Trainer läuft als eigener Hintergrundprozess.
Die Oberfläche zeigt Fortschritt, Lernstand, Entwicklungsprüfungen und Protokolle.
Unter Windows erscheint zusätzlich eine reine Fortschrittskonsole;
deren Schließen beendet den Trainer nicht.
Ein Lauf kann viele Stunden dauern. Der Rechner darf nicht in Standby gehen.

Lerndateien liegen unter `rl_runs/training/<laufname>`,
Prozessstatus und Startprotokolle unter `rl_runs/training_jobs/<laufname>`.
Entwicklungsprüfungen und zusätzliche Zwischenstände werden alle
100 Episoden erstellt. Bei diesem Webauftrag muss der Abschluss aller
1.000 Episoden bestätigt sein, bevor das Netz für den Vergleich bereit ist.
Ein bereits vorhandener eigener Lauf kann auch mit einer anderen Episodenzahl
anerkannt werden, wenn sein gespeichertes Trainingsziel vollständig erreicht
ist und Fabrik, Eingabeformat und Bewertung passen.

<a id="starten-und-sicher-beenden"></a>

**Für ein langes Training muss der Web-Tab offen bleiben.**
Beim Schließen des letzten zugehörigen Tabs beendet der verwaltete Starter
nach etwa acht Sekunden auch seine laufenden Aufträge.
Der letzte vollständige Checkpoint bleibt erhalten.
`Strg+C` im Starter-Terminal beendet ebenfalls die eigenen Sitzungsprozesse.
Das übrige Port- und Sitzungsverhalten erklärt
[Optimierung mit Webinterface](#optimierung-mit-webinterface).

<a id="abschluss-und-gespeicherte-dateien"></a>

#### Gespeicherte Dateien

**Fabrikdatei und Netzdatei sind verschieden:** `example_5.py` beschreibt
Layout und Aufträge; `model.pt` enthält den trainierten Actor.
Die zusammengehörigen Dateien eines Trainings liegen in einem Laufordner:

| Datei                                     | Inhalt und Zweck                                                                                                                                                                                                 |
| ----------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `manifest.json`                         | Begleitinfos: Fingerabdruck der Fabrikdatei, Eingabeformat, Bewertung, Seeds, Lernparameter, Paketversionen und Rechengerät. `checkpoint_file` verweist auf `model.pt`. Enthält selbst keine Netzgewichte. |
| `model.pt`                              | Gespeicherte Actor-Gewichte mit den Angaben zum Netzaufbau. Damit kann das Netz wieder aufgebaut werden und Aktionen wählen. Allein reicht die Datei nicht zum Fortsetzen des Trainings.                        |
| `training_checkpoint.pt`                | Vollständiger Lernstand zum Fortsetzen: Actor-Gewichte, Adams gespeicherte Rechenwerte, Zähler, Lernparameter, Seed-Fortschritt und Zufallszustände.                                                          |
| `training_report.json`                  | Abschluss oder Fehler mit Episodenzahlen, regulären Abschlüssen, Zeitlimits, Entscheidungen, Adam-Schritten, Loss, Trainingskosten und Laufzeiten.                                                             |
| `episodes.jsonl`, `collections.jsonl` | Fortschreibbare Protokolle der abgeschlossenen Episoden und Lernsammlungen.                                                                                                                                      |

Ein **Checkpoint** ist ein gespeicherter Zwischenstand des Trainings.
Standardmäßig ersetzt jede fertig gelernte Sammlung den vorherigen Checkpoint.
Zuerst wird eine Hilfsdatei geschrieben, dann die vollständige Sicherung übernommen.
`model.pt` wird am Ende oder bei einer abgefangenen Unterbrechung exportiert;
während des Trainings kann diese Datei noch fehlen.

Beim Laden prüft das Programm Fabrikprüfsumme, Eingabeformat und passende
Ein-/Ausgabegrößen. Für die Aktionsauswahl ist eine identische Fabrikdatei an einem
anderen Ort zulässig. Das Netz wird mit dem gespeicherten Aufbau und den
gespeicherten Gewichten wiederhergestellt, nicht neu trainiert.
Nur eigene oder vertrauenswürdige Netzdateien laden.

Nach dem Lernen ruft `MonteCarloModel.learn()` im `finally`-Block
`collector.close()` auf. Dadurch werden die Worker-Umgebungen auch bei einem
Fehler geschlossen.

##### Ein abgebrochenes Training fortsetzen

Fortsetzen verwendet den **letzten vollständig gelernten Checkpoint**.
Es beginnt nicht mit neuen Gewichten. **Den gesamten Laufordner behalten**:
Benötigt werden `training_checkpoint.pt` und `manifest.json` desselben Laufs.
Bei Webtrainings werden außerdem `episodes.jsonl` und `collections.jsonl`
für die Fortführung der Protokolle geprüft. `model.pt` allein reicht nicht aus.

**Resume-Befehl und Bedingungen**

Zuerst den ursprünglichen Trainer und seine Worker kontrolliert beenden.
Dann den tatsächlichen Laufordner angeben:

```console
.\.venv-reinforce\Scripts\python.exe sources/apps/_internal/training/train_monte_carlo.py --resume rl_runs/reinforce
```

Die Wiederaufnahme übernimmt die gespeicherten Einstellungen und das
ursprüngliche Episodenziel. Sind von 1.000 Episoden bereits 38 vollständig
gelernt, bleiben 962 bis zum ursprünglichen Ziel. Es werden weder weitere
1.000 Episoden angehängt noch neue Heuristikreferenzen berechnet.

Gewichte, Adam-Zustand, Zähler und Zufallszustände werden wiederhergestellt.
Eine beim Abbruch noch nicht fertig gelernte Sammlung wird neu gesammelt;
ein laufender Salabim-Thread wird nicht eingefroren.

Die CLI verlangt denselben absoluten Fabrikdateipfad und dieselbe Anzahl
sichtbarer CUDA-GPUs wie in der Sicherung. Ein anderer Benutzer- oder
Projektpfad wird nicht automatisch angepasst. Das Manifest nicht bearbeiten,
um diese Prüfung zu umgehen. Ein Hardwarewechsel garantiert keine bitweise
gleichen Ergebnisse.

Pro Laufordner darf nur ein Trainingsprozess schreiben. Eine Betriebssystem-
Sperre verhindert gleichzeitige Starts. Ältere Läufe ohne vollständigen
Checkpoint lassen sich nicht zuverlässig fortsetzen.

`Strg+C` versucht zusätzlich, den Actor für die spätere Aktionsauswahl zu exportieren. Für Resume
zählt trotzdem der vollständige Trainingscheckpoint. Nach einem Neustart
muss der Befehl erneut ausgeführt werden. Ein zunächst noch vorhandener alter
Bericht gehört zum vorherigen Aufruf; der neue Abschlussbericht ersetzt ihn.
Seine Laufzeit beschreibt nur diesen Aufruf (`timing_scope=current_invocation`).

<a id="auf-getrennten-test-seeds-vergleichen"></a>

#### Steuerungen auf getrennten Testfällen vergleichen

Alle vier Steuerungen werden in echten Salabim-Läufen mit derselben Fabrik,
Bewertung, Zeitreferenz, Zeitgrenze und den reservierten Test-Seeds geprüft.
Diese Fälle bleiben von Lernen, Gewichtssuche und Entwicklungsprüfungen getrennt.
Während der Auswertung werden keine Gewichte verändert.

Der Webvergleich verwendet das Netz **deterministisch**:
Es wählt den erlaubten Kandidaten mit dem höchsten Auswahlwert.
Die gespeicherte Wartemaske bleibt aktiv. Das Ergebnis bewertet deshalb
**Netz und Maske gemeinsam**, nicht allein die gelernten Gewichte.
Stochastische Netzergebnisse werden als eigener Versuch geführt.

CPU-Steuerungen laufen in einem begrenzten Prozesspool.
Ein zusätzlicher CUDA-Worker hält das Netz geladen und bearbeitet seine
Fälle nacheinander. Suchkosten aus der Heuristikoptimierung werden nicht
mit den neu berechneten Vergleichskosten vermischt.

Die Oberfläche zeigt aktive Worker, Seeds, Entscheidungen, Simulationszeit
und reale Laufzeit. Ein fertiges Einzelergebnis erscheint am Simulationsende.
Jeder Vergleich erhält einen neuen Ordner unter `rl_runs/comparison`
mit Plan, übernommenen Gewichten, Fortschritt, Protokoll und Einzelergebnissen.
Vorhandene Berichte und Modelle bleiben erhalten.

**Produktionskosten und Gesamtkosten sind zwei verschiedene Angaben.**
`global_cost` bewertet die Produktionskennzahlen. Die zusätzliche gemeinsame
Bewertung `total_cost` berücksichtigt auch unfertige Jobs, freiwilliges Warten
und Zeitlimits. Sie heißt im Code `production_v3` und wird für alle vier
Steuerungen gleich berechnet:

```text
total_cost = global_cost + 20 × unfertiger Jobanteil
                         + freiwilliger Warteanteil + 30 × Zeitlimit
```

Der unfertige Jobanteil ist die Zahl unfertiger Jobs geteilt durch die
Gesamtzahl der Jobs. Der freiwillige Warteanteil ist die Zahl der Wartewahlen
trotz Nicht-Wartealternative geteilt durch alle Entscheidungen mit Auswahl.
Ohne solche Entscheidungen ist dieser Anteil `0`. `Zeitlimit` ist `1` bei
einem Abbruch an der simulierten Zeitgrenze, sonst `0`.
Anders als diese Vergleichskosten enthält der heutige Trainingsreward
keinen Zuschlag für den Warteanteil.

Der Bericht unterscheidet reguläre Abschlüsse, Zeitlimits und technische Fehler:

- **Mittlere globale Produktionskosten und Produktionskennzahlen:** Sie werden
  nur angezeigt, wenn alle vorgesehenen Läufe der Gruppe regulär beendet wurden.
- **Mittlere Gesamtkosten `total_cost`:** Alle vorgesehenen Fälle müssen vorliegen.
  Zeitlimit-Läufe können darin mit den oben festgelegten Zuschlägen enthalten sein.
  Ein technischer Fehler macht auch diesen Mittelwert ungültig.

Ein fehlender Mittelwert erscheint als **„—“ mit Begründung**, nicht als
angeblich günstige `0`. Abschlussquote, fertige Jobs und Zeitlimits bleiben
zusätzlich sichtbar. Jeder Simulations-Seed wird bei der Mittelung gleich gewichtet.

**Direkten Evaluator aufrufen und stochastische Auswahl prüfen**

Nach beendetem Training lässt sich die interne Auswertung auch direkt starten:

```console
.\.venv-reinforce\Scripts\python.exe sources/apps/_internal/comparison/evaluate_trained_policy.py --run-dir rl_runs/reinforce
```

Der Evaluator lädt `model.pt` und `manifest.json`. Ohne weitere Optionen
vergleicht er das Netz deterministisch mit Random und Standardheuristik.
Eine im Actor gespeicherte Wartemaske bleibt auch bei diesem Aufruf aktiv.
Nur die Aktionsauswahl des Netzes benötigt CUDA. Anders als der Webvergleich kann
dieser interne Befehl eine vorhandene JSON-Berichtsdatei überschreiben.
Zum Aufbewahren mehrerer Auswertungen jeweils einen anderen `--output`-Pfad wählen.

| Option                                      | Wirkung                                                                                                                                                                                            |
| ------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--seeds ...`                             | Andere, vom Lernen und den Heuristikreferenzen getrennte Test-Simulations-Seeds wählen.                                                                                                           |
| `--stochastic` oder `--explore`         | Netzaktionen aus ihren Auswahlwahrscheinlichkeiten ziehen statt `argmax` zu verwenden.                                                                                                           |
| `--stochastic --policy-seeds 501 502 503` | Jeden Simulations-Seed mit drei Zufallsfolgen für die Netzauswahl prüfen.                                                                                                                        |
| `--mask-wait`                             | Zusätzlich Warten ausschließen, wenn eine Nicht-Warteaktion möglich ist, etwa bei einem älteren unmaskierten Netz. Die bereits im Actor gespeicherte Wartemaske braucht diesen Schalter nicht. |
| `--skip-comparisons`                      | Nur das Netz ausführen.                                                                                                                                                                           |
| `--output datei.json`                     | Berichtspfad festlegen. Eine vorhandene JSON-Datei unter diesem Pfad wird überschrieben; deshalb für eine neue Auswertung einen neuen Dateinamen wählen.                                        |
| `--optimized-weights gewichte.json`       | Zusätzlich eine Heuristik mit gespeicherten optimierten Gewichten vergleichen.                                                                                                                    |

Ohne `--policy-seeds` wird derselbe Zahlenwert für Simulations- und Policy-Seed
verwendet; es bleiben trotzdem unterschiedliche Zufallsgeneratoren.
Die [Seed-Erklärung](#kalibrierung-und-seeds) beschreibt diesen Unterschied.

Fünf Simulations-Seeds und drei Policy-Seeds ergeben 15 Netzläufe, aber nur
je fünf Random- und Standardheuristikläufe. Die Netzläufe werden zuerst je
Simulations-Seed gemittelt, danach werden die fünf Umweltfälle gleich gewichtet.
Das sind nicht 15 unabhängige Fabrikfälle.

Auch im direkten JSON-Bericht bleiben globale Kosten- und Kennzahlenmittel
bei fehlenden oder zeitlich abgebrochenen Läufen `null`, also ohne gültigen Wert.
Die Gesamtkosten können Zeitlimit-Läufe einschließen, wenn die Fallgruppe
vollständig erfasst ist. Es gelten dieselben oben beschriebenen Regeln.
Teilberichte und technische Fehler bleiben im Bericht nachvollziehbar.

#### Trainiertes Netz im normalen Runner einsetzen

Ein fertiges Netz kann auch über die normale Simulationsschnittstelle
eingesetzt werden. `TrainedCandidatePolicy` bietet dafür `make_decision()`;
die Bridge fragt die Policy wie jede andere Steuerung nach Aktionen.
Intern liefert `predict()` hier einen Kandidatenindex. Die Methode sagt
keinen zukünftigen Fabrikzustand voraus.

**Python-Beispiel für die direkte Verwendung**

```python
from SpineML.Control.RLPolicy.Shared.TrainedPolicy import TrainedCandidatePolicy
from SpineML.SimulationExecution.FactoryLoader import load_layout_and_scenario
from SpineML.SimulationExecution.SimulationRunner import SimulationRunner

policy = TrainedCandidatePolicy(
    "trained_models/monte-carlo/mc_masked_baseline_1000",
    model_file="example_5.py",
    deterministic=True,
)
layout, scenario = load_layout_and_scenario(policy.model_path)
runner = SimulationRunner(
    layout, scenario,
    till=policy.artifact_context["environment"]["max_simulation_time"],
)
metrics = runner.run_policy(policy, seed=83)
```

Hier ist `83` der Simulations-Seed. Für eine zufällige Netzauswahl werden
`deterministic=False` und beispielsweise `seed=501` an die Policy übergeben.
Dieser Policy-Seed steuert nur ihre Zufallsfolge, nicht den Simulationszufall.

`TrainedPolicyFactory` erzeugt für jeden Lauf eine eigene Policy und kann
in einem Prozesspool verwendet werden. Sie erzeugt eine Steuerung für einen
neuen Simulationslauf und führt kein zweites Netztraining durch.
Die Policy überwacht die gespeicherte
Simulationszeitgrenze. Ein Lauf mit unfertigen Jobs ist kein vollständiges
Optimierungsergebnis.

<a id="interne-trainingsparameter"></a>

#### Interne Trainingsbefehle und Parameter für eigene Versuche

Diese Befehle sind für eigene Versuche gedacht. Sie sind keine weiteren
öffentlichen Startprogramme. Ihre Standardwerte unterscheiden sich vom Webprofil.
Die Paketinstallation steht ausschließlich unter [Installation und Start](#installation-und-start).

Ein neuer Lauf mit 100 Episoden wird beispielsweise so gestartet:

```console
.\.venv-reinforce\Scripts\python.exe sources/apps/_internal/training/train_monte_carlo.py --algorithm monte-carlo --output rl_runs/reinforce --episodes 100 --workers 4 --episodes-per-update 4 --device cuda
```

Ohne `--model` wird `example_5.py` verwendet. Der Ausgabeordner muss neu
oder leer sein; vorhandene Modelle werden nicht überschrieben.
`--help` zeigt die vollständigen Optionen, ohne Simulationen zu starten.

| Einstellung                       | CLI-Standard                           | Bedeutung                                                                                                                                                                                                                                                                                     |
| --------------------------------- | -------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--episodes`                    | `100`                                | Episoden insgesamt, einschließlich Limitabbrüchen; nicht pro Worker.                                                                                                                                                                                                                        |
| `--workers`                     | kleinere Zahl aus `4` und CPU-Anzahl | Höchstens so viele Simulationsprozesse anfordern.                                                                                                                                                                                                                                            |
| `--episodes-per-update`         | `min(workers, episodes)`             | Neue Episoden insgesamt vor einer Lernphase.                                                                                                                                                                                                                                                  |
| `--batch-size`                  | `64`                                 | Gewünschte Anzahl gespeicherter Einträge aus den gesammelten Episoden pro Lern-Minibatch. Jeder Minibatch führt zu einem Adam-Gewichtsupdate. Ein letzter Rest kann den vorigen Minibatch vergrößern.                                                                                    |
| `--learning-rate`               | `0.0001`                             | Skaliert Adams Änderungen an den Netzgewichten.                                                                                                                                                                                                                                              |
| `--gamma`                       | `1.0`                                | `1` gewichtet spätere Belohnungen unverändert; kleinere positive Werte schwächen sie pro Entscheidung ab.                                                                                                                                                                                |
| `--baseline-mode`               | `none`                               | `past-episode-mean` nutzt den Mittelwert früherer Endbelohnungen; `past-total-return` den Mittelwert früherer Episodenreturns, also je Episode die Summe aller Rewards einschließlich Zwischenrewards. Beide benötigen Gamma 1 und sind unabhängig von den Heuristik-Zeitreferenzen. |
| `--mask-wait`                   | aus                                    | Schließt Warten bei gültigen Nicht-Wartealternativen in Training und Anwendung aus.                                                                                                                                                                                                         |
| `--seed`                        | `0`                                  | Zufallsstartwert für Netzinitialisierung, Aktionsauswahl und Mischen der Lerndaten; kein Simulations-Seed.                                                                                                                                                                                   |
| `--train-seeds`                 | `1–10`                              | Simulations-Seeds der Trainingsepisoden.                                                                                                                                                                                                                                                      |
| `--baseline-seeds`              | `31–40`                             | Separate Heuristikläufe für Zeitreferenzen und automatische Zeitgrenze.                                                                                                                                                                                                                     |
| `--evaluation-seeds`            | `TEST_SEEDS` der Anwendung           | Reservierte Simulations-Seeds für die spätere Auswertung.                                                                                                                                                                                                                                   |
| `--max-simulation-time`         | automatisch                            | Zeitgrenze in simulierten Stunden. Ein positiver Wert ersetzt nur die automatische Bestimmung dieser Grenze; die Heuristik-Zeitreferenzen werden weiterhin benötigt.                                                                                                                         |
| `--limit-safety-factor`         | `2.0`                                | Reservefaktor der automatisch kalibrierten Zeitgrenze; größer als 1.                                                                                                                                                                                                                        |
| `--device`                      | `cuda`                               | Netzberechnungen auf der NVIDIA-GPU.                                                                                                                                                                                                                                                          |
| `--checkpoint-every`            | `1`                                  | Abstand der Sicherungen in vollständig gelernten Sammlungen.                                                                                                                                                                                                                                 |

Es laufen höchstens `min(workers, episodes, episodes_per_update)` Worker.
Viele Worker oder lange Episoden können viel RAM benötigen. Der Puffer wächst
bei Bedarf, aber nicht unbegrenzt. Vor einem langen Lauf Speicher, Kühlung und
Energiespareinstellungen prüfen. Laufende Trainings nicht durch Paketänderungen
oder einen zweiten Lauf im selben Ausgabeordner stören.

<a id="mitgelieferte-modelle"></a>
<a id="mitgelieferte-modelle-und-entwicklungsstände"></a>

### 6. Ergebnisse und Grenzen

Für `example_5.py` ist
[`mc_masked_baseline_1000`](trained_models/monte-carlo/mc_masked_baseline_1000)
vorhanden. Sein Trainingsbericht nennt **1.000 reguläre Episoden,
keine Zeitlimits, 500 Sammlungen und 6.246 Gewichtsupdates**.

Nach dem Training wurden auf den **Entwicklungs-Seeds 41 und 42**
jeweils 24 von 24 Jobs beendet:

| Netzauswahl                   | Mittlere Gesamtkosten über diese beiden Entwicklungsfälle |
| ----------------------------- | ----------------------------------------------------------: |
| Deterministisch               |                                                  `10,637` |
| Stochastisch, Policy-Seed 501 |                                                  `11,265` |

Diese Werte stammen aus
[Manifest](trained_models/monte-carlo/mc_masked_baseline_1000/manifest.json),
[Trainingsbericht](trained_models/monte-carlo/mc_masked_baseline_1000/training_report.json)
und den Entwicklungsprüfungen mit
[deterministischer Auswahl](trained_models/monte-carlo/mc_masked_baseline_1000/development_1000_deterministic.json)
und [stochastischer Auswahl](trained_models/monte-carlo/mc_masked_baseline_1000/development_1000_stochastic.json).
Sie ersetzen **keinen unabhängigen Abschlussvergleich** auf den
zurückgehaltenen Test-Seeds. Die Wirkung der festen Wartemaske ist im
Ergebnis enthalten und darf nicht als reiner Lerneffekt ausgegeben werden.

Für die Einordnung gelten diese Grenzen:

- Das Netz ist an seine gespeicherte Fabrikkonfiguration und Datenaufbereitung
  gebunden. Das Example-5-Netz wird nicht auf Example 1 oder 2 übertragen.
  Die wiederverwendbare Schnittstelle ist keine Garantie für ein
  layoutübergreifend einsetzbares Netz oder beliebige Salabim-Modelle.
- Kodiert werden die von der Bridge bereitgestellten fachlichen Daten,
  nicht jedes interne Salabim-Attribut. Zukünftige Zufallsergebnisse und
  nicht beobachtete Restdauern sind darin nicht enthalten.
- Skalierung und begrenzte `float32`-Genauigkeit können Unterschiede
  verkleinern. Die Zahlenkodierung ist keine verlustfreie Kopie.
- Kapazitätsprüfungen und Reservierungen verhindern die untersuchten
  Blockaden, aber nicht nachweislich jede mögliche Blockade.
- Mehr Training oder technisch fehlerfreie Läufe garantieren keine
  bessere Steuerung. Entscheidend ist der vollständige
  [Vergleich](#auf-getrennten-test-seeds-vergleichen) mit den anderen Steuerungen.

Der ebenfalls mitgelieferte ältere Stand
[`mc_201`](trained_models/monte-carlo/mc_201) ist im
[Entwicklungsanhang](#run-201-historischer-abschluss) eingeordnet.

### Anhang: Entwicklungsgeschichte

**Frühere Versuche, Fehlerbehebungen und archivierte Befehle**

Dieser Anhang hält die früheren Befunde nachvollziehbar.
Für den normalen Betrieb gelten die sechs Abschnitte oben.

<a id="monte-carlo-fehlerbehebungen"></a>
<a id="monte-carlo-fehlerbehebungen-und-aktueller-prüfstand"></a>

#### Fehlerbehebungen aus der Entwicklung

Die folgenden Angaben dokumentieren frühere Fehlerbehebungen.
Alte Prüfskripte sind archiviert; ihre Links zeigen auf den damaligen Quellstand.
Sie sind keine zusätzlichen Startprogramme und keine Live-Statusanzeige.

##### Der RAM-Fehler und die Wiederaufnahme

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

Die Fehlerbehebung ersetzte die große Gesamtprüfung durch kleinere Prüfgruppen
mit denselben belegten Einträgen.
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

<a id="welche-probleme-wir-behoben-oder-abgesichert-haben"></a>

##### Weitere technische Absicherungen

- Bei der Auswertung entfallen zusätzliche Rohdaten-Debugkopien.
  Das Netz erhält weiterhin dieselbe kodierte Beobachtung.
  [Damals verwendeter Test](https://github.com/ghackenberg/SpineML/blob/fc63fdd082f0c33c85a81920b80190749a2292ea/tests/test_evaluation_debug_info.py).
- Bei einem technischen Evaluator-Timeout wird nur dessen eigener
  Prozessbaum beendet. Bleibt die Bereinigung unklar, startet der
  Vergleich keinen weiteren Evaluator. Andere Python-Prozesse werden
  nicht pauschal beendet.
  [Damals verwendete Tests](https://github.com/ghackenberg/SpineML/blob/fc63fdd082f0c33c85a81920b80190749a2292ea/tests/test_evaluation_process.py).
- Die Prüfung des Vergleichs erkennt fehlende, doppelte und unvollständige
  Fälle. Sie verhindert günstige Mittelwerte nur aus den erfolgreichen
  Restläufen; siehe die heutige
  [Ergebnisbewertung](#auf-getrennten-test-seeds-vergleichen).
- Für die Aktionsauswahl kann eine identische Fabrikdatei an einem anderen Ort
  liegen. Die Inhaltsprüfung bleibt aktiv.
  [Damals verwendete Tests](https://github.com/ghackenberg/SpineML/blob/fc63fdd082f0c33c85a81920b80190749a2292ea/tests/test_training_context_paths.py).

<a id="zeitgrenzen-was-geändert-wurde-und-was-nicht"></a>

##### Frühere externe Zeitbudgets

Ein früherer Evaluator hatte ein reales Budget von 1.800 Sekunden.
Das war kein allgemeines 30-Minuten-Limit des Netztrainings.
Die simulierte Episodenzeitgrenze und `response_timeout` sind
unter [Zeitreferenzen und Seeds](#kalibrierung-und-seeds) erklärt.

<a id="tests-und-verbleibende-grenzen"></a>

##### Damaliger Teststand

Der dokumentierte Stand umfasste 146 erfolgreiche automatisierte Tests,
unter anderem für RAM-Prüfgruppen, Zeitkalibrierung, Prozessbereinigung,
Modellpfade und Auswertungsgruppen. Frühere Zahlen wie 60, 99, 106 und 135
gehören zu älteren Prüfständen. Diese Entwicklungstests liegen heute
außerhalb des Betriebsprojekts.

<a id="historische-trainingsversuche"></a>

#### Frühere Trainingsversuche und ihre Grenzen

Die folgenden Versuche gehören zur Entwicklung des Verfahrens.
Ihre Ergebnisse sind keine aktuelle Rangfolge der Steuerungen.
Vollständige Originalberichte bleiben im externen Dokumentationsarchiv erhalten.

Die stochastischen Kostenmittel der folgenden Tabelle gehören zu den
Entwicklungs-Seeds 41 und 42 mit Policy-Seed 501. Ein kurzer deterministischer
Diagnoseverlauf zeigt nur die ersten aufgezeichneten Aktionen, nicht das
Ergebnis einer vollständigen Episode. Daraus lassen sich noch keine
vollständigen Produktionskosten berechnen.

| Versuch                          | Umfang und damaliger Befund                                                                                                                                                                                                                                                                                                 |
| -------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Gamma `1` gegen `0.999`      | Vier Episoden je Variante, 48 Adam-Schritte. Stochastische Kostenmittel `17,1529` gegen `16,4710`. In den beiden kurzen deterministischen Diagnoseverläufen wurden 24 Jobs freigegeben und danach 176-mal `wait_main_robot` gewählt, ohne Jobabschluss. Das belegt keine Lösung des Warteproblems durch Gamma.     |
| Return-Baseline                  | Zwölf Episoden je Variante, 148 Adam-Schritte. Ohne Baseline `16,0444`, mit `past-episode-mean` `16,4306`. Deterministisches Warten blieb bestehen; die kleine Prüfung zeigte keinen überzeugenden Gesamtnutzen dieser damaligen Variante.                                                                         |
| Konstanter Warteabzug `0.0001` | Zwölf Episoden. Stochastisches Kostenmittel von `16,044357` auf `17,260220` gestiegen, also um etwa 7,58 %. Das deterministische Warten verlagerte sich vom Job zum Hauptroboter; in den aufgezeichneten Diagnoseverläufen wurde kein Job beendet.                                                                    |
| Progressiver Warteabzug          | Grundbetrag `0.0001`, Multiplikator höchstens zehn pro Wartefolge desselben Objekts. Stochastisches Mittel `14,988773` statt `17,260220` im konstanten Pilot, rund 13,16 % niedriger. Deterministische vollständige Prüfungen erreichten trotzdem das Zeitlimit: Seed 41 mit 9/24, Seed 42 mit 0/24 fertigen Jobs. |

Ein kleiner Vorversuch mit einem Netz-Seed ist kein belastbarer Langzeitvergleich.
Auch ein günstigeres stochastisches Mittel beweist weder eine verlässliche
deterministische Steuerung noch allgemeine Überlegenheit.
Der damals diskutierte feste 50-Episoden-Vergleich der Warteabzüge wurde nicht gestartet.

<a id="historischer-1000er-plan"></a>

##### Frühere 1.000er-Planung

Die frühere Übergabe plante lange Versuche mit progressivem Warteabzug.
Die damals geforderten Episoden- und Sammlungsprotokolle,
100er-Zwischenstände und Entwicklungsprüfungen sind inzwischen umgesetzt.
Das [Webtraining](#wenn-ein-neues-netz-trainiert-werden-muss)
verwendet ein anderes, dort beschriebenes Profil.

<a id="pufferabsicherung-und-pilot"></a>

##### Pufferabsicherung und Pilot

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
<a id="gemeinsame-gesamtkosten-und-frühere-rewardvarianten"></a>

##### Frühere Rewardvarianten

Die heutige gemeinsame Gesamtkostenformel steht beim
[Steuerungsvergleich](#auf-getrennten-test-seeds-vergleichen).
Hier geht es um frühere Varianten der Trainingsbelohnung.
Ihre unterschiedlich berechneten Kosten dürfen nicht zu einer gemeinsamen
Rangliste der Steuerungen vermischt werden.

Frühere Kostenreward-Versuche ergänzten die
[heutigen Trainingskosten](#reward-und-episodenende) um
`b × freiwilliger Warteanteil`.
Die Pläne stellten `b=1` und `b=0.1` gegenüber;
aus solchen Plänen allein folgt noch kein Ergebnis.

Die veraltete Reward-Version `legacy` wurde entfernt. Gespeicherte
Konfigurationen mit dieser Version oder ohne Kostenversion werden nicht
mehr für Training oder Auswertung geladen. Der aktuelle gespeicherte
Modellstand verwendet `production_v3` und bleibt ladbar.
Bei `production_v3` ohne Kostenreward gilt am Zeitlimit
`-0.5 - 0.5 × unfertiger Jobanteil`.
Diese Modi werden beim Webtraining nicht verwendet.

Optionale direkte Warteabzüge wurden nur bei freiwilligem Warten trotz
gültiger Nicht-Wartealternative berechnet: konstant oder mit einem
begrenzten Wiederholungsfaktor je Objekt. Erzwungenes Warten blieb straffrei.
Solche Abzüge verändern den Trainingsreward, nicht die globalen Produktionskosten.

Die ältere Bewertung `completion_v2` verwendete dagegen
`1 - Basisendbelohnung + 0.0001 × freiwillige Wartewahlen`.
Die Zuschläge garantieren bei beliebig großen Produktionskosten keinen
mathematischen Vorrang erfolgreicher Läufe. Abschlussquote und Produktionskennzahlen
müssen deshalb zusätzlich zu den Gesamtkosten berichtet werden.

<a id="run-201-historischer-abschluss"></a>

##### Run 201: historischer Abschluss

Der frühere Lauf `mc_201` wurde mit 1.000 Episoden abgeschlossen:
993 regulär, sieben am Zeitlimit, 500 Sammlungen und 12.961 Gradientenupdates.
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

##### Frühere Vergleichspläne

Ein noch älterer Plan sollte fünf separat trainierte Netze mit einer
Simulationszeitgrenze von 10.000 Stunden vergleichen.
Der Pilot verwendete Seeds 61 und 62; für einen anschließenden Hauptvergleich
waren 61–80 vorgesehen. Der erste Pilot wurde technisch gestoppt,
bevor der erste Seed vollständig ausgewertet war.
Daraus ergibt sich keine abgeschlossene Rangfolge der fünf Netze.

Den heutigen gemeinsamen Vierervergleich beschreibt
[Trainieren, speichern und vergleichen](#vergleichsergebnisse-im-browser-ansehen).

Die Originalnotizen und Protokolle wurden außerhalb des Projekts archiviert.
Sie sind keine Startvoraussetzungen. Diese README bleibt die zentrale Dokumentation.

<a id="optionale-installation-und-cli-test"></a>

#### Früherer Umgebungs-Prüfhelfer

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

Der archivierte Helfer verwendete ohne Vorgabe 10.000 simulierte Stunden.
Er ist nicht Teil des Webablaufs.
