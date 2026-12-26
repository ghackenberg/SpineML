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

Für die gerade beschriebene Auswahl benötigt der Actor die Fabrikdaten und
die angebotenen Aktionen. Im Code werden sie als **`DecisionRequest`**
zusammengefasst. Diese Anfrage enthält noch die ursprünglichen Daten:

- **`observation`:** Die bereitgestellten Fabrikdaten und die Kennung des
  Objekts, das gerade eine Aktion braucht. Eine solche Kennung heißt **ID**,
  zum Beispiel `"Main robot"`.
- **`candidates`:** Die angebotenen Aktionen in ihrer Listenreihenfolge.
  Jede hat einen Aktionstyp (`action_type`) und die dazugehörigen Angaben,
  den **Payload**. Bei einer Abholaktion steht dort zum Beispiel, welcher
  Job aus welchem Store geholt werden soll.
- **`selected_actions`:** Die bereits in derselben Auswahlrunde vorgemerkten
  Aktionen anderer Objekte. Das ist nicht die gesamte Aktionsgeschichte
  der Episode, sondern nur die bisherige Auswahl dieses Policy-Aufrufs.

**Echtes Beispiel aus Example 1**

Dies ist die erste Entscheidungsanfrage aus `example_1.py` mit
Simulations-Seed `1`. Die Werte wurden während der Simulation erfasst;
zur Lesbarkeit ist die Anfrage hier als gekürztes Dictionary dargestellt:

```python
request_als_dict = {
    "observation": {
        "current_object_id": "EX1 Auftrag:0",
        "simulation_configuration_snapshot": {
            "time": 0,
            "simulation_object_states_by_id": {
                "EX1 Auftrag:0": {"released": False},
            },
            # Weitere Fabrikdaten sind hier ausgelassen.
        },
    },
    "candidates": (
        {
            "action_type": "release_job",
            "payload": {
                "processing_state": "EX1 Rohteil",
                "release_time": 0,
                "target_store_id": "start",
                "released": True,
            },
        },
        {"action_type": "wait_job", "payload": {}},
    ),
    "selected_actions": (
        # Vier weitere vorgemerkte Warteaktionen sind hier ausgelassen.
        {"target_id": "Main robot", "action_type": "wait_main_robot", "payload": {}},
    ),
}
```

Der Job ist noch nicht freigegeben (`released=False`). Kandidat `0` würde
ihn freigeben, Kandidat `1` bedeutet Warten. `selected_actions` enthält
bereits fünf automatisch übernommene Warteaktionen; der Auszug zeigt nur
diejenige des Hauptroboters.

#### Kodierregeln

1. **SpineRLEnv empfängt die Anfrage.** Im Training wartet die Methode
   `_next_transition()` auf den `DecisionRequest` aus der Simulation.
   Die Variable `value` enthält diese ursprüngliche Anfrage.
2. **SpineRLEnv ruft seinen Encoder auf.** `self.encoder` ist das
   [RLObservationEncoder](sources/SpineML/Control/RLPolicy/Shared/RLObservationEncoder.py)-Objekt
   der Umgebung. Der Aufruf steht in dieser Codezeile:

   ```python
   self._observation = self.encoder.encode(value)
   ```
3. **RLObservationEncoder rechnet die Anfrage in Zahlen um.**
   [ObservationSchema.py](sources/SpineML/Control/RLPolicy/Shared/ObservationSchema.py)
   enthält die festen Regeln für diese Umrechnung. `encode()` gibt die
   kodierte Observation als Rückgabewert zurück.
4. **SpineRLEnv speichert das Ergebnis.** Der Rückgabewert wird in
   `self._observation` gespeichert und später dem Actor übergeben.

**Hier wird nichts an die Simulation zurückgeschickt.**

`self._observation` enthält jetzt die **kodierte Observation**: ein Dictionary
mit den drei Gruppen **`context`, `entities` und `candidates`**.
Darin liegen die Zahlenarrays nach der Kodierung.

Die Daten aus dem `DecisionRequest` werden so umgewandelt:

- `request.observation` → wird zu **`context` und den Fabriktabellen in `entities`**.
- `request.candidates` → wird zu **`candidates`**.
- `request.selected_actions` → wird zu **`entities["selected_actions"]`**.

Die folgende Tabelle zeigt, welche Informationen diese drei Gruppen enthalten:

| Gruppe der kodierten Beobachtung | Welche Informationen werden darin als Zahlen dargestellt?                                                                                                                             |
| -------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `context`                      | Angaben zur aktuellen Auswahl: Simulationszeit, Kennung des gerade betrachteten Objekts (`current_object_id`) und Kennungen der Objekte, die eine Zustandsänderung gemeldet haben. |
| `entities`                     | Getrennte Tabellen für Objektzustände, Stores, Konfigurationen, Rest-Routen und vorgemerkte Aktionen. Die Kennung aus `context` verweist auf die passende Objektzeile.            |
| `candidates`                   | Eine Zahlenzeile je angebotener Aktion. Darin werden Aktionstyp und Payload kodiert. Eine zusätzliche Belegungsmaske markiert die tatsächlich angebotenen Kandidaten.               |

#### Dasselbe Beispiel nach der Kodierung

Die vollständige Originalanfrage aus **Example 1** wurde mit
`RLObservationEncoder.encode()` kodiert. Aus der fertigen Beobachtung sind
hier nur diese Feldabschnitte abgedruckt:

| Bedeutung                            | Rohwert              | Kodierter Zahlenabschnitt |
| ------------------------------------ | -------------------- | ------------------------- |
| Simulationszeit                      | `0`                | `[1, 1, 0, 0, 0]`       |
| Kennung des aktuellen Jobs           | `"EX1 Auftrag:0"`  | `[1, 1, 0.375]`         |
| Jobzustand: `released`             | `False`            | `[1, 1, 0]`             |
| Kandidat 0: `payload.released`     | `True`             | `[1, 1, 1]`             |
| Kandidat 0: `payload.release_time` | `0`                | `[1, 1, 0, 0, 0]`       |
| Kandidat 1: `payload.release_time` | Feld nicht vorhanden | `[0, 0, 0, 0, 0]`       |

**Wie der vollständige `context` aus diesem Beispiel kodiert wird**

**1. `RLObservationEncoder` stellt die Kontextdaten zusammen.** Aus der
Anfrage entsteht zunächst dieses Dictionary mit noch nicht kodierten Werten:

```python
context = {
    "time": 0,
    "current_object_id": "EX1 Auftrag:0",
    "policy_trigger_sender_ids": [
        "SimMachine:EX1 Grundmaschine:left",
        "CorridorArmRobot:EX1 Seitenkorridor:left",
        "SimMachine:EX1 Praezisionsmaschine:right",
        "CorridorArmRobot:EX1 Seitenkorridor:right",
        "Main robot",
        "EX1 Auftrag:0",
        "EX1 Auftrag:1",
    ],
}
```

`current_object_id` ist ein **Schlüssel**, `"EX1 Auftrag:0"` sein **Wert**.
`policy_trigger_sender_ids` nennt die Objekte, die diese Anfrage ausgelöst
haben. In dieser ersten Anfrage sind alle sieben Objekte enthalten.

**2. `RLObservationEncoder` übergibt das ganze Dictionary einmal an
`FieldEncoder`.** Der tatsächliche Aufruf im Code lautet:

```python
result["context"] = self.fields.encode(self.context_schema, context, "context")
```

`self.fields` ist das `FieldEncoder`-Objekt. `self.context_schema` enthält
die Feldbeschreibung `CONTEXT_FIELDS` aus `ObservationSchema.py`. Sie legt fest:

- `time` wird als Zahl kodiert.
- `current_object_id` wird als ID aus dem Objektverzeichnis kodiert.
- `policy_trigger_sender_ids` wird durch einen Mitgliedschaftsplatz pro
  Objekt dargestellt: `1` bedeutet enthalten, `0` bedeutet nicht enthalten.

**`ObservationSchema.py` beschreibt diese Regeln, führt aber selbst keine
Umrechnung aus.**

**3. Innerhalb von `FieldEncoder` werden die Felder nacheinander kodiert.**
`encode()` legt einen Zahlenvektor an. Die interne Methode `_write()`
bearbeitet zuerst das ganze Dictionary und dann seine Felder in der
Reihenfolge der Feldbeschreibung. Dafür ruft `RLObservationEncoder` nicht
noch einmal `encode()` für jedes einzelne Feld auf.

Der zurückgegebene Vektor besteht hier aus diesen Abschnitten:

```text
array([
    1, 1,                       # Ganzes context-Dictionary: vorhanden, bekannt
    1, 1, 0, 0, 0,              # time: vorhanden, bekannt, Zahlenwert 0, zwei Unendlichkeitskennzeichen
    1, 1, 0.375,                # current_object_id: vorhanden, bekannt, Zahlenkennung
    1, 1, 1, 1, 1, 1, 1, 1, 1  # policy_trigger_sender_ids: vorhanden, bekannt, sieben Mitgliedschaftsplätze
], dtype=float32)
```

Die Jobkennung `0.375` stammt aus dem von `RLObservationEncoder` vorbereiteten
ID-Verzeichnis: `EX1 Auftrag:0` ist dort die dritte von sieben IDs, also
`3 / 8 = 0.375`. `FieldEncoder` schlägt diese Kennung nach. Die sieben
Mitgliedschaftsplätze im letzten Abschnitt enthalten alle `1`, weil alle
sieben Objekte in `policy_trigger_sender_ids` stehen. Diese Plätze sind
keine sieben Zahlenkennungen wie `0.375`.

So entstehen **`2 + 5 + 3 + 9 = 19` Zahlen in einem einzigen Kontextvektor**.
Die ersten beiden Zahlen jedes Abschnitts bedeuten „vorhanden“ und „bekannt“.

**4. `RLObservationEncoder` übernimmt den fertigen Vektor.** Der Aufruf oben
trägt ihn unter `context` in das Ergebnis-Dictionary ein. Entitätstabellen
und Kandidaten werden ebenfalls kodiert und ergänzt. `SpineRLEnv` speichert
das vollständige Ergebnis in `self._observation`.

Die Kandidatenmaske lautet `[1, 1, 0, 0]`: Zwei Aktionen sind
angeboten, zwei Plätze sind nur zum Auffüllen vorgesehen. Es wurden alle
Felder der vollständigen Anfrage kodiert; nur die Darstellung hier ist gekürzt.

**So sieht das gespeicherte Dictionary in SpineRLEnv aus:**

`self._observation` enthält für dasselbe Beispiel die folgenden NumPy-Arrays.
`array(...)` bezeichnet ein Zahlenarray. Mit `...` ausgelassene Zahlen und
Tabellen sind im tatsächlichen Dictionary vollständig vorhanden:

```text
self._observation = {
    "context": array([1, 1, 1, 1, 0, 0, 0, 1, 1, 0.375,
                      1, 1, 1, 1, 1, 1, 1, 1, 1], dtype=float32),
    "entities": {
        "objects": array([[...], ...], dtype=float32),          # 7 Zeilen mit je 775 Zahlen
        "objects_mask": array([1, 1, 1, 1, 1, 1, 1], dtype=int8),
        "stores": array([[...], ...], dtype=float32),           # 9 Zeilen mit je 255 Zahlen
        "stores_mask": array([1, 1, 1, 1, 1, 1, 1, 1, 1], dtype=int8),
        "selected_actions": array([[...], ...], dtype=float32), # 7 Zeilen mit je 144 Zahlen
        "selected_actions_mask": array([1, 1, 1, 1, 1, 0, 0], dtype=int8),
        ...  # Weitere Fabriktabellen und ihre Masken.
    },
    "candidates": {
        "features": array([
            [1, 1, 1, 1, 1, 0, ...],  # Kandidat 0: Job freigeben
            [1, 1, 1, 1, 0, 1, ...],  # Kandidat 1: Warten
            [0, 0, 0, 0, 0, 0, ...],  # Auffüllplatz: ganze Zeile null
            [0, 0, 0, 0, 0, 0, ...],  # Auffüllplatz: ganze Zeile null
        ], dtype=float32),             # 4 Zeilen mit je 141 Zahlen
        "mask": array([1, 1, 0, 0], dtype=int8),
    },
}
```

Das ist die **aktuelle kodierte Beobachtung im RAM**, nicht eine Datei und
nicht die Liste aller bisherigen Beobachtungen. Die Zahlen aus der Tabelle
oben stehen in den passenden Abschnitten dieser Arrays.

#### Zahlen, fehlende Werte und Masken

**„Feld für Feld“ beschreibt die Verarbeitung innerhalb von `FieldEncoder`.**
`RLObservationEncoder` ruft `FieldEncoder.encode()` einmal für den ganzen
Kontext, einmal pro Entitätstabellenzeile und einmal pro Kandidat auf.
`FieldEncoder` geht innerhalb des übergebenen Datensatzes die Felder durch.
Die Regeln dafür stehen in `ObservationSchema.py`: etwa Zahl, Wahrheitswert,
Kategorie, ID, Liste oder Datensatz. Je nach Feldtyp gilt eine andere Regel.

Jedes Feld beginnt mit zwei Kennzeichnungen:

- **`present`**: Ist das Feld vorhanden?
- **`known`**: Hat es einen Wert, der nicht `None` ist?

Danach folgen die Zahlen für den Feldinhalt. Ihre Anzahl und Bedeutung
hängen vom Feldtyp ab.

Ein einzelnes Zahlenfeld hat diese fünf Spalten:

```text
[present, known, skalierter_Wert, positiv_unendlich, negativ_unendlich]
```

**Skalieren** dient hier dazu, den Zahlenbereich für die Netzeingabe zu
begrenzen. Die Formel **`x / (1 + abs(x))`** bildet jede endliche Zahl
mathematisch auf einen Wert zwischen `−1` und `1` ab. Große Beträge werden
zusammengedrückt, nicht einfach abgeschnitten. Das Vorzeichen bleibt erhalten.

`abs(x)` ist der Betrag ohne Vorzeichen und steht nur im Nenner. Im Zähler
bleibt `x` unverändert: `3 → 3 / (1 + 3) = 0,75` und
`−3 → −3 / (1 + 3) = −0,75`. Auch `1 → 0,5` folgt derselben Regel.

Diese Umrechnung wird nicht gelernt. Der Encoder berechnet dafür keine
Mittelwerte oder Standardabweichungen aus Trainingsdaten. Das verwendete
Zahlenformat `float32` (32 Bit) hat eine begrenzte Genauigkeit.

**Welche Feldtypen gibt es?**

Hier steht jeder der acht Feldtypen des Encoders einmal:

| Feldtyp                                           | Angabe in der Feldbeschreibung                                          | Beispielwert                                |
| ------------------------------------------------- | ----------------------------------------------------------------------- | ------------------------------------------- |
| **Zahlenfeld**                              | `float`                                                               | `3`, `0` oder `-3.5`                  |
| **Wahrheitswert**                           | `bool`                                                                | `True` oder `False`                     |
| **Kategorie / Auswahlwert**                 | Erlaubte Werte, z. B. `("intact", "defect", "scrap")`                 | `"defect"`                                |
| **ID / Kennung**                            | `id_from` nennt das passende ID-Verzeichnis                           | `"EX1 Auftrag:0"`                         |
| **Datensatz / Dictionary mit Unterfeldern** | Jedes Unterfeld hat seine eigene Feldbeschreibung                       | `{"released": True, "queue_priority": 1}` |
| **Geordnete Liste**                         | `items` beschreibt einen Eintrag; `max_length` nennt die Kapazität | `[1, 0]`                                  |
| **ID-zu-Wert-Dictionary**                   | `keys_from`, `values` und `max_length`                            | `{"Werkzeug A": 1, "Werkzeug B": 3}`      |
| **ID-Sammlung / Mitgliedschaft**            | `members_from` und `max_length`                                     | `["Job A", "Job C"]`                      |

Auch Ganzzahlen wie `3` werden über die Feldbeschreibung `float` kodiert.
Freier Text hat keinen eigenen Feldtyp: Namen werden als bekannte ID oder
als erlaubter Kategorienwert behandelt. Bei `max_length` steht der Name
eines Kapazitätswerts, zum Beispiel `"max_jobs"`, nicht direkt die Anzahl.

**Wie sehen kodierte Einzelwerte und Sonderfälle aus?**

| Quellwert und Feldtyp                                                                 | Kodierter Ausschnitt  |
| ------------------------------------------------------------------------------------- | --------------------- |
| Zahlenfeld mit `1.0`                                                                | `[1, 1, 0.5, 0, 0]` |
| Zahlenfeld mit `0.0`                                                                | `[1, 1, 0, 0, 0]`   |
| Zahlenfeld ausdrücklich `None`, sofern erlaubt                                     | `[1, 0, 0, 0, 0]`   |
| Zahlenfeld fehlt, sofern erlaubt                                                      | `[0, 0, 0, 0, 0]`   |
| Zahlenfeld mit `+inf`                                                               | `[1, 1, 1, 1, 0]`   |
| Zahlenfeld mit `−inf`                                                              | `[1, 1, -1, 0, 1]`  |
| Boolean `False`                                                                     | `[1, 1, 0]`         |
| Boolean `True`                                                                      | `[1, 1, 1]`         |
| Zustand `"defect"` bei Kategorien `("intact", "defect", "scrap")`                 | `[1, 1, 0, 1, 0]`   |
| ID `"EX1 Auftrag:0"` aus dem echten Beispiel oben                                   | `[1, 1, 0.375]`     |
| ID-Sonderwert `"unconfigured"`, erlaubte Sonderwerte `("unconfigured", "defect")` | `[1, 1, 0, 1, 0]`   |


- +inf und −inf: positiv beziehungsweise negativ unendlich. Der Encoder ersetzt sie durch begrenzte Zahlen und kennzeichnet sie zusätzlich. Echtes Unendlich gelangt nicht ins Netz.
- NaN: ungültiger Zahlenwert. Der Encoder meldet einen Fehler, statt ihn ans Netz weiterzugeben.
- None: Der Schlüssel ist vorhanden, aber sein Wert ist noch nicht gesetzt. Nur mit allow_none=True erlaubt. Ein Zahlenfeld ergibt dann [1, 0, 0, 0, 0].
- Fehlender Schlüssel: Das Feld steht überhaupt nicht im Dictionary. Nur mit allow_missing=True erlaubt. Ein Zahlenfeld ergibt dann [0, 0, 0, 0, 0].

Listen und ID-Sammlungen wird weiter unten an Beispielen erklärt.
Ein Boolean braucht drei Spalten, ein Zahlenfeld fünf. Die Auswahl aus
drei Zuständen braucht ebenfalls fünf Spalten:
`present`, `known` und drei Kategorieplätze.

Die Kategorie wird **one-hot** dargestellt: Genau ihr Platz enthält `1`,
die anderen enthalten `0`. Beim Beispiel `"defect"` ist deshalb der mittlere
der drei Kategorieplätze gesetzt.

Auch ein ganzes Dictionary oder eine Liste mit Unterfeldern beginnt mit
`present` und `known`, wie oben beim vollständigen `context`.

**Was erlauben `allow_none` und `allow_missing`?**

Das sind Einstellungen in der Feldbeschreibung, keine zusätzlichen
Eingabewerte für das Netz. Beispiel für die Beschreibung von `completed_time`:

```python
{"value": float, "wallow_none": True}
```

`value: float` legt fest: Das Feld enthält eine Zahl. `allow_none=True`
erlaubt zusätzlich `None`, etwa wenn ein Job noch nicht abgeschlossen ist:

```text
completed_time = 0     → [1, 1, 0, 0, 0]
completed_time = None  → [1, 0, 0, 0, 0]
```

Das Zahlenfeld hat weiterhin **fünf Spalten**, nicht noch zwei zusätzliche
für `allow_none`. Der Schlüssel `completed_time` muss trotzdem vorhanden sein.

`allow_missing` und `allow_none` betreffen zwei unterschiedliche Fälle:

```python
{"release_time": 0}     # Schlüssel vorhanden, Wert ist 0

{}                      # Schlüssel fehlt vollständig

{"release_time": None}  # Schlüssel vorhanden, Wert ist None
```

- **`allow_missing=True` erlaubt den zweiten Fall:** Der Schlüssel fehlt
  vollständig, wie bei `{}`.
- **`allow_none=True` erlaubt den dritten Fall:** Der Schlüssel ist
  vorhanden, sein Wert ist aber `None`.

Fehlt der Schlüssel, schreibt der Encoder für dieses Zahlenfeld
`[0, 0, 0, 0, 0]`. Ein vorhandenes Feld mit `None` wird dagegen als
`[1, 0, 0, 0, 0]` kodiert, sofern `None` erlaubt ist.

Ohne entsprechende Erlaubnis muss ein Feld vorhanden sein und darf nicht
`None` sein. Verstöße meldet der Encoder mit dem betroffenen Feldnamen.

**Wie werden mehrere Werte hintereinander geschrieben?**

`FieldEncoder` macht aus einem Dictionary mit mehreren Feldern einen
einzigen Zahlenvektor. Dazu schreibt er die kodierten Zahlenabschnitte
direkt hintereinander. Die folgenden vereinfachten Beispiele zeigen das
mit wenigen Werten.

**1. Ein Dictionary mit zwei Feldern**

Die Feldbeschreibung gibt in diesem Beispiel die Reihenfolge vor:
zuerst `released`, danach `queue_priority`.

```text
Eingabe: {"released": True, "queue_priority": 1}

Kodierte Abschnitte:
[1, 1]             # Ganzes Dictionary: vorhanden, bekannt
[1, 1, 1]          # released = True
[1, 1, 0.5, 0, 0]  # queue_priority = 1

Zusammen: [1, 1, 1, 1, 1, 1, 1, 0.5, 0, 0]
```

**Die Feldbeschreibung bestimmt also, welches Feld zuerst kommt.**
So bekommt das Netz jedes Merkmal immer an derselben Stelle.

In den weiteren Beispielen trennt `|` zur Lesbarkeit die Zahlenabschnitte.
Dieses Zeichen gehört nicht zum gespeicherten Zahlenvektor.

**2. Eine Liste: Die Reihenfolge bleibt erhalten, freie Plätze bleiben null.**

`job_queue_priorities` ist eine **Liste der Prioritäten der Jobs in einem Store**.

Für das Beispiel gilt:

```text
Eingabe [1, 0]:
Job 1 hat Priorität 1.
Job 2 hat Priorität 0.

Kapazität 3:
Drei Eintragsplätze sind vorbereitet.
Nur zwei sind belegt; der dritte bleibt frei.
```

Der Encoder unterscheidet:

```text
Vorhandene Priorität 0 → [1, 1, 0, 0, 0]
Unbenutzter Platz     → [0, 0, 0, 0, 0]
```

**Die Kapazität 3 ist hier nur ein kleines Erklärbeispiel.** Im Projekt wird
die Kapazität aus der Fabrikkonfiguration ermittelt.

**3. Ein ID-zu-Wert-Dictionary: Das ID-Verzeichnis bestimmt den Platz.**

Ein Beispiel ist `remaining_life_units_by_tool`: Zu jeder Werkzeug-ID
gehört eine Restlebensdauer. Nehmen wir drei registrierte Werkzeuge und
drei vorbereitete Eintragsplätze an:

```text
Verzeichnis: Werkzeug A → 0.25, Werkzeug B → 0.50, Werkzeug C → 0.75
Eingabe:     {"Werkzeug B": 3, "Werkzeug A": 1}

Zahlenabschnitte:
Ganzes Dictionary: [1, 1]
Platz Werkzeug A:  [1, 1, 0.25 | 1, 1, 0.5, 0, 0]
Platz Werkzeug B:  [1, 1, 0.50 | 1, 1, 0.75, 0, 0]
Platz Werkzeug C:  [0, 0, 0, 0, 0, 0, 0, 0]
```

Obwohl B in der Eingabe zuerst steht, wird A am ersten festen Werkzeugplatz
eingetragen. Jeder belegte Platz enthält die kodierte ID und den kodierten
Zahlenwert. Für C gibt es keinen Eintrag; sein Platz bleibt null.
`{"Werkzeug A": 1, "Werkzeug B": 3}` ergibt deshalb denselben Zahlenvektor.

**4. `members_from`: Es zählt nur, welche IDs enthalten sind.**

**`members_from` ist eine Einstellung in `ObservationSchema.py`.** Sie sagt
dem `FieldEncoder`: „Hier sollst du nur markieren, welche IDs enthalten sind.“

Zum Beispiel bedeutet **`"members_from": "objects"`**: Verwende dafür das
Objektverzeichnis.

```text
Objektverzeichnis: Job A, Job B, Job C
Gelieferte IDs:    Job A, Job C

Mitgliedschaftsplätze:
Job A → 1  (enthalten)
Job B → 0  (nicht enthalten)
Job C → 1  (enthalten)
```

Es entstehen also die Mitgliedschaftskennzeichen **`[1, 0, 1]`**. Die beiden
Kennzeichnungen `present` und `known` kommen davor.

Hier geht es um **zwei unterschiedliche Ebenen**:

**1. Ein einzelnes Feld**

**`False` bedeutet „Nein“, nicht „keine Information“. Auch `0` ist ein gültiger Wert.**

Vergleiche:

```python
{}                        # Der Schlüssel completed_time fehlt.

{"completed_time": None}  # Schlüssel vorhanden, aber noch keine Abschlusszeit gesetzt.

{"release_time": 0}       # Wir wissen: Freigabezeitpunkt ist 0.

{"released": False}       # Wir wissen: Der Job ist nicht freigegeben.
```

**Diese Fälle werden unterschiedlich behandelt beziehungsweise kodiert.**

```text
Zahlenfeld fehlt → [0, 0, 0, 0, 0]  # sofern allow_missing=True
Wert ist None   → [1, 0, 0, 0, 0]  # sofern allow_none=True
Zahlenwert 0    → [1, 1, 0, 0, 0]
Boolean False   → [1, 1, 0]
```

Die ersten beiden Zahlen zeigen:

- Ist das Feld vorhanden?
- Ist sein Wert bekannt beziehungsweise gesetzt?

**Wichtig:** Fehlen oder `None` müssen erlaubt sein. Sonst entsteht eine
Fehlermeldung. Konkret darf `completed_time` im Schema `None` sein, aber
nicht fehlen – das leere Dictionary im Beispiel würde dafür also einen
Fehler auslösen.

**2. Eine ganze Tabellenzeile**

Angenommen, drei Store-Zeilen sind vorbereitet, aber es gibt nur zwei Stores:

```text
Zeile 1: Store A, leer        → Zeilenmaske 1
Zeile 2: Store B, zwei Jobs   → Zeilenmaske 1
Zeile 3: kein weiterer Store → Zeilenmaske 0
```

Die dritte Zeile bleibt mit Nullen gefüllt. Das heißt **Padding**.

**Die Zeilenmaske sagt also: „Existiert dieser Eintrag?“**

**`present` und `known` sagen: „Ist dieses einzelne Feld vorhanden und sein
Wert gesetzt?“**

Die unbenutzte dritte Zeile wird nicht auf fehlende Pflichtfelder geprüft.

Hier werden drei Dinge beschrieben:

**1. Welche vorbereiteten Zeilen sind tatsächlich belegt?**

Angenommen, zwei Aktionen werden angeboten, aber vier Plätze sind vorbereitet:

```text
Platz 0: Job freigeben → Maske 1
Platz 1: Warten        → Maske 1
Platz 2: unbenutzt     → Maske 0
Platz 3: unbenutzt     → Maske 0
```

`candidates["features"]` enthält die kodierten Zahlenzeilen.
`candidates["mask"]` enthält dazu `[1, 1, 0, 0]`.

Bei Stores gilt dasselbe: **Ein vorhandener Store mit null Jobs bekommt
Maskenwert `1`.** Er existiert, obwohl er leer ist.

**2. Darf das Netz Warten auswählen?**

Das prüft die **zusätzliche Wartemaske**. Im Beispiel ist Warten zwar
angeboten, wird aber gesperrt, weil auch „Job freigeben“ möglich ist.

**Angeboten bedeutet deshalb nicht automatisch auswählbar.**

**3. Wie viele Plätze werden vorbereitet?**

Beispielsweise:

```text
max_routes = 4       → Platz für insgesamt vier Routen
max_route_steps = 3  → Platz für höchstens drei Schritte je Route
```

Diese Größen werden aus der Fabrikkonfiguration ermittelt. Reichen sie
nicht aus, meldet der Encoder einen Fehler, statt Daten wegzulassen.

Gemeint ist: **Wenn für diesen Produktionsfall keine Routen benötigt werden,
muss die Kodierung dafür keine Plätze vorbereiten.**

```text
Keine Routen benötigt
→ max_routes = 0
→ Die Routentabelle hat null Zeilen.
```

Man erfindet also keine zusätzliche Route, nur damit eine Tabellenzeile
vorhanden ist.

Ebenso gilt:

```text
Keine Bearbeitungsschritte vorgesehen
→ max_route_steps = 0
→ Keine Plätze für Bearbeitungsschritte nötig.
```

**Wichtig ist der Unterschied:**

- **Unbenutzter vorbereiteter Platz:** Eine Zeile existiert und wird mit
  Nullen gefüllt.
- **Kapazität `0`:** Es wird überhaupt keine Zeile vorbereitet.

Das Netz ist darauf ausgelegt, auch solche Tabellen mit null Zeilen zu
verarbeiten.

#### Wie Text-IDs und ihre Verweise kodiert werden

Hier geht es darum, **Namen durch feste Zahlenkennungen zu ersetzen**.

Bei drei registrierten IDs entsteht beispielsweise:

```text
Job A → 1 / 4 = 0.25
Job B → 2 / 4 = 0.50
Job C → 3 / 4 = 0.75
```

**Wozu dient das?** Dieselbe ID kann an mehreren Stellen vorkommen:

```text
Aktuelles Objekt im context:     Job B → Zahlenkennung 0.50
ID in der Objektzeile von Job B: Job B → Zahlenkennung 0.50
```

Dadurch können die Angaben im `context` mit der richtigen Objektzeile
verbunden werden.

Ein einzelnes ID-Feld für Job B ergibt:

```text
[1, 1, 0.50]
 │  │    └─ Zahlenkennung
 │  └────── Wert bekannt
 └───────── Feld vorhanden
```

**`0.50` ist nur eine Kennung. Sie sagt nicht, dass Job B besser, wichtiger
oder näher als Job A ist.**

Die ID-Kodierung bedeutet vereinfacht:

**1. Namen bekommen feste Zahlen.**

`RLObservationEncoder` erstellt dafür eine Zuordnung:

```text
Job A → 0.25
Job B → 0.50
Job C → 0.75
```

**2. Diese Zahlen werden nicht trainiert.**

Sie entstehen durch eine feste Rechenregel. Das Netz erhält beispielsweise
`0.50` statt des Namens `"Job B"`.

```text
Wert in der Anfrage:          "Job B"
Eintrag im ID-Verzeichnis:    "Job B" → 0.50
Kodierter Abschnitt fürs Netz: [1, 1, 0.50]
```

**3. Sonderwörter werden gesondert markiert.**

`"unconfigured"` bedeutet „nicht konfiguriert“. Statt einer normalen
ID-Kennung wird dafür eine zusätzliche Kennzeichnung auf `1` gesetzt.

Bei einem ID-Feld mit den erlaubten Sonderwerten `"unconfigured"` und
`"defect"` sieht das so aus:

```text
Spalten:
[vorhanden, bekannt, normale ID-Kennung, unconfigured, defect]

Normale ID 0.50 → [1, 1, 0.50, 0, 0]
"unconfigured"  → [1, 1, 0,    1, 0]
"defect"        → [1, 1, 0,    0, 1]
```

**Kurz: Namen → feste Zahlenkennung. Sonderzustände → zusätzliche
Ja/Nein-Kennzeichnungen.**

**Wie wird das aktuelle Objekt seiner Tabellenzeile zugeordnet?**

Im `context` steht die Kennung des Objekts, das gerade eine Aktion braucht.
Die Objekttabelle enthält dagegen die Zustandsdaten aller Objekte:

```text
Im context:
Aktuelle Objekt-ID = 0.50

In der Objekttabelle:
Zeile 0: Job A, ID 0.25, Zustandsdaten von A
Zeile 1: Job B, ID 0.50, Zustandsdaten von B  ← aktuelles Objekt
Zeile 2: Job C, ID 0.75, Zustandsdaten von C
```

Der Actor-Code ordnet die Kontextkennung `0.50` der Objektzeile mit
derselben Kennung zu. **So stehen ihm die Zustandsdaten von Job B zur
Verfügung.** Welche ID-Stellen dafür zusammengehören, beschreibt
`network_schema`. Beide Kennungen stammen dabei aus demselben
Objektverzeichnis.

Job B behält seine Kennung, auch wenn sich seine Zustandsdaten ändern.
Taucht später eine nicht registrierte Objekt-ID wie `"Job D"` auf, meldet
der Encoder einen Fehler.

**Objekte und Stores haben getrennte ID-Verzeichnisse**

Das folgende Beispiel betrachtet zwei verschiedene Verzeichnisse. Eine
Kennung gilt nur innerhalb ihres jeweiligen Verzeichnisses:

```text
Objektverzeichnis: {"A": 0.25, "B": 0.50, "C": 0.75}
Storeverzeichnis:  {"A": 0.50}

ID "A" als Objekt → 0.25
ID "A" als Store  → 0.50
```

Der Text `"A"` ist gleich, bezeichnet hier aber zwei unterschiedliche
Einträge. Die Feldbeschreibung legt fest, welches Verzeichnis zu einem
ID-Feld gehört. Objekt-IDs werden deshalb mit dem Objektverzeichnis
aufgelöst, Store-IDs mit dem Storeverzeichnis.

**Wie Zeilen, Spalten und Kandidaten geordnet werden**

- **Tabellenzeilen:** nach ihren ursprünglichen Schlüsseln sortiert.
- **Zahlenspalten:** in der Reihenfolge der Feldbeschreibung.
- **Kandidaten:** in der ursprünglichen Angebotsreihenfolge, nicht sortiert.
  Dadurch bezeichnet der vom Netz gewählte Index weiterhin dieselbe Aktion
  aus der angebotenen Kandidatenliste.

```text
Objektdaten in der Anfrage: Job C, Job A, Job B
Zeilen der Objekttabelle:   Job A, Job B, Job C  (sortiert)

Feldbeschreibung: released, danach queue_priority
Zahlenabschnitte: Dictionary-Kennzeichnungen, released, queue_priority

Angebotene Kandidaten bleiben unverändert:
Index 0 → Warten
Index 1 → Job freigeben

Das Netz wählt Index 1 → Job freigeben.
```

#### Wie daraus die vollständige Netzeingabe entsteht

Damit aus den einzelnen Feldern eine vollständige Beobachtung entsteht,
legt `RLObservationEncoder` die Arrays und Masken an. Anschließend lässt
er `FieldEncoder` die Felder kodieren und trägt die Zahlen an den
festgelegten Stellen ein.

Die Zahlenarrays stellt die Bibliothek NumPy bereit. Ein 1D-Vektor ist
eine Reihe von Zahlen, eine 2D-Matrix hat Zeilen und Spalten wie eine Tabelle.
`np.float32` ist das verwendete Zahlenformat mit 32 Bit und begrenzter Genauigkeit.

Der folgende Aufrufbaum zeigt die Reihenfolge im Code:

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

| Baustein                 | Aufgabe                                                                                                                              |
| ------------------------ | ------------------------------------------------------------------------------------------------------------------------------------ |
| `ObservationSchema.py` | Beschreibt die Felder und ihre Umrechnung: Zahlen, Wahrheitswerte, Kategorien, IDs und erlaubte fehlende Werte.                      |
| `RLObservationEncoder` | Prüft die Anfrage, ordnet die Daten den Tabellen zu und lässt Kontext, Tabellenzeilen und Kandidaten kodieren.                     |
| `FieldEncoder`         | Rechnet die einzelnen Felder in Zahlen um. `_write()` bearbeitet auch Unterfelder.                                                 |
| Gymnasium-`spaces`     | Beschreiben die fertige Eingabe: ihre Form, ihren Datentyp und den erlaubten Zahlenbereich. Sie rechnen die Daten nicht selbst um.   |
| `network_schema`       | Beschreibt, welche Maske zu welcher Tabelle gehört und welche ID-Spalten zusammenpassen. Aktuelle Zustandswerte stehen nicht darin. |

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

Bei diesen Sammlungen nennt `max_length` nicht direkt eine Anzahl, sondern
den Namen eines Kapazitätswerts. Beispiel: `max_length="max_tools"` und
`capacities["max_tools"]=5` bereiten fünf Werkzeugplätze vor. Enthält die
Liste nur zwei Werkzeuge, bleiben drei Plätze frei. Mehr als fünf Einträge
führen zu einem Fehler. Alle solchen Höchstzahlen stehen gemeinsam im
Dictionary `capacities`.

Der Unterschied zwischen `allow_none` und `allow_missing` wird unter
[Zahlen, fehlende Werte und Masken](#zahlen-fehlende-werte-und-masken)
mit den zugehörigen Zahlenbeispielen erklärt.

Beim Speichern muss die Beschreibung als JSON darstellbar sein. Deshalb
werden `float` und `bool` als Textnamen gespeichert und Tupel als Listen.
Die übrige Dictionary-Struktur bleibt erhalten. Beim Laden werden Felder,
Datentypen und Reihenfolge mit der erwarteten Beschreibung verglichen.

`observation_schema()` beschreibt nur die drei Eingabegruppen `context`,
`entities` und `candidates` mit ihren Masken. Die Felder einer Tabelle gelten
für jede ihrer Zeilen. Erklärtexte und Prüfregeln sind keine zusätzlichen
Eingabewerte für das Netz.

Der Encoder ignoriert keine unbekannten Felder. Er meldet das betreffende
Feld, zum Beispiel `objects[...].selected_machine_id`. Neue Observer-Felder
müssen deshalb zuerst in der zentralen Beschreibung ergänzt werden.
Auch unbekannte IDs oder zu kleine Kapazitäten führen zu einem Fehler.
Es werden keine Daten still abgeschnitten.

Das Schema beschränkt die Netzeingabe also nicht auf wenige von Hand
ausgewählte Entscheidungskriterien. Es beschreibt die bereitgestellten
Fabrikdaten mit ihren Feldern und Datentypen. Neue Daten werden trotzdem
erst übernommen, wenn ihre Beschreibung ergänzt wurde.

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
die passende Zeile in `objects`. Steht dort etwa die ID von Roboter A,
findet das Netz darüber dessen Zustandszeile mit Position und getragenem Job.

Auch ein Kandidat enthält nur seine tatsächlich gelieferten Payload-Felder.
Ein fehlendes Feld ist nicht dasselbe wie `None` und nicht dasselbe wie eine
noch am Job gespeicherte Route. Die Konfiguration zeigt grundsätzlich
vorhandene Möglichkeiten. Sie ersetzt nicht die Prüfung, welche Aktionen
im aktuellen Zustand tatsächlich möglich sind.

#### Konkrete Eingabeformen für Example 5

Die folgenden Formen gelten für **eine Beobachtung** der aktuellen Datei
`sources/simulationexamples/example_5.py`. Sie wurden mit
`observation_capacities()` und `RLObservationEncoder` aus der Konfiguration
ermittelt. Dafür wurde weder eine Simulation noch ein Netztraining gestartet.
Andere Fabriken können andere Formen brauchen.

Die Schreibweise `(43, 1597)` bedeutet zum Beispiel: 43 vorbereitete Zeilen
mit je 1597 Zahlenspalten. `(55,)` bezeichnet nur eine Reihe mit 55 Zahlen.

| Eingabefeld                          | Form           | Bedeutung                                                                                                 |
| ------------------------------------ | -------------- | --------------------------------------------------------------------------------------------------------- |
| `context`                          | `(55,)`      | Ein 1D-Vektor mit 55 Zahlen.                                                                              |
| `entities["objects"]`              | `(43, 1597)` | Bis zu 43 Objektzeilen, je ein 1D-Vektor mit 1597 Zahlen.                                                 |
| `entities["stores"]`               | `(35, 2609)` | Bis zu 35 Storezeilen mit jeweils 2609 Zahlen.                                                            |
| `entities["products"]`             | `(8, 25)`    | Produktkonfigurationen.                                                                                   |
| `entities["operations"]`           | `(12, 27)`   | Operationskonfigurationen.                                                                                |
| `entities["machines"]`             | `(12, 59)`   | Maschinenkonfigurationen; die laufenden Maschinenzustände stehen zusätzlich unter `objects`.          |
| `entities["tools"]`                | `(5, 20)`    | Werkzeugkonfigurationen.                                                                                  |
| `entities["corridors"]`            | `(3, 61)`    | Korridorkonfigurationen.                                                                                  |
| `entities["layouts"]`              | `(1, 31)`    | Layoutkonfiguration.                                                                                      |
| `entities["orders"]`               | `(8, 26)`    | Auftragskonfigurationen.                                                                                  |
| `entities["scenarios"]`            | `(1, 31)`    | Szenariokonfiguration.                                                                                    |
| `entities["configuration_maxima"]` | `(1, 22)`    | Beschriebene Konfigurationsmaxima.                                                                        |
| `entities["selected_actions"]`     | `(43, 144)`  | Vorgemerkte Aktionen dieses Snapshots; häufig sind noch keine Plätze belegt.                            |
| `entities["routes"]`               | `(3024, 37)` | Plätze für die Rest-Routen aller Jobs, nicht zwingend 3024 vorhandene Routen.                           |
| `candidates["features"]`           | `(37, 141)`  | Bis zu 37 angebotene Aktionen; pro Kandidat ein 1D-Vektor mit 141 Zahlen.                                 |
| `candidates["mask"]`               | `(37,)`      | Ein Belegungswert pro Kandidatenplatz: `1` für eine angebotene Aktion, `0` für einen Auffüllplatz. |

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

<a id="netz-und-gespeicherte-modelle"></a>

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

Der [Actor](sources/SpineML/Control/RLPolicy/MonteCarlo/MonteCarloPolicy.py)
berechnet aus jeder Zahlenzeile eine Zahlenliste mit fester Länge. Diese enthält
vom Netz gelernte Merkmale. Innerhalb einer Tabelle verarbeitet dasselbe
Teilnetz jede Zeile. Aus den belegten Zeilen werden Mittelwerte und
Maximalwerte gebildet; Auffüllzeilen zählen nicht mit.

Zusätzlich werden die ID-Verbindungen verwendet. Verweist zum Beispiel
ein Ablagekandidat auf einen Zielpuffer, bekommt die Bewertung dieses
Kandidaten auch die Daten der passenden Pufferzeile. Das Netz muss den
Zielpuffer also nicht allein aus einer beliebigen Zahlenkennung erraten.

Daraus berechnet der Actor für jeden Kandidaten einen **Logit**, also einen
gelernten Auswahlwert. Ein Logit ist noch keine Wahrscheinlichkeit.
Auffüllplätze erhalten `-inf` und können nicht gewählt werden.

Die zusätzliche [Wartemaske](#welche-aktionen-das-netz-wählen-darf) kann auch angebotene
Warteaktionen ausschließen; ihre Logits erhalten dann ebenfalls `-inf`.
`candidates["mask"]=1` heißt deshalb zunächst nur „dieser Kandidat wurde
angeboten“, nicht „er bleibt nach der Wartemaske auswählbar“.

Der gewählte Index reicht aus, um die ursprüngliche Aktion wiederzufinden.
Es muss kein Zahlenvektor zurück in einen Payload übersetzt werden.
Liefert das Netz etwa `2`, verwendet `RLSimulationPolicy` die noch vorhandene
Aktion `available_actions[2]` mit ihrem vollständigen Payload.
Das ist die dritte Aktion **dieser Anfrage**, keine dauerhafte Aktionsklasse.

Damit ist der Weg von den Fabrikdaten bis zum Kandidatenindex beschrieben.
Der nächste Abschnitt erklärt, wie die RL-Umgebung diese Auswahl mit einer
laufenden Episode verbindet. Die Berechnung der Auswahlwahrscheinlichkeiten
und die späteren Gewichtsupdates stehen anschließend im
[Trainingsablauf](#zusammenspiel-von-trainer-netz-und-rl-umgebung).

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
und führt darin eine Episode nach der anderen aus. Die Aufrufe erreichen
diese Umgebung über zwei Hüllen:

```text
_EpisodeInfo → EpisodeSeedWrapper → SpineRLEnv → Salabim-Simulation
```

Die ersten beiden Klassen sind **Hüllen** um die eigentliche Umgebung.
Jede nimmt den Methodenaufruf entgegen und gibt ihn an die nächste innere
Hülle beziehungsweise an `SpineRLEnv` weiter:

- **`_EpisodeInfo` ist die äußere Hülle.** Ihr `reset()` startet die Messung
  der realen Episodenlaufzeit und ruft das innere `reset()` auf. Ihr
  `step(index)` reicht den Index weiter. Auf dem Rückweg verpackt sie die
  Zusatzinfos im Feld `episode_summary`: Während der Episode ist es ein
  leerer Text, beim letzten Schritt ein JSON-Text mit Abschlussinfos,
  Prozess-ID und Laufzeit. Beobachtung, Reward und Endflags bleiben unverändert.
- **`EpisodeSeedWrapper` ist die innere Hülle.** Ihr `reset()` wählt den
  nächsten Simulations-Seed und ruft `SpineRLEnv.reset(seed=...)` auf.
  Ihr `step(index)` reicht den Index an `SpineRLEnv` weiter. Endet die Episode,
  erhöht sie ihren Episodenzähler. Außerdem passt sie beim Training die
  Endflags eines Zeitlimits an, wie unter „Wie eine Episode endet“ beschrieben.

`SpineRLEnv` startet pro Episode einen neuen Simulationsthread.
Innerhalb eines Workers laufen die Simulationsepisoden nacheinander.
Verschiedene Worker-Prozesse können dagegen gleichzeitig simulieren.
Unsere Simulation verwendet unter anderem Zufallsgeneratoren, die innerhalb
eines Prozesses gemeinsam genutzt werden. Deshalb trennen wir die parallelen
Simulationen durch Prozesse und führen sie nicht als gleichzeitige
Simulationsthreads im selben Prozess aus.

<a id="kalibrierung-und-seeds"></a>

#### Zeitreferenzen und automatische Zeitgrenze

Vor einem neuen Training führt `calibrate_references()` vollständige
Standardheuristik-Läufe aus. Daraus entstehen die Mittelwerte für vier
Zeitreferenzen: Produktionsdauer, Gesamtverspätung, Transportzeit und
Werkzeugwechselzeit. Spätere Zeitkennzahlen werden durch diese Referenzen
geteilt. Qualitätsquoten gehen direkt in die gewichtete Bewertung ein.

Dieselben Läufe liefern die Episodenzeitgrenze:

```text
Zeitgrenze = ceil(längste tatsächliche Heuristik-Endzeit × 2)
```

`ceil` rundet auf volle Stunden auf.
Beispiel: `811 × 2 = 1622` simulierte Stunden.
Gemessen wird der tatsächliche Simulationsendzeitpunkt `env.now()`,
nicht die Abschlusszeit eines einzelnen fertigen Jobs.
Die Reserve begrenzt lange erfolglose Läufe, garantiert aber keinen Abschluss.
Für die Automatik sind mindestens zwei vollständige Heuristikläufe nötig.

Referenzen, Bewertungsgewichte und Zeitgrenze bleiben für den Lauf fest.
Beim Fortsetzen oder Auswerten eines Netzes wird sein gespeicherter Kontext
verwendet, also dieselben Referenzen, Bewertungsgewichte und Umgebungsgrenzen.
Es gibt **kein Entscheidungslimit**.

Davon unabhängig gilt standardmäßig `response_timeout=120`: Bleibt eine
Nachricht der Simulation aus oder endet ihr Thread nicht, wird nach
120 **realen Sekunden** ein technisches Problem gemeldet. Das ist keine
Grenze in simulierten Fabrikstunden. Die optionale Diagnosevariable
`SPINEML_WAIT_SECONDS` kann das Warten auf Nachrichten verlängern;
für das Threadende bleibt `response_timeout` maßgeblich.

#### Welche Seeds wofür verwendet werden

Ein **Seed** ist der Startwert eines Zufallsgenerators.
Das heutige Webtraining verwendet diese getrennten Gruppen:

| Zweck                                                                  | Seeds im Webtraining |
| ---------------------------------------------------------------------- | -------------------- |
| Trainingssimulationen: daraus wird gelernt                             | `1–30`            |
| Heuristikläufe für Referenzen und Zeitgrenze                         | `31–40`           |
| Entwicklungsprüfungen während des Trainings                          | `41, 42`           |
| Zurückgehaltene Fälle für den Steuerungsvergleich                   | `91–100`          |
| Trainingszufall: Anfangsgewichte, Aktionsauswahl und Mischen der Daten | `201`              |

Der **Simulations-Seed** bestimmt die Zufallsziehungen in der Fabrik,
zum Beispiel bei der Defektprüfung eines bearbeiteten Jobs.
Der **Trainings-Seed** bestimmt die Anfangsgewichte des Netzes,
die gezogenen Aktionen und das Mischen der Lerndaten.

Bei **stochastischer Auswahl** wird eine Aktion nach den berechneten
Wahrscheinlichkeiten gezogen. Der zusätzliche **Policy-Seed** bestimmt
dabei die Folge dieser Zufallsziehungen. Hat Aktion A bei einer bestimmten
Beobachtung Wahrscheinlichkeit `20 %` und B `80 %`, ändert der Seed bei
unveränderten Netzgewichten diese Zahlen nicht. Er bestimmt die
konkreten Ziehungen, aber keine feste Anzahl von A- oder B-Auswahlen.

**Deterministische Auswahl** nimmt dagegen den erlaubten Kandidaten mit
dem höchsten Logit und damit der höchsten Wahrscheinlichkeit.
Diese Auswahl heißt im Code `argmax`; eine Zufallsziehung ist nicht nötig.

Die Simulations-Seeds für die Trainingsepisoden werden im jeweiligen
Worker zyklisch verwendet.
Bei `train_seeds=(10, 20, 30)` beginnt Worker 0 beispielsweise mit
`10 → 20 → 30 → 10`, Worker 1 mit `20 → 30 → 10 → 20`.
Der Episodenzähler steigt am Episodenende; der nächste Seed wird erst
beim folgenden `reset()` gewählt, nicht durch ein Adam-Update.

Seed-Listen müssen nichtleer und frei von Doppelungen sein.
Die Gruppen für Lernen und Prüfung werden getrennt gehalten.
Gleiche Seeds erleichtern Wiederholungen, garantieren aber keine
bitweise gleichen Ergebnisse auf unterschiedlichen Rechnern.
Verschiedene Aktionen können außerdem unterschiedliche Abläufe auslösen.
Abweichende interne CLI-Voreinstellungen stehen bei den
[internen Trainingsparametern](#interne-trainingsparameter).

#### Wie eine Episode endet

`terminated` und `truncated` sind Wahrheitswerte, die das Episodenende melden:
`terminated` bedeutet reguläres Ende der Aufgabe, `truncated` einen Abbruch
an einer äußeren Grenze, hier der simulierten Zeitgrenze.
Die Trainingshülle passt die Meldung eines Zeitlimits an:

| Situation                               | Direkte `SpineRLEnv`                   | `EpisodeSeedWrapper` beim Training     |
| --------------------------------------- | ---------------------------------------- | ---------------------------------------- |
| Alle Jobprozesse beendet                | `terminated=True`, `truncated=False` | unverändert                             |
| Zeitgrenze erreicht, Jobs noch unfertig | `terminated=False`, `truncated=True` | `terminated=True`, `truncated=False` |

Der Reward bleibt unverändert. Für die Return-Berechnung gilt die Zeitgrenze
als endgültiges Episodenende: Danach wird kein geschätzter Restwert
hinzugerechnet. In den Abschlussinfos steht weiterhin, dass die Simulation
wegen der Zeitgrenze endete.
Ein Simulationsfehler oder technischer Timeout ist dagegen ein Fehler,
kein reguläres Episodenergebnis.

#### Belohnung im heutigen Webtraining

Die Simulation erzeugt das Produktionsergebnis; die Belohnungsberechnung
bewertet es. Solange die Episode läuft, ist der Reward `0`.
Beim letzten Schritt verwendet das heutige Webtraining:

```text
training_cost = global_cost + 20 × unfertiger Jobanteil + 30 × Zeitlimit
reward = 1 / (1 + training_cost)
```

`global_cost` ist die gemeinsame [Bewertung der Produktionskennzahlen](#globale-bewertungszahl),
zum Beispiel von Produktionsdauer, Verspätung und Qualität.
Der unfertige Jobanteil liegt zwischen `0` und `1`. `Zeitlimit` ist `1`,
wenn die Episode an ihrer Zeitgrenze endet, sonst `0`.
Sind zum Beispiel 10 von 20 Jobs noch unfertig, beträgt dieser Anteil `0.5`.
Ein Zeitlimit mit unfertigen Jobs erhöht also die Trainingskosten.
Die Faktoren `20` und `30` sind fest gewählte Trainingszuschläge,
nicht die bei der Heuristikoptimierung gesuchten lokalen Gewichte.

Bei vollständig abgeschlossenen Jobs gilt beispielsweise:

```text
global_cost = 3  →  reward = 0.25
global_cost = 1  →  reward = 0.50
```

Kleinere Kosten ergeben eine höhere Endbelohnung.
**„Regulär beendet“ bedeutet nicht „alle Produkte sind intakt“.**
Auch ausgeschleuste oder herabgestufte Jobs können ihren Prozess beendet
haben; ihre Qualität geht zusätzlich in die Produktionskosten ein.

Die oben beschriebene Wartemaske greift bereits bei der Aktionsauswahl.
Davon getrennt sind die Reward-Einstellungen: Der Warteanteil in den
Trainingskosten hat Gewicht `0` (`training_wait_weight=0`), und auch ein
direkter Reward-Abzug für Warteaktionen ist ausgeschaltet
(`voluntary_wait_penalty=0`).

Die Berechnung verwendet die gemeinsamen Produktionskosten aus
[`GlobalSimulationEvaluation`](sources/SpineML/GlobalEvaluation/GlobalSimulationEvaluation.py)
und die Trainingszuschläge aus
[`TotalCost.py`](sources/SpineML/GlobalEvaluation/TotalCost.py).
Die frühere Basisbelohnung von `RLReward` und andere Rewardversuche
stehen nur im [Entwicklungsanhang](#gesamtkosten-und-fruehere-rewardvarianten).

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
   dargestellt; das heutige Webtraining verwendet anstelle des Returns `G`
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
| `--voluntary-wait-penalty`      | `0.0`                                | Optionaler Reward-Abzug für gewähltes Warten trotz gültiger Nicht-Wartealternative; nicht mit Wartemaske oder `past-episode-mean` kombinierbar.                                                                                                                                          |
| `--voluntary-wait-penalty-mode` | `constant`                           | `constant`: gleicher Abzug bei jeder freiwilligen Wartewahl; `progressive`: Faktor wächst mit jeder Wiederholung desselben Objekts; `logarithmic`: Faktor wächst langsamer nach einer Logarithmusformel.                                                                              |
| `--voluntary-wait-penalty-cap`  | `10`                                 | Obergrenze des Faktors für den Warteabzug, nicht die erlaubte Anzahl Warteaktionen.                                                                                                                                                                                                          |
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

Die weiterhin vorhandene Diagnosevariable `SPINEML_WAIT_SECONDS` betrifft
nur das reale Warten auf Simulationsnachrichten, nicht die simulierte
Episodenzeit. Ihr heutiges Verhalten ist ebenfalls unter
[Zeitreferenzen und automatische Zeitgrenze](#kalibrierung-und-seeds) erklärt.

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
Das heutige [Webtraining](#wenn-ein-neues-netz-trainiert-werden-muss)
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

Die ältere Basis-API von
[`RLReward`](sources/SpineML/Control/RLPolicy/Shared/RLReward.py)
lieferte bei regulärem Abschluss `1/(1+global_cost)` und beim Zeitlimit `-1`.
Bei `production_v3` ohne Kostenreward gilt am Zeitlimit dagegen
`-0.5 - 0.5 × unfertiger Jobanteil`.
Diese Modi sind nicht die heutige Web-Endbelohnung.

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
Er ist nicht Teil des heutigen Webablaufs.
