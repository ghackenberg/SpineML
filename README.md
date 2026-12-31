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
In derselben Oberfläche können neue Netze mit frei gewähltem Episodenziel und
einstellbaren Lernparametern trainiert werden. Jedes neue Netz wird separat gespeichert.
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
  - [5. Ablauf in der Weboberfläche](#vergleichsergebnisse-im-browser-ansehen)
  - [6. Ergebnisse und Grenzen](#mitgelieferte-modelle)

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
| [apps/web_app.py](sources/apps/web_app.py)                                                               | Weboberfläche für Fabrikauswahl, Heuristikoptimierung, Netztraining, Steuerungsvergleich und 3D-Simulation. |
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
Im Browser zuerst die Fabrik auswählen. Die Oberfläche startet auf Buchseite 1
und verteilt die bestehenden Bereiche auf vier Seiten:

- **Seite 1:** **„1 · Heuristische Optimierung“** und **„2 · Optimierungsergebnisse“**.
- **Seite 2:** **„3 · Passendes neuronales Netz“** und **„4 · Trainingsergebnisse“**.
- **Seite 3:** **„5 · Steuerungsvergleich“** einschließlich gespeicherter Berichte.
- **Seite 4:** **„6 · Simulation mit Visualisierung“** zum Beobachten einer ausgewählten Steuerung.

Unten wechseln die Zurück-/Weiter-Pfeile die Seite; ein Zähler zeigt die aktuelle
Seite. Von Seite 4 führt Weiter wieder zu Seite 1. Fabrikauswahl, Einleitung und
Gesamtübersicht stehen nur auf Seite 1. Die ausgewählte Fabrik gilt auf allen
vier Seiten. Eingaben und laufende Rechenaufträge bleiben beim
Seitenwechsel erhalten; das Blättern startet keinen Auftrag.

**Laufende Berechnungen stoppen:** Oben erscheint beim aktiven Auftrag ein roter
Stoppknopf. Dafür muss keine Ergebniszeile ausgewählt werden.

- **„Heuristik stoppen“:** Beendet den eigenen Simulationspool. Gesicherte Referenz- und Suchergebnisse bleiben erhalten.
- **„Training stoppen“:** Beendet den Trainer mit seinen Workern. Die letzte vollständige Trainingssicherung bleibt erhalten.
- **„Vergleich stoppen“:** Beendet die Vergleichsworker. Fertige Testfälle bleiben gespeichert.
- **„Simulation stoppen“:** Beendet den sichtbaren Lauf. Die bis dahin gemessenen Kennzahlen bleiben als unvollständiges Ergebnis gespeichert.

Erst nach bestätigtem Worker-Ende werden neue Starts freigegeben. Unterbrochene
Läufe können in ihrer Ergebnistabelle ausgewählt und fortgesetzt werden;
ungesicherte Arbeit wird wiederholt. Ohne Trainingssicherung ist stattdessen
ein erneuter Start nötig. Vor dieser Erweiterung gestartete Prozesse unterstützen
den neuen Stopp teilweise noch nicht; ein älterer Trainer kann nur nach einer
gesicherten Lernphase pausieren. Nach einem Neustart der Weboberfläche verwenden
neue und fortgesetzte Aufträge die neuen Stoppfunktionen.

Heuristikoptimierung
und Netztraining können in beliebiger Reihenfolge, aber nicht gleichzeitig gestartet werden.
Ein passendes fertiges Netz oder passende gespeicherte Heuristikgewichte
stehen für die Auswahl im Steuerungsvergleich bereit. Dort können mehrere
Heuristik-Ergebnisse und Netze gemeinsam verglichen werden. Berechnungen starten
erst über den jeweiligen roten Startknopf.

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
- **Seitlich zurückfahren:** Nach der Ablage im Hauptpuffer fährt der Roboter zuerst hoch und danach automatisch auf seine seitliche Warteposition (`x=+1` links, `x=-1` rechts). Dafür ist keine zusätzliche Policy-Auswahl nötig. Die echte Rückfahrzeit zählt zur Transportzeit; alle Steuerungen verwenden denselben Ablauf.
- **Bridge benachrichtigen:** Nach der Ablage `notify_state_change()` aufrufen.

Damit wartet ein leerer Korridorroboter nach dieser Übergabe nicht mehr in der Mitte. Eine vollständige Kollisionsprüfung oder gegenseitige Sperrung der Übergabezone ist damit noch nicht eingebaut. Da die Rückfahrt Zeit benötigt, müssen neue Ergebnisse getrennt von älteren Läufen ohne Rückfahrt bewertet werden; alte Such- und Trainingssicherungen passen nicht unverändert zu diesem geänderten Simulationsablauf.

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

Das Diagramm und die folgenden Rechenbeispiele verwenden die Vorgaben: Anfangsschrittweite `0.4`, drei Zufallssätze, Rücksetzung nach zwei und Abbruch nach vier erfolglosen Runden. Diese Suchparameter sind in der Weboberfläche einstellbar. Der Ablauf bleibt gleich; die gewählten Grenzen und die Anzahl zusätzlicher Kandidaten können sich ändern.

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
Die zusätzlich eingestellten Zufallssätze werden unabhängig davon in jeder Iteration erzeugt; voreingestellt sind drei.

**Voreinstellung:** Mit zwei maximalen Suchrunden endet die Suche schon nach zwei
Iterationen. Die Rücksetzung nach zwei erfolglosen Iterationen kann damit
nicht ausgelöst werden: Die erste Iteration legt zunächst das beste Ergebnis fest.
Das Diagramm zeigt auch die Regeln, die bei einem größeren Iterationsbudget greifen. Ein größeres Budget kann im Formular eingestellt werden.

<a id="1-produktion-mit-standardgewichten-simulieren"></a>

<a id="1-produktion-mit-dem-standardgewichtssatz-simulieren"></a>

#### 1. Mit Standardgewichten und festen Referenzen beginnen

Zuerst wird `HeuristicWeights()` mit jedem im Formular gewählten Optimierungs-Seed simuliert,
voreingestellt sind `1` und `2`. Aus diesen Baseline-Läufen entstehen die vier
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

Unter **„2 · Optimierungsergebnisse“** werden die gespeicherten Suchläufe angezeigt, die zur ausgewählten Fabrikkonfiguration und Bewertung passen. Eine Tabellenzeile zeigt unter anderem Suchkostenwert, maximale Suchrunden, Seeds, Workerzahl und Laufzeit. Durch Anklicken eines Laufs erscheinen dessen gespeicherte Kostenkurve, Produktionskennzahlen und Abweichungen vom ersten Kandidaten. Das funktioniert auch nach einem Neustart, ohne die Suche erneut auszuführen.

Die Auswahl dient nur zum Ansehen. Die teilnehmenden Gewichtssätze werden separat unter **„5 · Steuerungsvergleich“ → „Optimierte Heuristiken“** gewählt. Dort sind mehrere gespeicherte Ergebnisse gleichzeitig auswählbar. Fehlt bei einem älteren Bericht der Kandidatenverlauf, wird dies angezeigt; es werden keine Graphen aus erfundenen Daten erzeugt.

**Optimierung fortsetzen:** **„Zwischenstand“** bedeutet nur, dass der Suchlauf nicht abgeschlossen ist. Die zusätzliche Tabellenspalte **„Fortsetzen“** zeigt, ob die Wiederaufnahme möglich ist, der Lauf noch aktiv ist oder eine Sperre vorliegt. Unter einem deaktivierten Fortsetzen-Knopf steht der konkrete Grund. **„Zusätzliche Suchrunden“** erweitert das Suchbudget; `0` behält bei einem unterbrochenen Lauf das bisherige Ziel bei. Bei **„Abgeschlossen“** werden weder der Fortsetzen-Knopf noch dieses Eingabefeld angezeigt; eine neue Suche wird ausdrücklich mit **„Gewichtsoptimierung starten“** gestartet. **„Heuristik stoppen“** oben unterbricht einen aktiven Suchlauf. Neue Suchläufe speichern nach fertigen Referenz- und Kandidaten-Seed-Läufen eine `optimization_checkpoint.json`: Referenzergebnisse, Gewichtssätze, fertige Seed-Ergebnisse, bester Satz, Schrittweite, Zähler und Suchzufall. Beim Fortsetzen werden gesicherte Ergebnisse übernommen, nicht erneut simuliert. Noch nicht gesicherte Läufe müssen erneut berechnet werden.

**Programmänderungen prüfen:** Neue Suchsicherungen prüfen die eigentliche Simulations-, Steuerungs- und Bewertungsberechnung getrennt von Webtexten und der technischen Poolverwaltung. Kommentare, Zeilenumbrüche sowie reine Start-/Stoppänderungen verhindern deshalb nicht automatisch die Wiederaufnahme. Die Worker-Erstellung und Fallberechnung bleiben Teil der Prüfung. Bei älteren Sicherungen ohne diese getrennten Prüfdaten wird eine Pooländerung nur akzeptiert, wenn ihr alter Stand aus der lokalen Git-Historie verifiziert werden kann und alle übrigen Simulationsdateien unverändert sind. Ohne diesen Nachweis oder bei geänderter Fachlogik bleibt Fortsetzen gesperrt. Bestehende Sicherungen und Ergebnisse werden durch diese Prüfung nicht verändert.

Auch bei Trainings- und Vergleichsergebnissen zeigt die Oberfläche den Grund, wenn ein unvollständiger Stand nicht fortsetzbar ist. Eine vorübergehende Ressourcensperre wird von einer inkompatiblen Sicherung unterschieden. Abgeschlossene Läufe benötigen keinen Fortsetzen-Knopf.

Ältere unvollständige Berichte ohne Suchsicherung erlauben zusätzliche Runden **ab ihrem gespeicherten besten Gewichtssatz**. Schrittweite, Zähler und Suchzufall starten dabei neu; die Oberfläche nennt diesen Unterschied ausdrücklich. Jede Fortsetzung erhält einen neuen Ordner mit Verweis auf den bisherigen Bericht. Fabrik, Bewertungsziele und feste Referenzen müssen passen; für eine exakte Wiederaufnahme muss auch der relevante Simulations- und Steuerungscode unverändert sein.

Der anschließende [Steuerungsvergleich](#vergleichsergebnisse-im-browser-ansehen)
wird ausdrücklich gestartet, sobald auch ein passendes fertiges Netz vorhanden ist.
Er prüft ausschließlich die ausgewählten Steuerungen, Heuristik-Ergebnisse und Netze
auf getrennten Test-Seeds. Während dieses Vergleichs werden keine Gewichte verändert.

<a id="optimierung-starten"></a>
<a id="0-modell-laden-und-optimierung-starten"></a>

#### Start und technische Einzelheiten

Für den normalen Betrieb genügt die
[gemeinsame Weboberfläche](#installation-und-start).
Nach der Fabrikauswahl startet **„Gewichtsoptimierung starten“** die Suche
mit einem parallelen CPU-Prozesspool. Es läuft dabei keine Fabrikvisualisierung.
Layout und Code sollten während eines Laufs nicht verändert werden.

Das Formular hat drei Register: **„Grundeinstellungen“**, **„Suchverfahren“** und **„Seeds“**. Das Ändern der Eingaben startet keine Simulation. Erst der Startknopf übernimmt die geprüften Einstellungen für einen neuen Lauf. Während dieses Laufs bleiben die Einstellungen fest.

**Einstellbare Suchparameter und Umfang eines Laufs**

##### Suchparameter

Die Bedeutung aller acht Eingabefelder, ihre Vorgaben und Beispiele stehen unter
[Konfigurationsparameter der Heuristikoptimierung](#konfigurationsparameter-der-heuristikoptimierung)
im Ablauf der Weboberfläche. Die Einstellungen bestimmen das Suchverfahren;
gesucht werden weiterhin die 25 lokalen Heuristikgewichte. Die globalen
Bewertungsgewichte und die Fabrikgeometrie werden dabei nicht optimiert.

Mit den Vorgaben und den 25 Gewichten werden in zwei Iterationen höchstens
`53 + 54 = 107` unterschiedliche Kandidaten innerhalb ihrer jeweiligen
Iteration geprüft. Mit den zwei Baseline-Läufen sind das höchstens
`2 + 107 × 2 = 216` Simulationen für die Suche.
Andere Suchrunden, Kandidatenzahlen oder Seeds ändern diesen Umfang. Der spätere Steuerungsvergleich ist ein eigener Lauf: Bei zehn gemeinsamen Test-Seeds braucht jede ausgewählte Steuerung zehn Simulationen. Zwei optimierte Heuristiken und zwei Netze ergeben beispielsweise 40 Simulationen, wenn keine weiteren Steuerungen ausgewählt sind.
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
   `runner = ParallelSimulationRunner(model_file, max_workers=worker_count)`
   legt Modell und die gewählte maximale Workerzahl fest, startet aber noch keinen Pool.
   `worker_count` ist dabei die für den jeweiligen Rechner gewählte Zahl, keine feste Projektvorgabe.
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
ist deren Obergrenze. Sie wird über [worker_limits.py](sources/apps/_internal/worker_limits.py)
aus der **logischen CPU-Anzahl des Rechners** ermittelt, auf dem der Webserver läuft.
Gemeint ist die Zahl der vom Betriebssystem erkannten Verarbeitungseinheiten,
nicht eine für alle Rechner festgeschriebene Zahl von Prozessoren.

**Es gibt keine allgemeine Projektgrenze von 20 Workern.** Auf einem Rechner mit
acht logischen CPUs sind bis zu acht Worker auswählbar, auf einem Rechner mit
32 logischen CPUs bis zu 32. Zusätzlich gilt eine technische Einschränkung:
Der für Optimierung und Vergleich verwendete Python-`ProcessPoolExecutor`
erlaubt unter Windows höchstens 61 Worker pro Pool. Dort wird die kleinere Zahl
aus CPU-Anzahl und dieser Bibliotheksgrenze verwendet. Das Netztraining nutzt
einen anderen Prozessmechanismus und wird im Formular nur durch die erkannte
CPU-Anzahl begrenzt. Tatsächlich können weniger Trainingsworker laufen, wenn
weniger Episoden gleichzeitig gesammelt werden.

Dabei sind [Hintergrundthread](#modell-und-hintergrundlauf-vorbereiten)
und Poolprozesse getrennt:

- **Hintergrundthread:** Koordiniert im Oberflächenprozess Baseline und Suche;
  der separate reine Heuristikbenchmark ist optional.
- **Worker-Prozesse:** Führen die einzelnen Produktionsläufe aus.

**Beispiel:** 53 Gewichtssätze mit zwei Seeds ergeben `53 × 2 = 106` Aufträge.
Bei einer gewählten Workerzahl `N` laufen höchstens `N` gleichzeitig.
Freie Worker übernehmen weitere Aufträge.

Der Pool bleibt für Baseline und Suche sowie gegebenenfalls den optionalen
Heuristikbenchmark erhalten. Im normalen Webablauf wird er nach der Suche
geschlossen; der später gestartete gemeinsame Steuerungsvergleich verwaltet
eigene begrenzte Worker. Die Phasen warten aufeinander; ebenso jede Iteration
auf die vorherige Auswertung.
Nicht alle gewählten Worker sind daher ständig beschäftigt: Bei zwei Seeds
hat die Baseline nur zwei Aufträge, und am Stapelende können weniger Aufträge
als Worker übrig sein.

**Rechner der folgenden historischen Messungen:** Der verwendete Intel Core
i7-13700H hatte 14 physische Kerne und 20 logische Prozessoren. Diese Zahlen
beschreiben nur diesen Messrechner, nicht die Anforderungen des Werkzeugs.
Worker sind keinem bestimmten logischen Prozessor fest zugeordnet.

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

`_EpisodeInfo` und `EpisodeSeedWrapper` sind **Zusatzschichten um die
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

Im Trainingsformular ist `201` als Startwert für den Trainingszufall voreingestellt
und kann geändert werden. `MonteCarloModel` verwendet den gewählten Wert beim
Erstellen eines neuen Netzes. Dieser Seed gehört also zum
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
Die Seed-Werte der Voreinstellung stehen jeweils in der Überschrift:

Die folgenden Seed-Werte sind die **Vorgaben des Trainingsformulars**, keine fest vorgeschriebenen Werte. Alle vier Seed-Gruppen sind einstellbar. Sie dürfen sich nicht überschneiden und werden mit dem Netz gespeichert.

1. **Vor dem Training: Seeds `31–40`**

   Die zehn vollständigen Simulationsläufe mit derselben Standardheuristik
   liefern die Grundlage für beides:

   - **Referenzwerte:** Für jede der vier Zeitkennzahlen berechnen wir den
     Mittelwert über die zehn Läufe.
   - **Simulationszeitgrenze:** Wir nehmen den **längsten Simulationsendzeitpunkt**
     dieser zehn Läufe und multiplizieren ihn mit dem eingestellten Reservefaktor.
     Mit der Vorgabe `2` ergibt sich:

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

   Dafür werden echte Salabim-Prüfläufe mit einem eingefrorenen Netzstand ausgeführt. Die Ergebnisse werden gespeichert und nach Auswahl des Trainings per Häkchen unter **„4 · Trainingsergebnisse“** dargestellt: als Kostenkurven je Entwicklungs-Seed und als Tabelle einschließlich Zeitlimit-Abbrüchen. Die dargestellten Kurven verwenden die deterministische Auswahl; zusätzlich werden stochastische Prüfberichte gespeichert.

   Aus diesen Prüfungen wird **nicht gelernt**. Sie ändern weder automatisch die Lernrate noch die Netzgewichte und wählen auch nicht automatisch den besten Zwischenstand aus. Danach lernt das Netz mit den Trainings-Seeds weiter, bis das eingestellte Episodenziel erreicht ist. Das Prüfintervall ist einstellbar; geprüft wird an der nächsten vollständigen Lernphase und am Trainingsende.

4. **Abschließender Steuerungsvergleich: Seeds `91–100`**

   Während des Trainings werden diese Seeds für den späteren Endvergleich gespeichert, aber noch nicht ausgeführt. Erst ein Klick auf **„Vergleich starten“** startet die echten Salabim-Testläufe: Alle ausgewählten Steuerungen werden mit denselben gemeinsamen Test-Seeds geprüft. Dabei wird nicht gelernt. Der vollständige Ablauf steht unter [Steuerungen auf getrennten Testfällen vergleichen](#auf-getrennten-test-seeds-vergleichen).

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

<a id="belohnung-beim-webtraining"></a>

#### Belohnung beim Webtraining

Während der Episode erhält der Actor bei jedem Schritt den Reward $0$.
Erst am Ende bewertet die RL-Umgebung den Produktionslauf. Je kleiner die
Trainingskosten sind, desto größer ist die Endbelohnung.

$$
K_{\mathrm{Training}} = K_{\mathrm{global}} + \lambda_{\mathrm{unfertig}} \cdot \frac{U}{N} + \lambda_{\mathrm{Abbruch}} \cdot I_{\mathrm{Zeitlimit}}
$$

Die beiden Zuschläge werden vor einem neuen Training im Webformular eingestellt. Sie werden mit dem Lauf gespeichert und beim Fortsetzen unverändert übernommen. Das mitgelieferte Example-5-Netz und die folgenden Rechenbeispiele verwenden die Vorgaben `20` und `30`.

$$
R_{\mathrm{Ende}} = \frac{1}{1 + K_{\mathrm{Training}}}
$$

| Größe | Bedeutung |
|---|---|
| $K_{\mathrm{global}}$ | [Globale Bewertungszahl](#globale-bewertungszahl) aus Produktionsdauer, Verspätung, Transportzeit, Werkzeugwechselzeit und Qualität |
| $\lambda_{\mathrm{unfertig}}$ | Einstellbarer Zuschlag für den unfertigen Jobanteil; im Formular **„Zuschlag für den unfertigen Jobanteil“**, Vorgabe `20` |
| $U/N$ | Anteil der noch unfertigen Jobs $U$ an allen Jobs $N$ |
| $\lambda_{\mathrm{Abbruch}}$ | Einstellbarer Zuschlag bei Simulationszeitlimit; im Formular **„Zuschlag bei Simulationszeitlimit“**, Vorgabe `30` |
| $I_{\mathrm{Zeitlimit}}$ | $1$ bei Abbruch wegen der simulierten Zeitgrenze, $0$ bei regulärem Abschluss |

##### Wann ist eine Episode regulär beendet?

Eine Episode endet regulär, sobald alle Jobs ihren Prozess beendet haben.
Auch ein herabgestuftes Produkt oder ein als Ausschuss ausgeschleuster Job
kann abgeschlossen sein. Die Qualitätsverluste gehen in die globale
Bewertung ein. Bei regulärem Abschluss entfallen beide Zuschläge.

##### Wie wird Warten behandelt?

Bei eingeschalteter **Wartemaske** ist Warten gesperrt, sobald für das betreffende Objekt mindestens
eine gültige produktive Aktion verfügbar ist. Andernfalls bleibt Warten
erlaubt. Es gibt weder einen direkten Abzug pro Warteschritt noch einen
Zuschlag für die Wartequote im Endreward (`training_wait_weight=0`).
Verlängert sich durch Warten die Produktionsdauer, kann sich das trotzdem
auf die globale Bewertung auswirken.

##### Wie werden die beiden Reward-Zuschläge gewählt?

Beide Werte werden manuell im Trainingsformular gewählt. Die folgende Rechnung hilft, sie zum Kostenmaßstab der Fabrik einzuordnen; das Programm passt die Zuschläge nicht automatisch an. Sie sind keine lokalen Heuristikgewichte und keine gelernten Netzgewichte.

###### 1. Referenzkosten bestimmen

Vor dem Training werden die durchschnittlichen Globalkosten der Standardheuristik berechnet:

```math
\overline{K}_{\mathrm{Ref}} = \frac{1}{n}\sum_{i=1}^{n} K_{\mathrm{global},i}
```

###### 2. Hinreichende Bedingung für die Zuschläge

Da die Globalkosten nicht negativ sind und bei einem Zeitlimit mindestens ein Job unfertig ist, können wir folgende hinreichende Bedingung formulieren:

```math
\boxed{\overline{K}_{\mathrm{Ref}} < \lambda_{\mathrm{Abbruch}} + \frac{\lambda_{\mathrm{unfertig}}}{N_{\mathrm{gesamt}}}}
```

###### 3. Anwendung auf Example 5 mit den Vorgaben 20 und 30

Bei [Example 5](sources/simulationexamples/example_5.py) mit 24 Jobs ergaben die
[zehn Referenzläufe der Standardheuristik](trained_models/monte-carlo/mc_masked_baseline_1000/manifest.json)
im Mittel 11,9875 Punkte. Mit den Strafgewichten 30 für das Zeitlimit und
20 für den Anteil unfertiger Jobs ergibt sich

```math
11{,}9875 < 30 + \frac{20}{24}
```

```math
\boxed{11{,}9875 < 30{,}8333}
```

✅ **Die Bedingung ist erfüllt.**

Damit wird selbst ein Zeitlimit-Abbruch mit nur einem unfertigen Job und
theoretischen Globalkosten von null schlechter bewertet als der
durchschnittliche heuristische Referenzwert.

###### 4. Anwendung auf andere Fabriklayouts

Für dieses Rechenbeispiel gelten in allen vier Zeilen dieselben Zuschläge `20` und `30`. Bei einem neuen Training können andere Werte eingestellt werden. Die Fabriken B, C und D
sind fiktive Rechenbeispiele.

| Fabrik | Referenzkosten | Jobs | Untergrenze der Abbruchkosten | Bedingung |
|---|---:|---:|---:|:---:|
| Example 5 | 11,99 | 24 | 30,83 | ✅ |
| Fabrik B | 25 | 50 | 30,40 | ✅ |
| Fabrik C | 35 | 100 | 30,20 | ❌ |
| Fabrik D | 50 | 200 | 30,10 | ❌ |

❌ bedeutet, dass die Untergrenze allein keine sichere Aussage erlaubt.
Die tatsächlichen Abbruchkosten können trotzdem über den Referenzkosten liegen.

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

   **Was bedeutet Return?**

   Für jede gespeicherte Entscheidung fragen wir: **Wie viel Belohnung kam
   nach dieser Aktion bis zum Ende derselben Episode zusammen?** Diese Summe
   heißt **Return**.

   Mit der Web-Vorgabe `gamma=1` gilt: Eine spätere Belohnung wird mit ihrem
   vollen Wert addiert, nicht abgeschwächt. Die Zwischenschritte haben Reward
   `0`; erst am Ende gibt es die Abschlussbelohnung.

   **Rechenbeispiel mit drei Entscheidungen, keine Messwerte:**

   ```text
   Gespeicherte Rewards: [0, 0, 0.8]

   Return der ersten Entscheidung:       0 + 0 + 0.8 = 0.8
   Return der zweiten Entscheidung:          0 + 0.8 = 0.8
   Return der letzten Entscheidung:              0.8

   Zusätzlich berechnete Returns: [0.8, 0.8, 0.8]
   ```

   **Die gespeicherten Rewards werden nicht durch die Returns ersetzt.**
   Jeder Eintrag erhält seinen Return als zusätzlichen Wert.
   **Erst nach der Return-Berechnung werden die Einträge gemischt.**

   **Was bedeutet Lernbaseline?**

   Das Webtraining verwendet den Mittelwert früherer Episodenreturns als **Lernbaseline**.
   Damit fragen wir: **War diese Episode besser oder schlechter als die
   bisherigen Trainingsepisoden im Durchschnitt?**

   Für jede frühere Episode werden ihre Rewards zu einem Gesamtreturn addiert.
   Die Lernbaseline ist der Mittelwert dieser früheren Episodenergebnisse.
   Wieder ein **reines Rechenbeispiel**:

   ```text
   Gesamtreturn einer früheren Episode:  0.4
   Gesamtreturn einer weiteren Episode: 0.6

   Lernbaseline = (0.4 + 0.6) / 2 = 0.5
   ```

   Für eine neue Episode entsteht daraus:

   ```text
   Lerngewicht = Return − Lernbaseline

   Return 0.8 → Lerngewicht = 0.8 − 0.5 = +0.3
   Return 0.2 → Lerngewicht = 0.2 − 0.5 = −0.3
   ```

   - **Positiv:** besser als der bisherige Durchschnitt → die gewählten
     Aktionen werden beim Lernen tendenziell wahrscheinlicher.
   - **Negativ:** schlechter als der Durchschnitt → die gewählten Aktionen
     werden tendenziell unwahrscheinlicher.

   **Wann wird die Lernbaseline aktualisiert?**

   - **Trainingsanfang:** Die Baseline ist `0`, weil noch keine früheren
     Episodenergebnisse vorliegen.
   - **Aktuelle Sammlung und Lernen:** Der Vergleichswert stammt nur aus
     früheren Sammlungen. Er bleibt gleich, bis alle Gewichtsupdates der
     aktuellen Sammlung abgeschlossen sind.
   - **Danach:** Die gerade gelernten Episoden fließen in den Mittelwert ein.
     Dieser neue Mittelwert wird für die nächste Sammlung verwendet.

   **Die gespeicherten Rewards und Produktionskosten werden dabei nicht verändert.**
   Nur für die Loss-Berechnung verwenden wir `Return − Lernbaseline`.

   Diese **Lernbaseline ist etwas anderes als die Referenzwerte aus den
   Heuristikläufen**. Sie stammt ausschließlich aus früheren eigenen
   Trainingsepisoden, nicht aus Heuristikläufen.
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

   **Ein positives Lerngewicht bedeutet: Das Ergebnis war besser als der
   bisherige Durchschnitt.**

   Rechenbeispiel für einen gespeicherten Eintrag mit Kandidat `1`:

   ```text
   Return:        0.8
   Lernbaseline:  0.5
   Lerngewicht:  +0.3
   ```

   REINFORCE verwendet das als Signal: **Die damals gewählte Aktion soll bei
   einer ähnlichen Eingabe tendenziell wahrscheinlicher werden.**

   **Warum passt dazu die Loss-Formel?** `ln` ist der natürliche Logarithmus.

   ```text
   Bei Wahrscheinlichkeit 0.30:
   Loss-Beitrag = −0.3 × ln(0.30) ≈ 0.361

   Bei Wahrscheinlichkeit 0.60:
   Loss-Beitrag = −0.3 × ln(0.60) ≈ 0.153
   ```

   **Eine höhere Wahrscheinlichkeit ergibt hier einen kleineren Loss.**
   Der Optimierer versucht, den Loss zu verkleinern, und verändert dafür
   die Netzgewichte.

   Die `0.60` ist nur ein Vergleichswert, kein vorhergesagtes Trainingsergebnis.
   Im Minibatch wirken viele solcher Beiträge zusammen.

   **Wie entsteht der Loss des ganzen Minibatches?**

   Ein Minibatch enthält mehrere **gespeicherte Entscheidungen**, nicht die
   Kandidaten einer einzigen Auswahl. Jeder Eintrag hat seine eigene
   Beobachtung, seine damals gewählte Aktion und sein Lerngewicht.
   Für jeden Eintrag wird ein Loss-Beitrag wie oben berechnet.

   **Rechenbeispiel mit drei Einträgen, keine Messwerte:** Die Wahrscheinlichkeiten
   beziehen sich jeweils auf die gespeicherte Aktion bei ihrer eigenen Beobachtung.

   | Eintrag | Lerngewicht | Wahrscheinlichkeit der gespeicherten Aktion | Loss-Beitrag |
   | --- | ---: | ---: | ---: |
   | A | `+0.3` | `0.30` | `+0.361` |
   | B | `+0.3` | `0.60` | `+0.153` |
   | C | `−0.3` | `0.50` | `−0.208` |

   REINFORCE bildet daraus **einen Mittelwert**. Auch negative Beiträge werden
   dabei ganz normal mitgerechnet:

   ```text
   Minibatch-Loss = (Beitrag A + Beitrag B + Beitrag C) / 3
                 = (0.361 + 0.153 − 0.208) / 3
                 ≈ 0.102
   ```

   **Für diesen gemeinsamen Loss folgen ein `backward()` und ein Adam-Schritt.**
   Es gibt also nicht drei getrennte Gewichtsupdates für die drei Einträge,
   sondern ein gemeinsames Update für den ganzen Minibatch.
   Die Zahl `0.102` ist keine neue Belohnung, sondern die Rechengröße für dieses Lernen.

   **Trotz des gemeinsamen Mittelwerts wirkt jeder Eintrag mit seinem eigenen Lerngewicht:**

   - **A und B sind positiv:** Ihre Beiträge liefern ein Signal zugunsten
     der jeweils gespeicherten Aktion.
   - **C ist negativ:** Sein Return war kleiner als die Lernbaseline,
     beispielsweise `0.2 − 0.5 = −0.3`. Sein Beitrag liefert das Signal,
     die dort gespeicherte Aktion bei dieser Beobachtung seltener zu wählen.

   PyTorch berechnet die Gradienten des gemeinsamen Loss durch alle
   Einzelbeiträge. Es behandelt deshalb nicht alle Aktionen gleich, nur
   weil der Mittelwert positiv ist. Die Beiträge wirken zusammen auf dieselben Netzgewichte.

   **Warum ist das noch kein Beweis für eine optimale Einzelaktion?**
   Bei `gamma=1` und nur einer Abschlussbelohnung bekommen alle Entscheidungen
   derselben Episode denselben Return und dasselbe Lerngewicht.
   Eine insgesamt gute Episode kann trotzdem eine ungünstige Entscheidung enthalten.
   Positiv bedeutet hier also: **„Diese Aktion gehörte zu einer insgesamt
   überdurchschnittlichen Episode“**, nicht: „Sie war die beste mögliche Aktion.“

   **Welche Aktion gehört zu welchem Beitrag?**

   Beim Lernen wird **keine neue Aktion in Salabim ausgeführt**. Das Netz bewertet die gespeicherte Beobachtung erneut.

   Beispiel:

   ```text
   Während der Simulation:
   Das Netz hat Kandidat 1 gewählt.
   Im Puffer stehen die Beobachtung und der Aktionsindex 1.

   Beim späteren Lernen:
   Dieselbe Beobachtung läuft erneut durch das Netz.

   Aktuelle Wahrscheinlichkeiten:
   Kandidat 0 → 20 %
   Kandidat 1 → 60 %
   Kandidat 2 → 20 %

   Für den Loss dieses Puffereintrags verwenden wir 60 %,
   weil damals Kandidat 1 gewählt wurde.
   ```

   Falls der Policy-Aufruf zusätzlich einen neuen Kandidaten zieht, wird dieser beim Lernen ignoriert. **Wir lernen aus der damals ausgeführten Aktion – nicht aus einer neu vorgeschlagenen.**

6. **REINFORCE → Adam: die Netzgewichte anpassen.**

   **Pro Minibatch erfolgt ein Gewichtsupdate des Actors.** Aus den gespeicherten Entscheidungen wird ein gemeinsamer Loss berechnet. PyTorch berechnet daraus die Gradienten, und Adam passt die Netzgewichte an. Dadurch verändern sich die Auswahlwahrscheinlichkeiten und damit die Strategie des Actors.

   ```text
   Ein Minibatch → ein gemeinsamer Loss → ein Gewichtsupdate
   ```

   <a id="wiederholungen-innerhalb-der-abfolge"></a>
7. **Trainer → Puffer: Platz für die nächste Sammlung freigeben.**

   `collector.reset_buffer(keep_statistics=True)` markiert die bisherigen
   Einträge als nicht mehr belegt. Sie werden nicht noch einmal zum Lernen
   verwendet. Der reservierte RAM bleibt für die nächste Sammlung verfügbar;
   er wird nicht nach jeder Epoche an das Betriebssystem zurückgegeben.
   `keep_statistics=True` behält Episodenstatistiken, nicht alte Lerndaten.
   Ist das gesamte Episodenziel noch nicht erreicht, beginnt die nächste
   Epoche mit dem aktualisierten Actor.

<a id="vergleichsergebnisse-im-browser-ansehen"></a>
<a id="5-trainieren-speichern-und-vergleichen"></a>

### 5. Ablauf in der Weboberfläche

Die Weboberfläche hat vier Seiten. Dieser Abschnitt beschreibt für jede Seite die Bedienung, die einstellbaren Parameter und die angezeigten Ergebnisse. Die ausführlichen Dateiformate und internen Terminalbefehle stehen danach getrennt als Nachschlageteil.

1. Die Weboberfläche mit dem Befehl aus [Installation und Start](#optimierung-mit-webinterface) starten.
2. **Auf Seite 1 die Fabrik auswählen**, zum Beispiel Example 5. Diese Auswahl gilt auch auf den Seiten 2 bis 4.
3. Mit den Pfeilen am Seitenende blättern. Von Seite 4 führt der Weiter-Pfeil wieder zu Seite 1. Der Seitenwechsel startet oder beendet keine Berechnung.

| Seite | Aufgabe | Ergebnis |
| --- | --- | --- |
| [1 · Heuristikoptimierung](#seite-1-heuristik-optimieren-und-ergebnisse-ansehen) | Heuristikgewichte für die ausgewählte Fabrik suchen. | Gespeicherter bester Gewichtssatz und Suchbericht. |
| [2 · Neuronale Netze](#seite-2-netz-trainieren-und-trainingsverlauf-ansehen) | Ein neues Netz trainieren oder ein unterbrochenes Training fortsetzen. | Eigenes gespeichertes Modell, Lernkurven und Entwicklungsprüfungen. |
| [3 · Steuerungsvergleich](#seite-3-steuerungen-vergleichen) | Mehrere ausgewählte Steuerungen auf denselben Testfällen vergleichen. | Kosten und Produktionskennzahlen je Steuerung und Seed. |
| [4 · Simulation mit Visualisierung](#seite-4-eine-steuerung-in-der-fabrik-beobachten) | Einen einzelnen Lauf mit einer ausgewählten Steuerung im Browser beobachten. | 3D-Fabrikansicht und Kennzahlen dieses einen Laufs. |

**Es handelt sich nicht um eine automatisch ablaufende Kette.** Optimierung und Netztraining können in beliebiger Reihenfolge durchgeführt werden. Fertige passende Ergebnisse können direkt wiederverwendet werden. Die Visualisierung mit Zufallssteuerung oder Standardheuristik benötigt weder eine abgeschlossene Optimierung noch ein trainiertes Netz.

Zum Nachschlagen: [Gespeicherte Dateien](#abschluss-und-gespeicherte-dateien) · [Optionale Nutzung ohne Weboberfläche](#technische-nutzung-ohne-weboberfläche).

<a id="starten-und-sicher-beenden"></a>

#### Starten, stoppen und gespeicherte Ergebnisse aufrufen

Die Gesamtübersicht zum Zustand von Heuristik, Netzen, Vergleich und Visualisierung steht auf Seite 1. Auf den Folgeseiten werden nur die Stoppknöpfe und notwendigen Hinweise zu aktiven oder ungeklärten Aufträgen eingeblendet. Die Hintergrundprüfung der Startsperren bleibt auf allen Seiten aktiv. Fortschritt und Ergebnisse laufender Berechnungen aktualisieren sich automatisch.

Fabrikauswahl, Einstellungen und Ergebnisse stehen in klar umrahmten Bereichen. Jeder Arbeitsschritt hat einen eigenen Bereich; gespeicherte Ergebnisse sind von den Start- und Einstellmöglichkeiten getrennt. Auf der Visualisierungsseite sind außerdem die Fabrikansicht und die Ergebnistabelle separat eingerahmt.

- **Berechnungen starten nur über die Startknöpfe.** Fabrikauswahl, Eingaben, Seitenwechsel, Ergebnisauswahl und automatische Anzeigeaktualisierungen starten nichts.
- **Es läuft nur eine rechenintensive Aufgabe gleichzeitig:** Gewichtssuche, Netztraining, Vergleich oder visualisierte Simulation. Währenddessen sind Einstellungen, die Fabrikauswahl sowie weitere Starts und Fortsetzungen gesperrt. Stoppen, Seitenwechsel und das Ansehen gespeicherter Ergebnisse bleiben möglich. Optimierung und Netztraining können in beliebiger Reihenfolge durchgeführt werden.
- **Stoppen ist auf jeder Seite möglich.** Bei einer laufenden Berechnung erscheint der passende Knopf: **„Heuristik stoppen“**, **„Training stoppen“**, **„Vergleich stoppen“** oder **„Simulation stoppen“**. Eine neue Berechnung ist erst möglich, wenn die vorherigen Prozesse nachweislich beendet sind.
- **Fortsetzen ist nur für geeignete Zwischenstände vorgesehen.** Abgeschlossene Ergebnisse benötigen keinen Fortsetzen-Knopf. Die Bezeichnung „Zwischenstand“ allein garantiert keine Fortsetzung: Fehlt eine Sicherung oder wurden Fabrik, Simulation oder Bewertung unvereinbar geändert, nennt die Oberfläche den Grund.
- **Ergebnisse bleiben gespeichert.** Nach einem erneuten Webstart stehen die gespeicherten Läufe der ausgewählten Fabrik wieder in den Ergebnistabellen. Ein Häkchen zeigt die zugehörigen Daten; das Entfernen des Häkchens blendet sie nur aus und löscht keine Dateien.
- **Das Schließen der verwalteten Websitzung beendet laufende Berechnungen.** Nach dem Schließen des letzten zugehörigen Browser-Tabs stoppt der Webstarter nach etwa acht Sekunden den Server und seine Aufträge. Auch `Strg+C` im Starter-Terminal beendet die Sitzung. Vollständig gespeicherte Ergebnisse und Sicherungen bleiben erhalten.

#### Seite 1: Heuristik optimieren und Ergebnisse ansehen

**Zweck:** Einen lokalen Heuristikgewichtssatz finden, der die ausgewählte Fabrik mit möglichst niedrigen mittleren globalen Kosten steuert. Die Suche verändert die Steuerungsgewichte, nicht Layout oder Ausstattung der Fabrik.

##### Eine Gewichtssuche starten, ansehen und fortsetzen

**1. Einstellungen wählen**

- Die vorausgefüllten Werte aus [web_app.py](sources/apps/web_app.py) sind Vorschläge. Sie können vor dem Start an die jeweilige Fabrik angepasst werden.
- Mehr Suchrunden, zusätzliche Zufallssätze oder mehr Optimierungs-Seeds können mehr Simulationen und mehr Rechenzeit erfordern.
- Das Ändern der Eingaben startet noch keine Berechnung.
- Beim Start werden die Eingaben geprüft und mit dem Suchlauf gespeichert. Die Formulareinstellungen bleiben für diesen Lauf gleich. **Die aktuelle Schrittweite `h` darf der Algorithmus trotzdem wie im Folgenden beschrieben anpassen; ihr eingestellter Anfangswert bleibt gespeichert.**

**2. Gewichtssuche starten**

- Erst **„Gewichtsoptimierung starten“** startet die Berechnung.
- Salabim simuliert jeden Gewichtssatz mit allen ausgewählten Optimierungs-Seeds. Der CPU-Pool verteilt diese Läufe auf die eingestellten Worker.
- Für jeden Satz wird der Mittelwert seiner globalen Kosten berechnet. **Ein kleinerer Mittelwert ist besser.**
- Gesucht werden bessere Heuristikgewichte. **Fabriklayout, Maschinen und Aufträge werden durch die Suche nicht verändert.**

**3. Ergebnisse ansehen**

- Unter **„2 · Optimierungsergebnisse“** enthält die Tabelle eine Zeile je gespeichertem Suchlauf.
- Das Häkchen einer Zeile zeigt die zugehörigen Kostenkurven und Produktionskennzahlen. **Dabei wird die Suche nicht erneut ausgeführt.** Das Entfernen des Häkchens blendet die Anzeige nur aus.
- Eine erfolgreich abgeschlossene Suche speichert den besten gefundenen Gewichtssatz in `heuristic_weights.json` und den Suchbericht in `optimization_report.json`.

**4. Eine unterbrochene Suche fortsetzen**

- Den gewünschten **„Zwischenstand“** in der Tabelle auswählen. Ist seine Sicherung mit dem aktuellen Programm und der Fabrik kompatibel, kann **„Optimierung fortsetzen“** die Suche wiederaufnehmen. Bei einer Sperre nennt die Oberfläche den Grund.
- Bereits gesicherte Kandidaten-Seed-Läufe werden übernommen und nicht erneut simuliert. Noch fehlende Ergebnisse werden berechnet.
- Stoppen und Fortsetzen aktualisieren **denselben Suchlauf in derselben Tabellenzeile**. Gespeichert wird jeweils der letzte Stand im vorhandenen Laufordner, nicht eine neue Kopie je Unterbrechung. Ältere doppelte Einträge aus Fortsetzungen erscheinen zusammengefasst; ihre Dateien bleiben erhalten. Nur eine ausdrücklich neu gestartete Suche erhält eine neue Zeile.
- Beim Fortsetzen gelten die gespeicherten Sucheinstellungen, **nicht** die Eingaben für eine neue Suche.
- Nach dem Fortsetzen wird die Tabellenwahl automatisch aufgehoben: Der Verlauf erscheint oben live und nicht zusätzlich unter der Ergebnistabelle. Gespeicherte Ergebnisse lassen sich weiterhin per Häkchen ansehen.
- **„Zusätzliche Suchrunden“** erweitert bei einem vollständig gespeicherten Suchzustand das ursprüngliche Rundenziel. `0` bedeutet, dass dieses Ziel unverändert bleibt:

  ```text
  Ursprüngliches Ziel: 10 Runden, davon 3 bereits fertig.

  Zusätzliche Suchrunden = 0 → bis zum ursprünglichen Ziel von 10 Runden weiterführen.
  Zusätzliche Suchrunden = 2 → das Gesamtziel auf 12 Runden erhöhen.
  ```

Ältere Sicherungen ohne vollständigen Suchzustand erlauben nur neue Runden ab dem gespeicherten besten Gewichtssatz. Dafür ist eine Zahl zusätzlicher Runden größer als `0` nötig; Schrittweite, Zähler und Suchzufallsfolge beginnen neu. **Abgeschlossene Läufe benötigen keine Fortsetzung; inkompatible Sicherungen können nicht fortgesetzt werden.**

##### Konfigurationsparameter der Heuristikoptimierung

**Ein Gewichtssatz enthält die 25 lokalen Heuristikgewichte.** Eine Suchrunde erzeugt mehrere solcher Sätze, simuliert jeden mit allen Optimierungs-Seeds und vergleicht ihre mittleren globalen Kosten. Die folgenden Parameter bestimmen, **wie gesucht wird**; sie sind nicht die gesuchten Gewichte selbst.

| Eingabefeld | Vorgabe | Bedeutung und Beispiel |
| --- | --- | --- |
| **Maximale Suchrunden** | `2` | Höchstens so viele Suchrunden werden durchgeführt. `2` bedeutet maximal zwei Runden; jede prüft mehrere Gewichtssätze mit allen Optimierungs-Seeds. Die Grenze **„Abbrechen nach N erfolglosen Runden“** kann die Suche früher beenden. Es sind nicht nur zwei einzelne Simulationen. |
| **Parallele CPU-Worker für die Gewichtssuche** | `4`, bei weniger verfügbaren CPUs entsprechend weniger | Höchstens so viele Simulationen laufen gleichzeitig. Ein Worker simuliert jeweils **einen Gewichtssatz mit einem Seed**. Vier Worker bedeuten bis zu vier gleichzeitige Läufe, nicht vier unterschiedliche Seeds. Die Gesamtzahl der Testfälle bleibt unverändert. |
| **Anfangsschrittweite** | `0.4` | Anfangswert des Betrags `h`, der bei Nachbarvarianten von einem einzelnen Gewicht abgezogen oder dazugezählt wird. Beispiel: Gewicht `0.5` und `h=0.4` ergeben die Varianten `0.1` und `0.9`; die übrigen Gewichte bleiben jeweils gleich. Das ist **keine prozentuale Änderung**. Sobald erstmals ein bester Satz vorliegt oder eine Verbesserung gefunden wird, halbiert die Suche die aktuelle Schrittweite für die nächsten Varianten. |
| **Zufällige Gewichtssätze pro Runde** | `3` | Zusätzlich zu den Nachbarvarianten entstehen drei vollständige Zufallssätze. Dabei können mehrere Gewichte gleichzeitig anders sein. Gemeint sind **drei Sätze**, nicht drei einzelne Gewichte. Mit `0` entfällt dieser zusätzliche Suchanteil. |
| **Breiter suchen nach N erfolglosen Runden** | `2` | Zählt Runden ohne Verbesserung seit der letzten Verbesserung oder Schrittweitenrücksetzung. Bei zwei solchen Runden wird `h` wieder auf seinen Anfangswert gesetzt, zum Beispiel von `0.1` auf `0.4`. **Der bisher beste Gewichtssatz bleibt unverändert.** Der gesonderte Zähler für den Abbruch läuft weiter. |
| **Abbrechen nach N erfolglosen Runden** | `4` | Zählt, wie viele Runden hintereinander keinen besseren Gewichtssatz finden. Bei vier solchen Runden endet die Suche. Der beste bisher gefundene Satz bleibt das Ergebnis. Das Beispiel unten zeigt, wie dieser Zähler funktioniert. |
| **Optimierungs-Seeds** | `1, 2` | Startwerte für den Zufall in der Fabriksimulation. Bei `1, 2` wird jeder Gewichtssatz zweimal simuliert; der Mittelwert seiner beiden Kosten entscheidet. Vor der Suche entstehen mit denselben Seeds und der Standardheuristik die festen Zeitreferenzen. Die Fabrikkonfiguration bleibt dabei gleich. |
| **Such-Seed für zufällige Gewichtssätze** | `0` | Startwert für das zufällige Erzeugen zusätzlicher Gewichtssätze, nicht für den Fabrikzufall. Dieselbe Suche mit Such-Seed `0` erzeugt unter gleichen Bedingungen wieder dieselben zufälligen Sätze. `0` ist ein gültiger Startwert und schaltet den Zufall nicht aus. |

##### Zulässige Eingaben und Gewichtsgrenzen

- Maximale Suchrunden, die Grenze für das breitere Weitersuchen und die Abbruchgrenze sind ganze Zahlen ab `1`. Die Abbruchgrenze muss größer als die Grenze für das breitere Weitersuchen sein.
- Die Workerzahl wird passend zum jeweiligen Rechner begrenzt, nicht pauschal auf `20`. Maßgeblich sind die logische CPU-Anzahl und gegebenenfalls die [technische Prozesspoolgrenze](#parallele-optimierung-mit-mehreren-cpu-prozessen). Mehr Worker benötigen mehr Arbeitsspeicher und garantieren keine entsprechende Beschleunigung.
- Die Zahl zufälliger Gewichtssätze ist eine ganze Zahl ab `0`. Seeds sind ganze Zahlen von `0` bis `4294967295`. Die Liste der Optimierungs-Seeds darf nicht leer sein und keine doppelten Einträge enthalten. Die späteren Test-Seeds müssen davon getrennt bleiben.

Hier sind **zwei unterschiedliche Werte** gemeint:

- **Gewicht `w`:** bestimmt, wie wichtig ein Kriterium ist. Das geänderte Gewicht bleibt zwischen `0.000001` und `1`.
- **Schrittweite `h`:** bestimmt nur, **um welchen Betrag** dieses Gewicht verändert wird.

Beispiel:

```text
Gewicht:     w = 0.2
Schrittweite h = 0.000001

Nach Halbieren:
h = 0.0000005

Neues Gewicht:
w + h = 0.2000005
```

Die **Schrittweite** ist jetzt kleiner als `0.000001`. Das **Gewicht** liegt trotzdem im erlaubten Bereich.

Für die Eingabe der **Anfangsschrittweite** gilt ebenfalls mindestens `0.000001`. Erst während der Suche darf sie durch Halbieren kleiner werden.

Kurz: **Das Gewicht bleibt begrenzt. Die Änderungen daran dürfen immer feiner werden.**

##### Beispiele zu Optimierungs-Seeds und Such-Seed

**Was bedeuten die Optimierungs-Seeds `1, 2`?**

Die Fabrikkonfiguration bleibt gleich. Wir lassen sie mit zwei unterschiedlichen Startwerten für ihren Zufall laufen.

Das passiert an zwei Stellen:

1. **Vor der Suche:** Die Standardheuristik läuft einmal mit Seed `1` und einmal mit Seed `2`. Daraus entstehen die festen Zeitreferenzen für die Kostenberechnung.
2. **Während der Suche:** Jeder Gewichtssatz wird ebenfalls mit beiden Seeds simuliert. Seine beiden Kostenwerte werden gemittelt.

Beispiel mit erfundenen Kosten:

```text
Satz A: Seed 1 → 12 Punkte
        Seed 2 → 10 Punkte
        Mittelwert → 11 Punkte

Satz B: Seed 1 →  9 Punkte
        Seed 2 → 11 Punkte
        Mittelwert → 10 Punkte
```

**Hier gewinnt Satz B**, weil sein Kostenmittelwert kleiner ist.

Die Eingabe `1-5` bedeutet einfach: Seeds `1, 2, 3, 4, 5` – also fünf Simulationen je Gewichtssatz.

**Was macht der Such-Seed?**

Pro Suchrunde erzeugen wir zusätzlich beispielsweise **drei zufällige Gewichtssätze**. Der Such-Seed bestimmt, welche Zufallswerte dabei entstehen.

```text
Suche mit Such-Seed 0 starten:
→ Zufällige Gewichtssätze A, B und C

Dieselbe Suche erneut mit Such-Seed 0 starten:
→ Wieder dieselben zufälligen Gewichtssätze A, B und C
```

So können wir die Gewichtssuche unter gleichen Bedingungen wiederholen.

Der Unterschied:

- **Such-Seed:** Zufall beim Erzeugen der Gewichtssätze.
- **Simulations-Seed:** Zufall innerhalb der Fabriksimulation, beispielsweise bei Defektprüfungen.

##### Bester Gewichtssatz, Schrittweite und Abbruch

**Was bedeutet „Ausgangspunkt“ beim breiteren Weitersuchen?**

**Bei dieser Rücksetzung bleibt der bisher beste Gewichtssatz gleich. Nur die Schrittweite wird zurückgesetzt.**

Mit **„Ausgangspunkt“** ist der Gewichtssatz gemeint, aus dem die nächsten Varianten erzeugt werden.

Beispiel:

```text
Bisher bester Gewichtssatz: A
Aktuelle Schrittweite:     0.1

Zwei Runden ohne Verbesserung:
Gewichtssatz bleibt:       A
Schrittweite wird wieder:  0.4
```

Im Beispiel suchen wir also **weiter um denselben besten Satz herum**, aber mit größeren Gewichtsänderungen.

Wird in einer Runde ein besserer Satz B gefunden, wird **B zum neuen Ausgangspunkt**. Entscheidend ist der beste Satz aus **allen bisherigen Runden**, nicht nur aus der letzten Runde.

**Es gibt keine feste, sondern eine maximale Anzahl an Suchrunden.** Es gibt zwei Grenzen:

1. **Maximale Suchrunden**, z. B. `10`: Spätestens nach zehn Runden endet die Suche.
2. **Maximale aufeinanderfolgende erfolglose Runden**, z. B. `4`: Vier Runden ohne Verbesserung beenden die Suche schon früher.

**Sobald eine der beiden Grenzen erreicht ist, wird beendet und der beste gefundene Gewichtssatz gespeichert.**

**Wie zählt die Abbruchgrenze?**

Wir zählen, **wie viele Runden hintereinander keinen besseren Gewichtssatz finden**.

Beispiel mit Abbruchgrenze `4`, nachdem ein bester Satz gefunden wurde:

```text
1. Runde ohne Verbesserung → Zähler = 1
2. Runde ohne Verbesserung → Zähler = 2
   Schrittweite wird zurückgesetzt, Zähler bleibt 2.
3. Runde ohne Verbesserung → Zähler = 3
4. Runde ohne Verbesserung → Zähler = 4 → Suche endet.
```

**Die größere Schrittweite ist noch keine Verbesserung des Ergebnisses.** Deshalb zählt der Abbruchzähler weiter.

Erst wenn tatsächlich ein besserer Gewichtssatz gefunden wird, beginnt dieser Zähler wieder bei `0`.

**Wann wird die Schrittweite kleiner?**

1. **Nach der ersten Suchrunde:** Der Gewichtssatz mit dem kleinsten Kostenmittelwert wird als bisher bester Satz gespeichert. Die Schrittweite wird halbiert, zum Beispiel von `0.4` auf `0.2`. Mit dieser kleineren Schrittweite werden die Nachbarvarianten der nächsten Runde erzeugt, falls noch eine Runde folgt.
2. **Bei einer späteren Verbesserung:** Findet eine Runde einen Satz mit niedrigeren mittleren Kosten als der bisher beste Satz, wird dieser neue Satz übernommen. Die aktuelle Schrittweite wird erneut halbiert, zum Beispiel von `0.2` auf `0.1`.
3. **In beiden Fällen beginnen die zwei Zähler wieder bei `0`:** der Zähler für das breitere Weitersuchen und der Zähler für den Abbruch. Beide zählen danach neue Runden ohne Verbesserung. Gleiche Kosten wie bisher zählen nicht als Verbesserung.

**Was passiert bei der Vorgabe „Maximale Suchrunden = 2“?**

```text
Runde 1: Kandidaten prüfen, besten Satz speichern, h von 0.4 auf 0.2 halbieren.
Runde 2: Nachbarvarianten mit h = 0.2 und zusätzliche Zufallssätze prüfen; gegebenenfalls den besten Satz ersetzen.
Danach:  Suche beenden, weil die zwei erlaubten Runden durchgeführt wurden.
```

Nach der ersten Runde bleibt hier nur eine weitere Runde. Deshalb können weder zwei erfolglose Runden für die Schrittweitenrücksetzung noch vier erfolglose Runden für den vorzeitigen Abbruch zusammenkommen. **Diese Regeln können erst bei einem größeren Rundenziel greifen.** Die Einstellungen `2` für das breitere Weitersuchen und `4` für den Abbruch bedeuten also nicht, dass die Suche trotz des Rundenziels von zwei Runden weiterläuft.

<a id="training-starten"></a>
<a id="wenn-ein-neues-netz-trainiert-werden-muss"></a>
<a id="ein-neues-netz-trainieren"></a>

#### Seite 2: Netz trainieren und Trainingsverlauf ansehen

**Zweck:** Ein neuronales Netz für die ausgewählte Fabrik trainieren und seinen Lernfortschritt beurteilen. Unter **„3 · Passendes neuronales Netz“** wird angezeigt, ob schon ein fertiges passendes Netz vorhanden ist. Es kann auf Seite 3 oder 4 ohne erneutes Training verwendet werden. Trotzdem bleibt das Training eines weiteren neuen Netzes möglich.

**Voraussetzung für Training und Netzanwendung:** eine NVIDIA-GPU mit funktionierendem CUDA. Die Fabriksimulationen laufen auf der CPU, das Netz auf der GPU. Es gibt keinen automatischen Wechsel des Netzes auf die CPU.

##### Ein neues Training starten

1. **Einstellungen festlegen:** Unter **„Trainingsaufgabe“ → „Neues Netz trainieren“** einen Modellnamen und die Werte in den vier Registern wählen. Das Ändern der Eingaben startet noch keine Berechnung.
2. **Training starten:** Der Knopf **„Neues Netz trainieren“** prüft und speichert die Einstellungen und startet den Auftrag im Hintergrund. Ein zusätzliches Konsolenfenster wird nicht geöffnet.
3. **Vorbereitung abwarten:** Zuerst läuft die Standardheuristik mit den eingestellten Referenz-Seeds. Daraus werden die festen Zeitreferenzen für die Kostenberechnung und die Simulationszeitgrenze bestimmt. **Dabei lernt das Netz noch nicht; der Zähler gesicherter Trainingsepisoden steht zunächst auf `0`.**
4. **Netz trainieren:** Anschließend laufen die Trainingsepisoden. Das Netz lernt aus den abgeschlossenen Episoden; vollständige Lernstände werden als Trainingssicherungen gespeichert.
5. **Verlauf ansehen:** Unter **„4 · Trainingsergebnisse“** zeigt das Häkchen des Trainings Fortschritt, Laufzeit, Protokoll und Ergebnisse. Die Anzeige aktualisiert sich automatisch. Lernkurven erscheinen nach der ersten gesicherten Lernphase; Ergebnisse der Entwicklungsprüfungen nach deren Abschluss.

Jedes bewusst neu gestartete Training erhält einen eigenen Modellordner. Bereits vorhandene Modelle werden nicht überschrieben. Stoppen und Fortsetzen aktualisieren dagegen denselben Auftrag und dieselbe Tabellenzeile.

**Während des Trainings:**

- **Stoppen:** Der Knopf **„Training stoppen“** beendet den laufenden Auftrag. Bereits vollständig gesicherte Lernstände bleiben erhalten.
- **Websitzung offen halten:** Der Rechner muss eingeschaltet bleiben. Das Schließen des letzten SpineML-Tabs beendet die verwaltete Websitzung und ihre laufenden Berechnungen; gespeicherte Stände bleiben erhalten.
- **Trainingsgrundlage unverändert lassen:** Fabrikmodell, Trainingscode und installierte Bibliotheken während des Laufs nicht verändern.

##### Einstellungen des Trainings

Die folgenden Tabellen enthalten die **änderbaren Einstellungen** des Webtrainings. Sie werden mit dem Netz gespeichert. Die Bedeutung von Return, Lernbaseline und Minibatch wird im [Trainingsablauf](#zusammenspiel-von-trainer-netz-und-rl-umgebung) erklärt.

**Register „Grundeinstellungen“**

| Eingabefeld | Vorgabe | Bedeutung |
| --- | --- | --- |
| Name des neuen Modells | z. B. `example_5_mc` | Bezeichnung, unter der das neue Training und später das Netz wiedergefunden werden. Der Modellordner erhält zusätzlich eine eindeutige Kennung. Ein gleicher eingegebener Name überschreibt deshalb kein älteres Netz. |
| Trainingsepisoden | `1000` | Gesamtzahl der Simulationsläufe, aus denen das Netz lernen soll, über alle Worker zusammen. Auch eine am Simulationszeitlimit beendete Episode zählt dazu. Heuristik-Referenzläufe und Entwicklungsprüfungen zählen nicht mit. |
| Maximale Simulations-Worker | bis zu `2` | Obergrenze für gleichzeitig laufende Fabriksimulationen. Die nutzbare Zahl hängt zusätzlich von den Episoden pro Lernphase und den noch fehlenden Episoden ab. Beispiel: Bei vier eingestellten Workern und zwei Episoden pro Lernphase werden höchstens zwei Worker gleichzeitig benötigt. Die Rechnergrenze wird automatisch erkannt. |

**Register „Lernen“**

| Eingabefeld | Vorgabe | Bedeutung |
| --- | --- | --- |
| Lernrate | `0.0001` | Skaliert die Gewichtsänderungen, die Adam nach jedem Lern-Minibatch berechnet. Ein größerer Wert erlaubt stärkere Änderungen, garantiert aber kein besseres Ergebnis. Er ist weder eine Zahl von Episoden noch ein fester Betrag, der auf jedes Netzgewicht addiert wird. |
| Minibatchgröße | `64` | Gewünschte Zahl gespeicherter Entscheidungen, aus denen gemeinsam ein Gewichtsupdate berechnet wird. Gemeint sind beispielsweise 64 Entscheidungen aus bereits gesammelten Episoden, **nicht 64 Episoden**. Ein letzter Rest kann mit dem vorherigen Minibatch zusammengeführt werden; die tatsächliche Größe kann deshalb abweichen. |
| Episoden pro Lernphase | `2` | Zahl neuer Episoden, die vor dem Lernen gemeinsam gesammelt werden. Bei `2` werden zwei Episoden vollständig gesammelt und anschließend deren Entscheidungen in Minibatches verarbeitet; dabei können mehrere Gewichtsupdates erfolgen. Danach beginnt die nächste Lernphase. Fehlt am Trainingsende nur noch eine Episode, besteht die letzte Phase nur aus dieser einen. |
| Gamma | `1.0` | Bestimmt, wie stark später erhaltene Belohnungen beim Return abgewertet werden. Bei `1` gibt es keine zeitliche Abwertung. Bei `0.5` zählt eine Belohnung pro zusätzlichem Entscheidungsschritt nur noch halb so stark. Gezählt werden Entscheidungsschritte, nicht Fabrikstunden. |
| Entwicklungsprüfung alle N Episoden | `100` | Bestimmt, nach welchen Episodenmarken der aktuelle Netzstand mit den Entwicklungs-Seeds geprüft wird. Bei `100` sind dies die Marken 100, 200, 300 usw. Eine Prüfung beginnt erst nach einer vollständig gelernten Phase: Bei drei Episoden pro Phase liegen Prüfungen deshalb bei 102, 201 und 300 Episoden. Zusätzlich wird am Trainingsende geprüft. **Aus den Prüfläufen wird nicht gelernt.** |
| Trainingsstand alle N Lernphasen sichern | `1` | Bestimmt, wie oft der Lernstand zum späteren Fortsetzen gespeichert wird. `1` bedeutet: nach jeder vollständig gelernten Phase sichern; `5` bedeutet: regulär nach jeder fünften Phase. Das betrifft nur das Speichern, nicht die Häufigkeit der Gewichtsupdates. |

**Was bedeutet das Sicherungsintervall?**

Bei der Vorgabe `1` wird nach jeder vollständig beendeten Lernphase gesichert. Beispiel mit zwei Episoden pro Lernphase:

```text
2 Episoden simulieren → daraus lernen → Lernstand speichern
2 weitere Episoden   → daraus lernen → Lernstand speichern
```

Gesichert werden die Netzgewichte und die weiteren zum Fortsetzen benötigten Zustandsdaten, etwa der Zustand des Optimierers und die Zähler. Die laufende Fabriksimulation selbst wird nicht mitgespeichert. Nach einer Unterbrechung kann das Training beim letzten vollständig gespeicherten Stand weitergehen. Noch nicht gesicherte Arbeit muss gegebenenfalls erneut berechnet werden.

**Diese Einstellung steuert nur das Speichern – nicht die Gewichtsänderungen.** Zusätzlich kann ein Anfangsstand vor der ersten Lernphase gespeichert werden; vor Entwicklungsprüfungen und am Trainingsende wird unabhängig vom regulären Intervall gesichert.

**Sichern und Prüfen sind verschiedene Vorgänge:** Eine Sicherung bewahrt den Lernstand zum Fortsetzen. Eine Entwicklungsprüfung führt zusätzliche Simulationen aus, um die Leistung des aktuellen Netzes zu messen.

**Register „Belohnung“**

| Eingabefeld | Vorgabe | Bedeutung |
| --- | --- | --- |
| Zuschlag für den unfertigen Jobanteil | `20` | Multipliziert den Anteil der am Episodenende unfertigen Jobs und addiert das Ergebnis zu den Trainingskosten. Beispiel: 10 von 20 Jobs sind unfertig → `20 × (10 / 20) = 10` zusätzliche Kostenpunkte. Bei vollständig beendeten Jobs ist dieser Zuschlag `0`. |
| Zuschlag bei Simulationszeitlimit | `30` | Addiert den eingestellten Betrag einmal zu den Trainingskosten, wenn die Episode wegen ihrer Simulationszeitgrenze endet. Bei `30` sind dies 30 Kostenpunkte. Der Zuschlag für unfertige Jobs kommt gegebenenfalls noch dazu. Bei einem regulären Ende ohne Zeitlimit wird dieser zusätzliche Betrag nicht berechnet. |

Die beiden Zuschläge ändern den **Trainingsreward dieses Netzes**, nicht die gemeinsame Vergleichsbewertung auf Seite 3 und nicht die lokalen Heuristikgewichte. Die Formel und Beispiele stehen unter [Belohnung beim Webtraining](#belohnung-beim-webtraining).

**Register „Seeds“**

| Eingabefeld | Vorgabe | Bedeutung |
| --- | --- | --- |
| Trainings-Seed | `201` | Startwert für den Zufall im Lernprogramm: Anfangsgewichte des Netzes, gezogene Aktionen beim Lernen und Mischen der Lerndaten. Derselbe Startwert erleichtert die Wiederholung eines Versuchs. Er steuert nicht den Fabrikzufall und ist nicht die Zahl der Episoden. |
| Trainings-Seeds | `1–30` | Startwerte für den Zufall in den Fabriksimulationen, aus denen das Netz lernt, beispielsweise für Defektprüfungen. `1-30` bezeichnet 30 verschiedene Startwerte. Sie werden während des Trainings wiederholt verwendet. |
| Heuristik-Seeds für Referenzen und Zeitgrenze | `31–40` | Startwerte der Standardheuristik-Läufe vor dem Lernen. `31-40` erzeugt zehn Referenzläufe. Aus deren Ergebnissen entstehen die festen Zeitreferenzen und die Simulationszeitgrenze. Diese Läufe zählen nicht als Trainingsepisoden; mindestens zwei verschiedene Seeds sind nötig. |
| Entwicklungs-Seeds für Zwischenprüfungen | `41, 42` | Fabrikfälle, auf denen der aktuelle Netzstand während des Trainings geprüft wird. `41, 42` bezeichnet die beiden Startwerte dieser Prüfgruppe. Ihre Ergebnisse werden angezeigt, aber nicht zum Lernen verwendet. Sie sind vom abschließenden Testvergleich getrennt. |
| Zurückgehaltene Test-Seeds für den Endvergleich | `91–100` | Fabrikfälle für den später ausdrücklich gestarteten Steuerungsvergleich. `91-100` bezeichnet zehn Testfälle. Die teilnehmenden Steuerungen werden auf denselben gemeinsamen Fällen geprüft. Diese Seeds werden weder zum Lernen noch für die Entwicklungsprüfungen verwendet. |

Die vier **Simulations-Seed-Gruppen** müssen nichtleer, intern ohne Dopplungen und voneinander getrennt sein. Diese Trennregel betrifft nicht den getrennten Trainings-Seed `201`. Die Eingaben erlauben Einzelwerte und Bereiche, zum Beispiel `1-30` oder `41, 42`. Weitere Beispiele stehen unter [Welche Seeds wofür verwendet werden](#welche-seeds-wofür-verwendet-werden).

##### Trainingsergebnisse ansehen

Unter **„4 · Trainingsergebnisse“** enthält die Tabelle eine Zeile je Training. Sie zeigt **„Abgeschlossen“** oder **„Zwischenstand“**, gesicherte Episoden im Verhältnis zum Ziel, den Prozesszustand und die reale Laufzeit. **„Abgeschlossen“** bedeutet: Das Episodenziel wurde vollständig gelernt und der Webauftrag erfolgreich beendet. Die Episodenzahl allein genügt nicht.

Das Häkchen einer Zeile zeigt die zugehörigen Graphen und Prüfberichte:

- **Trainingsreward:** Einzelwerte und gleitender Mittelwert über bis zu 20 Episoden.
- **Produktionskosten:** Werte der regulär beendeten Episoden; Zeitlimit-Abbrüche werden gesondert gezählt.
- **Fertige und unfertige Jobs:** Verlauf je Trainingsepisode.
- **Entwicklungsprüfungen:** Kosten je Entwicklungs-Seed und Tabelle mit Zeitlimits. Dafür werden echte Salabim-Läufe mit einem eingefrorenen Netzstand ausgeführt, ohne daraus zu lernen.

**Nach erfolgreichem Trainingsabschluss** erscheint das Netz unter **„Gespeicherte Netze für den Steuerungsvergleich“**. Dort können auch mehrere fertige Netze gemeinsam ausgewählt werden. Die zurückgehaltenen Test-Seeds werden erst mit **„Vergleich starten“** geprüft, nicht automatisch beim Trainingsabschluss.

<a id="ein-abgebrochenes-training-fortsetzen"></a>

##### Training fortsetzen oder neu starten

**Fortsetzen bedeutet: am letzten vollständig gesicherten Lernstand weiterlernen, nicht von vorne beginnen.**

1. Ein laufendes Training über **„Training stoppen“** beenden und die bestätigte Prozessbereinigung abwarten.
2. Den Modellordner und den zugehörigen Webauftrag behalten. Die Oberfläche benötigt passende Sicherungen und Protokolle.
3. Den **„Zwischenstand“** in der Trainingstabelle auswählen und **„Training fortsetzen“** anklicken. Alternativ ist dies über **„Trainingsaufgabe“ → „Training fortsetzen“** möglich.

Die gespeicherten Gewichte, der Adam-Zustand, die Lernbaseline, Einstellungen, Zähler und Zufallszustände werden geladen. Auch Referenzwerte und ursprüngliches Episodenziel bleiben erhalten:

```text
Trainingsziel:       1.000 Episoden
Vollständig gelernt:    38 Episoden
Noch zu lernen:        962 Episoden
```

Es werden also nicht weitere 1.000 Episoden angehängt. Eine beim Abbruch noch nicht vollständig gelernte und gesicherte Sammlung wird erneut gesammelt; die laufende Fabriksimulation selbst wird nicht eingefroren.

**Noch keine gültige Sicherung vorhanden:** Wurde noch keine Episode gelernt und keine Netzsicherung angelegt, beginnt **„Training erneut starten“** die Vorbereitung mit den gespeicherten Lernparametern und der aktuellen Produktionsbewertung erneut. Dabei bleiben derselbe Auftrag, derselbe Modellordner und dieselbe Tabellenzeile erhalten; nur die Versuchsnummer steigt. Das ist keine Fortsetzung eines gesicherten Lernstands: Die noch nicht abgeschlossene Vorbereitung wird neu berechnet. Vorhandene Vorbereitungsdateien bleiben im Auftragsordner unter `preparation_attempts` archiviert. Bereits gelernte Netze werden nicht überschrieben; sie benötigen eine passende Trainingssicherung zum Fortsetzen.

Abgeschlossene Trainings zeigen keinen Fortsetzen-Knopf. Bei einer inkompatiblen Sicherung oder einem ungeklärten Prozessstatus nennt die Oberfläche den Grund der Sperre. Netzdateien und ihre Aufgaben werden unter [Gespeicherte Dateien](#abschluss-und-gespeicherte-dateien) erklärt.

<a id="auf-getrennten-test-seeds-vergleichen"></a>
<a id="steuerungen-auf-getrennten-testfällen-vergleichen"></a>

#### Seite 3: Steuerungen vergleichen

**Zweck:** Prüfen, wie gut ausgewählte fertige Steuerungen dieselbe Fabrik auf denselben Testfällen steuern. **Dabei wird nicht mehr gelernt.** Verglichen werden nur die ausgewählten Varianten, nicht automatisch alle vorhandenen Steuerungen.

##### Einen Vergleich vorbereiten und starten

1. **Teilnehmer auswählen:** Unter **„Steuerungen“** sind Zufallssteuerung und Standardheuristik einzeln auswählbar. **„Optimierte Heuristiken“** enthält die gespeicherten passenden Gewichtssuchen; mehrere Ergebnisse können gleichzeitig gewählt werden. Unter **„Gespeicherte Netze für den Steuerungsvergleich“** können ebenfalls mehrere fertige Netze ausgewählt werden. Mindestens zwei Varianten sind erforderlich.

2. **Bewertungsbedingungen prüfen:** **Die Netze dürfen unterschiedlich trainiert worden sein. Im Vergleich müssen sie aber dieselbe Aufgabe unter denselben Bedingungen lösen.**

   Beispiel:

   ```text
   Netz A wurde mit Lernrate 0.0001 trainiert.
   Netz B wurde mit Lernrate 0.0002 trainiert.

   Beim Vergleich bekommen beide:
   → dieselbe Fabrik und dieselben Test-Seeds
   → dieselbe Kostenberechnung
   → dieselbe erlaubte Simulationszeit
   ```

   **Gleiche Kostenberechnung** bedeutet: Dieselben Produktionskennzahlen werden mit denselben Gewichten und Zeitreferenzen bewertet.

   Die Einstellungen des vorherigen Trainings dürfen dagegen unterschiedlich sein. Auch unterschiedliche Trainingszuschläge sind erlaubt – **beim Vergleich gilt trotzdem für beide dieselbe Bewertungsformel**.

   Das Werkzeug prüft diese Übereinstimmung automatisch anhand der gespeicherten Modelldaten.

3. **Gemeinsame Test-Seeds prüfen:** Jede ausgewählte Steuerung wird auf denselben Simulations-Seeds geprüft. Die Fabrikkonfiguration bleibt gleich; die Seeds bestimmen die Startwerte ihres Zufalls.

   Bei einem Netz werden die Test-Seeds beim Training gespeichert. Sind mehrere Netze ausgewählt, verwendet die Oberfläche nur die Seeds, die **bei allen ausgewählten Netzen als Test-Seeds gespeichert sind**.

   Beispiel:

   ```text
   Gespeicherte Test-Seeds von Netz A: 91, 92, 93, 94
   Gespeicherte Test-Seeds von Netz B:         93, 94, 95, 96

   Gemeinsame Test-Seeds für den Vergleich: 93, 94
   ```

   Sind Standardheuristik, eine optimierte Heuristik und diese beiden Netze ausgewählt, entsteht folgender Vergleich:

   ```text
   Standardheuristik:     ein Lauf mit Seed 93 und ein Lauf mit Seed 94
   Optimierte Heuristik:  ein Lauf mit Seed 93 und ein Lauf mit Seed 94
   Netz A:               ein Lauf mit Seed 93 und ein Lauf mit Seed 94
   Netz B:               ein Lauf mit Seed 93 und ein Lauf mit Seed 94

   4 Steuerungen × 2 gemeinsame Test-Seeds = 8 Simulationen
   ```

   **Die Testfälle bleiben von der Vorbereitung getrennt.** Keiner dieser Seeds darf bei einem teilnehmenden Netz bereits zum Lernen, für die Heuristikreferenzen oder für Entwicklungsprüfungen verwendet worden sein. Bei einer optimierten Heuristik dürfen ihre Such- und Referenz-Seeds nicht als Testfälle verwendet werden. Das Werkzeug prüft dies automatisch. Fehlen gemeinsame Test-Seeds oder gibt es eine solche Überschneidung, wird der Grund angezeigt und der Vergleich nicht gestartet.

   Vor dem Start zeigt die Oberfläche die tatsächlich verwendeten Test-Seeds und die Gesamtzahl der Simulationen an.

4. **Parallele CPU-Läufe einstellen:** Ein Worker ist ein eigener Prozess, der jeweils eine Simulation bearbeitet. Das Feld **„CPU-Worker im Steuerungsvergleich“** bestimmt, wie viele Läufe der Zufallssteuerung und der Heuristiken höchstens gleichzeitig ausgeführt werden.

   Beispiel: Bei `4` CPU-Workern können bis zu vier dieser Läufe gleichzeitig laufen. Weitere Testfälle warten, bis ein Worker frei wird. Die Zahl der Testfälle bleibt unverändert. Die zulässige Workerzahl richtet sich nach dem Rechner; diese Einstellung ist unabhängig von der Workerzahl der Gewichtssuche.

   **Die Netzläufe werden getrennt ausgeführt:** Ein zusätzlicher Prozess bearbeitet sie nacheinander. Die Fabrik wird auch dort mit Salabim auf der **CPU** simuliert; nur die Berechnungen des neuronalen Netzes laufen auf der **GPU**. Die eingestellte CPU-Workerzahl erhöht nicht die Zahl gleichzeitig ausgeführter Netzläufe.

5. **Vergleich starten:** Erst der Knopf **„Vergleich starten“** beginnt die neuen Simulationsläufe. Auswählen und Einstellen allein starten keine Berechnung.

   Ausgeführt werden nur die ausgewählten Steuerungen mit den angezeigten Test-Seeds. Dafür werden neue Simulationsergebnisse erzeugt. Die Ergebnisse aus dem vorherigen Training oder der Gewichtssuche ersetzen diese Testläufe nicht. Fortschritt und Ergebnistabellen aktualisieren sich automatisch; ein Lauf wird als erfasst gezählt, sobald sein Ergebnis gespeichert ist.

**Wie entscheidet das fertige Netz im Vergleich?**

Der Vergleich verwendet die gespeicherten Netzgewichte und die zugehörigen Regeln zur Aktionsauswahl. Er zieht keine zufällige Aktion aus den berechneten Wahrscheinlichkeiten. Diese Auswahl heißt **deterministisch**. Die Netzgewichte werden beim Vergleich nicht verändert.

Für die Webnetze mit Wartemaske gilt: Unter den erlaubten Aktionen wird diejenige mit der **höchsten Wahrscheinlichkeit** gewählt. Ist eine andere gültige Aktion möglich, ist Warten nicht auswählbar. Ist nur Warten möglich, bleibt es erlaubt. Bei einem älteren Netz ohne diese Maske wird sie nicht nachträglich eingeschaltet; seine gespeicherten Auswahlregeln bleiben erhalten.

**Wenn nur Zufallssteuerung und Heuristiken teilnehmen:** Ein passendes gespeichertes Netz kann die gemeinsamen Bewertungswerte, Test-Seeds und die Zeitgrenze liefern, ohne selbst mitzulaufen. Seine Steuerung wird dann nicht verwendet und es wird kein GPU-Worker gestartet. Fehlen passende gespeicherte Bewertungsdaten, bleibt der Start gesperrt. Die Oberfläche lädt diese Werte nur; sie startet dafür keine zusätzlichen Referenzläufe.

##### Gespeicherte Vergleichsergebnisse ansehen

- Unter **„Gespeicherte Steuerungsvergleiche“** enthält die Tabelle eine Zeile je Bericht. Dort stehen Teilnehmer, Netzauswahlmodus, Status, erfasste Simulationen und Laufzeit.
- Das Häkchen lädt die zugehörigen Tabellen und Graphen. **Es startet keine Simulation und ändert nicht die Teilnehmerauswahl für einen neuen Vergleich.** Angezeigte Teilnehmer und Auswahlmodus stammen immer aus diesem Bericht; verschiedene Berichte werden nicht vermischt.
- Ein entferntes Häkchen leert nur die Anzeige. Dateien bleiben erhalten. Die Auswahl bleibt bei automatischen Aktualisierungen bestehen; ein neuer Vergleich wird zunächst ausgewählt angezeigt. Beim Neuladen wird außerdem die Teilnehmerauswahl eines noch laufenden Vergleichs wiederhergestellt.
- Auch ältere oder stochastische Berichte können ohne erneutes Laden der damaligen Netzdateien angesehen werden.

Jeder neue Webvergleich erhält einen eigenen Ordner unter `rl_runs/comparison/` mit Einstellungen, verwendeten Gewichten, Fortschritt, Protokoll und Ergebnissen. Frühere Berichte und Modelle bleiben erhalten.

**Getrennte Berichte sind nur unter gleichen Bedingungen direkt vergleichbar:** gleiche Fabrik, Test-Seeds, Bewertungsgewichte, Zeitreferenzen und Simulationszeitgrenze. Der Trainingsreward allein eignet sich nicht für diesen Vergleich, weil Netze mit unterschiedlichen Zuschlägen trainiert werden können.

##### Einen unterbrochenen Vergleich fortsetzen

Den unvollständigen Vergleich in der Tabelle auswählen und **„Vergleich fortsetzen“** anklicken. Gültige fertige Testfälle bleiben erhalten; nur fehlende oder technisch fehlgeschlagene Fälle werden erneut ausgeführt. Ein korrekt erfasster Zeitlimit-Lauf ist bereits ein Ergebnis und wird nicht allein wegen seines Zeitlimits wiederholt. Der neue Fortsetzungsbericht enthält die übernommenen und die neu berechneten Fälle; der ursprüngliche Bericht bleibt unverändert erhalten.

Steuerungen, Test-Seeds, Fabrik, Netzdateien und Bewertungsbedingungen bleiben gleich. Bereits vollständig abgeschlossene Vergleiche zeigen keinen Fortsetzen-Knopf. Er erscheint nur für unvollständige, fortsetzbare Vergleiche. Wenn die Berechnung früherer Teilergebnisse nicht mehr unverändert nachweisbar ist, werden alte und neue Kosten nicht gemischt; die Oberfläche zeigt die fehlende Voraussetzung. Konkurrierende oder ungeklärte Rechenaufträge verhindern weiterhin eine Fortsetzung.

##### Welche Kosten zeigt der Vergleich?

**Produktionskosten und Gesamtkosten sind nicht dasselbe:**

1. **Produktionskosten `global_cost`:** Sie bewerten Produktionsdauer, Verspätung, Transport, Werkzeugwechsel und Qualität, wie unter [Globale Bewertungszahl](#globale-bewertungszahl) erklärt.
2. **Unfertiger Jobanteil:** Unfertige Jobs geteilt durch alle Jobs. Beispiel: 6 von 24 Jobs sind unfertig → `6 / 24 = 0.25`.
3. **Freiwilliger Warteanteil:** Wartewahlen trotz einer gültigen Nicht-Warteaktion geteilt durch alle Entscheidungen mit Auswahl. Ohne solche Entscheidungen ist der Anteil `0`.
4. **Zeitlimit:** `1`, wenn der Lauf mit unfertigen Jobs an der Simulationszeitgrenze abgebrochen wird, sonst `0`.

Daraus werden für alle ausgewählten Steuerungen dieselben Gesamtkosten berechnet (`production_v3`):

```text
total_cost = global_cost + 20 × unfertiger Jobanteil
                         + freiwilliger Warteanteil + 30 × Zeitlimit
```

**Diese Vergleichsformel bleibt für alle Steuerungen gleich:** `20` für den unfertigen Jobanteil, `30` für das Zeitlimit und Wartegewicht `1`. Andere Werte im Trainingsformular ändern nur den Trainingsreward des neuen Netzes, nicht diese gemeinsame Vergleichsbewertung. Im Webtraining bleibt das direkte Wartegewicht `0`. Die globalen Produktionskosten `global_cost` werden in beiden Fällen aus denselben Produktionskennzahlen berechnet.

##### Wann wird ein Mittelwert angezeigt?

Für einen gültigen Gruppenmittelwert muss der Vergleich abgeschlossen sein.

- **Produktionskosten und Produktionskennzahlen:** Nur wenn alle vorgesehenen Läufe der Gruppe regulär beendet wurden.
- **Gesamtkosten:** Auch Zeitlimit-Läufe dürfen enthalten sein. Es müssen aber alle vorgesehenen Fälle vorliegen.
- **Fehlende Ergebnisse oder technische Fehler:** Dafür gibt es keinen gültigen Gruppenmittelwert. Die Oberfläche zeigt **„—“ mit Begründung**, nicht `0`.

Abschlussquote, fertige Jobs und Zeitlimits bleiben zusätzlich sichtbar. Jeder Simulations-Seed zählt bei der Mittelung gleich viel.

<a id="eine-steuerung-in-der-3d-simulation-beobachten"></a>

#### Seite 4: Eine Steuerung in der Fabrik beobachten

**Zweck:** Einen einzelnen Salabim-Lauf mit einer ausgewählten Steuerung als schematische 3D-Fabrik im Browser beobachten. Diese Seite ist unabhängig von einem abgeschlossenen Steuerungsvergleich nutzbar. Mit Zufallssteuerung oder Standardheuristik sind dafür weder ein trainiertes Netz noch optimierte Heuristikgewichte erforderlich.

##### Einstellungen der Einzelsimulation

Zur Auswahl stehen Zufallssteuerung, Standardheuristik, eine gespeicherte optimierte Heuristik oder ein fertig trainiertes, zur Fabrik passendes Netz. Für die Anwendung des Netzes wird CUDA auf dem Rechner des Webservers benötigt; für die anderen Steuerungen nicht.

| Eingabefeld | Bedeutung |
| --- | --- |
| **Steuerung für die Simulation** | Genau eine Steuerung für diesen Lauf. Eine optimierte Heuristik lädt den gewählten gespeicherten Gewichtssatz. Ein Netz lädt seine gespeicherten Gewichte und wählt jeweils den erlaubten Kandidaten mit dem höchsten Auswahlwert, ohne zufällige Aktionsauswahl. Es wird nichts neu trainiert oder optimiert. |
| **Simulations-Seed** | Startwert für die Zufallsfolge dieses Laufs, zum Beispiel bei Defektprüfungen; Vorgabe `91`. Bei Zufallssteuerung bestimmt er auch deren zufällige Aktionen. `91` bedeutet einen Lauf mit diesem Startwert, nicht 91 Wiederholungen. |
| **Simulationsgeschwindigkeit** | Gewünschte **simulierte Fabrikstunden pro realer Sekunde**; Vorgabe `5`, einstellbar von `0.1` bis `100`. Bei `5` sollen in einer realen Sekunde fünf Fabrikstunden vergehen. Der tatsächliche Lauf kann bei hohem Rechenaufwand langsamer sein. Die Einstellung ändert nicht die im Modell hinterlegten Maschinen- oder Robotergeschwindigkeiten. |

##### Simulation starten und anhalten

1. Die Steuerung, den Simulations-Seed und die gewünschte Geschwindigkeit einstellen.
2. **„Simulation starten“** anklicken. Salabim simuliert die Fabrik in einem getrennten Prozess. Die 3D-Ansicht erscheint direkt in der Webseite; zusätzliche Simulationsfenster werden nicht geöffnet.
3. Roboter, Maschinen, Puffer und Jobs in der Ansicht beobachten. Status und Simulationszeit werden aktualisiert. Die Kamera lässt sich drehen, verschieben und zoomen; beim Zeigen auf ein Objekt werden Zustandsangaben sichtbar. Eine lange Liste einzelner Entscheidungen wird nicht eingeblendet.
4. **„Simulation stoppen“** beendet den Lauf vorzeitig. Ein Seitenwechsel allein beendet ihn nicht. Die allgemeinen Startsperren und das Beenden der verwalteten Websitzung gelten auch hier.

Optimierte Heuristiken laden ihren gespeicherten Gewichtssatz. Das Netz verwendet seine gespeicherten Gewichte und die gespeicherte Wartemaske; es wählt deterministisch. **Während der Visualisierung wird weder trainiert noch optimiert.**

##### Ergebnisse dieses Laufs ansehen

- Unter **„Gespeicherte Simulationsergebnisse“** steht eine Zeile für einen Lauf mit **genau einem Seed**, nicht für einen Mittelwert über mehrere Seeds.
- Ein vollständiger Lauf zeigt Steuerung, Seed, Status und gemessene Produktionskennzahlen: Produktionsdauer, Verspätung, Transportzeit, Werkzeugwechselzeit, fertige und offene Jobs sowie Qualität.
- Ein gestoppter Lauf oder ein Lauf mit Zeitlimit wird als **„Unvollständig“** gekennzeichnet. Die bisherigen Teilkennzahlen bleiben erhalten; es gibt keine vergleichbaren globalen Kosten und kein vollständiges Produktionsergebnis.
- Technisch fehlgeschlagene Läufe werden aus dieser Ergebnistabelle ausgeblendet. Ihre Dateien bleiben zur Fehlersuche erhalten.
- Das Häkchen einer gespeicherten Zeile lädt die Kennzahlen und die **letzte gespeicherte 3D-Szene**. Es startet keine neue Simulation und spielt nicht die gesamte Animation erneut ab.

**Kosten nur mit passender Bewertungsgrundlage:** Die globalen Produktionskosten werden nach derselben Formel wie im Steuerungsvergleich berechnet, mit den für diesen Lauf gespeicherten Bewertungsgewichten und Zeitreferenzen. Unterschiedliche Referenzen werden nicht als gleichwertige Kosten nebeneinandergestellt. Fehlen die gespeicherten Referenzwerte, bleibt das Kostenfeld leer; es wird nicht mit späteren Werten neu gerechnet.

Auch ein neuer Zufalls- oder Standardheuristiklauf kann ohne fertiges Netz und ohne Optimierung gestartet werden. Dann werden seine Produktionskennzahlen angezeigt, aber ohne vorhandene Referenzwerte keine globalen Kosten berechnet. Die Visualisierung startet dafür keine zusätzliche Kalibrierung. **Ein einzelner sichtbarer Lauf ersetzt keinen Steuerungsvergleich über mehrere Test-Seeds.**

Ergebnisse und Fabrikzustände bleiben unter `rl_runs/visualization/<lauf>/` gespeichert. `actions.jsonl` dient der technischen Fehlersuche und wird nicht als Entscheidungsliste auf der Seite angezeigt.

**Bei Startproblemen:** Die Fehlermeldung steht über der Fabrikansicht. Nach bestätigtem Prozessende wird der Startknopf wieder freigegeben, auch bei einem Abbruch vor der ersten Szene. Ein fehlgeschlagener Lauf startet nicht von selbst neu. Unter Windows werden Lesen und Schreiben der Live-Daten koordiniert; eine kurzzeitig gesperrte Zwischenanzeige beendet nicht die Simulation.

<a id="bibliotheken-und-parameter-der-browser-visualisierung"></a>

##### Bibliotheken der 3D-Ansicht

**Salabim berechnet den Fabrikablauf. Three.js zeichnet die 3D-Ansicht dieses Ablaufs.** Die Browseransicht ist eine eigene schematische Darstellung, keine eingebettete Salabim-Desktopanimation.

| Bibliothek | Aufgabe in der Weboberfläche |
| --- | --- |
| **Salabim** | Simuliert auf dem Server die Jobs, Bearbeitungen, Roboterbewegungen und Zeiten. Die ausgewählte Steuerung entscheidet, welche gültigen Aktionen ausgeführt werden. |
| **Three.js** | JavaScript-Grafikbibliothek für die 3D-Fabrik im Browser. Zeichnet über WebGL Maschinen, Roboter, Puffer und Jobs sowie Kamera und Beleuchtung. Sie berechnet **keine Produktionsentscheidungen oder Kosten**. |
| **Streamlit** | Baut die vier Webseiten mit Eingabefeldern, Start- und Stoppknöpfen sowie Statusanzeigen auf. Eine eigene Streamlit-Komponente bindet die Three.js-Ansicht ein und übergibt ihr die Szenendaten. |
| **Altair** | Zeichnet die Kennzahlendiagramme der Optimierung, des Trainings und des Vergleichs. Diese Diagramme sind etwas anderes als die 3D-Fabrik. |
| **pandas** | Bereitet die Ergebnisdaten für Tabellen und Diagramme auf. Zeichnet und simuliert die Fabrik nicht. |

Die eigene Klasse [BrowserScene](sources/apps/_internal/visualization/browser_scene.py) liest die Positionen und Zustände aus der laufenden Salabim-Simulation und stellt sie als Szenendaten bereit. [browser_scene_view.py](sources/apps/_internal/visualization/browser_scene_view.py) übergibt diese Daten an die Browserkomponente. Der eigene [JavaScript-Code](sources/apps/_internal/visualization/assets/browser_scene.js) aktualisiert damit die Three.js-Objekte. Das Drehen oder Zoomen ändert nur die Kamera, nicht den Fabrikablauf.

**Installation:** Three.js ist in der Version `0.188.0` mit [MIT-Lizenz](sources/apps/_internal/visualization/assets/LICENSE) unter [assets](sources/apps/_internal/visualization/assets) mitgeliefert. Deshalb steht es nicht als Python-Paket in `pyproject.toml`; für den normalen Start sind weder ein zusätzliches `pip install` noch `npm` oder das Nachladen dieser Bibliothek aus dem Internet nötig. Die übrigen genannten Bibliotheken werden über die Python-Projektabhängigkeiten installiert. Für die 3D-Ansicht wird ein WebGL-fähiger Browser benötigt. **CUDA wird für die Anwendung des neuronalen Netzes benötigt, nicht für das Zeichnen der Browseransicht.** Die separate Simulation über `start_simulation.py` behält ihre native Salabim-Visualisierung.

<a id="abschluss-und-gespeicherte-dateien"></a>

#### Gespeicherte Dateien

**Die Fabrikdatei beschreibt die Fabrik. Die Netzdatei enthält die gelernten Gewichte.** Das sind zwei verschiedene Dinge:

```text
example_5.py → Layout und Aufträge
model.pt     → trainierter Actor für die Aktionsauswahl
```

**Das mitgelieferte fertige Netz für Example 5 liegt hier:**

```text
trained_models/monte-carlo/mc_masked_baseline_1000/
```

Neue Webtrainings speichern Netzdateien, Sicherungen und Lernprotokolle gemeinsam im neuen Modellordner. Der Modellname erhält eine eindeutige Kennung. Die übrigen Ergebnisse werden nach Art der Berechnung getrennt gespeichert:

```text
trained_models/monte-carlo/<Modellname_Kennung>/ → Netz, Sicherungen und Lernprotokolle
rl_runs/training_jobs/<Modellname_Kennung>/     → Startplan und Status des Webauftrags
rl_runs/optimization/<Suchlauf>/               → Heuristikgewichte, Suchsicherung und Suchbericht
rl_runs/comparison/<Vergleichskennung>/         → Ergebnisse eines Steuerungsvergleichs
rl_runs/visualization/<Laufkennung>/            → Kennzahlen und Fabrikzustände eines Einzellaufs
```

Für die Wiederaufnahme über die Oberfläche bleiben Modellordner und zugehöriger Webauftrag erhalten. Zum Anwenden des mitgelieferten fertigen Netzes ist kein neuer Trainingsauftrag nötig.

Die folgenden Abschnitte erklären die sechs zentralen Trainingsdateien anhand des gespeicherten Example-5-Laufs `mc_masked_baseline_1000`. Die Zahlen sind Angaben dieses Laufs, keine allgemeinen Vorgaben für andere Fabriken. Gekürzte Ausschnitte sind ausdrücklich gekennzeichnet. Zusätzliche Fortschritts- und Prüfdateien werden anschließend erklärt.

##### 1. `manifest.json`: Beschreibung des Netzes und seines Trainings

Ein *Manifest* ist hier eine **Begleitdatei zum gespeicherten Netz**. Der Name wurde im Projekt für diese Beschreibung gewählt; er ist keine Vorgabe von PyTorch oder Tianshou. Die Lade- und Speicherfunktionen erwarten die Datei unter diesem Namen.

Die Datei enthält Einstellungen, Feldbeschreibungen und Kennzahlen der Heuristik-Vorläufe. **Sie enthält keine gelernten Netzgewichte und keine vollständige Sammlung der tatsächlichen Netzeingaben.**

###### 1. `artifact_context`: Zu welcher Fabrik gehört das Netz?

Dieses Dictionary enthält den Zusammenhang zwischen Netz, Fabrik, Bewertung und Eingabeformat.

| Eintrag | Bedeutung |
| --- | --- |
| `schema_version` | Version der Datenkodierung. |
| `model_file` | Ursprünglicher Pfad zur Fabrikdatei, nicht zur Netzdatei. |
| `model_sha256` | Fingerabdruck der Fabrikdatei. Damit wird geprüft, ob das gespeicherte Netz zur geladenen Fabrik gehört. |
| `global_weights` | Feste Gewichte für die globale Kostenbewertung. |
| `baseline_reference_values` | Zeitreferenzen aus den Standardheuristik-Läufen vor dem Training. |
| `environment` | Einstellungen der RL-Umgebung und Kapazitäten der vorbereiteten Eingabetabellen. |
| `observation_schema` | Beschreibung der Eingabefelder und ihrer Typen. |

**`global_weights`: Wie werden die Produktionskennzahlen gewichtet?**

| Bewertungsgröße | Gespeichertes Gewicht |
| --- | ---: |
| Produktionsdauer `makespan` | `5` |
| Gesamtverspätung `total_tardiness` | `4` |
| Transportzeit `total_transport_time` | `1` |
| Werkzeugwechselzeit `tool_change_time` | `1` |
| Nacharbeitsquote `rework_job_penalty` | `3` |
| Ausschussquote `scrap_job_penalty` | `4` |
| Herabstufungsquote `downgrade_job_penalty` | `3` |

Diese Faktoren bewerten das Produktionsergebnis. **Sie sind weder die gelernten Netzgewichte noch die lokalen Heuristikgewichte.**

**`baseline_reference_values`: Welche Zeitreferenzen gelten?**

Die Werte sind Mittelwerte aus zehn Standardheuristik-Läufen mit den Seeds `31–40`. Die Tabelle zeigt sie gerundet:

| Eintrag | Bedeutung | Referenzwert in simulierten Stunden |
| --- | --- | ---: |
| `makespan` | Dauer bis zum letzten Jobabschluss, gemessen ab Produktionsbeginn. | `748,53` |
| `total_tardiness` | Summe der Verspätungen aller Jobs. | `7.181,42` |
| `total_transport_time` | Summe der Transportzeiten der Roboter. | `886,23` |
| `tool_change_time` | Summe der Werkzeugwechselzeiten. | `117,61` |

Bei der Kostenberechnung wird jede Zeitkennzahl durch ihren Referenzwert geteilt. Die Gesamtverspätung ist eine Summe über Jobs, keine durchschnittliche Verspätung eines einzelnen Jobs.

**`environment`: Welche Grenzen und Eingabegrößen gelten?**

| Eintrag | Wert | Bedeutung |
| --- | --- | --- |
| `max_simulation_time` | `1570` | Simulationszeitgrenze je Episode in Fabrikstunden. |
| `response_timeout` | `120` | Erlaubtes technisches Warten auf eine Simulationsnachricht oder das Threadende in realen Sekunden. |
| `cost_version` | `production_v3` | Verwendete Kostenbewertung. |
| `training_wait_weight` | `0` | Kein direkter Zuschlag für den freiwilligen Warteanteil im Trainingsreward. |

Neue Läufe speichern hier zusätzlich `unfinished_job_weight` und `time_limit_penalty`: die im Formular gewählten Zuschläge für unfertige Jobs und das Simulationszeitlimit. Im älteren mitgelieferten Manifest fehlen diese beiden Einträge; dort gelten die bisherigen Werte `20` und `30`. Die Datei wird beim Laden nicht umgeschrieben.

Die übrigen Größen legen die vorbereiteten Plätze fest:

```text
max_actions          = 37    Kandidatenplätze
max_entities         = 43    Objektzeilen
max_stores           = 35    Storezeilen
max_operations       = 12    Operationszeilen
max_products         = 8     Produktzeilen
max_tools            = 5     Werkzeugplätze
max_config_machines  = 12    Maschinenzeilen
max_corridors        = 3     Seitenkorridore
max_layouts          = 1     Layout
max_orders           = 8     Aufträge
max_scenarios        = 1     Szenario
max_jobs             = 24    Jobs
max_routes           = 3024  Plätze in der Routentabelle
max_route_steps      = 3     Schritte je Route
```

**Eine Kapazität ist eine vorbereitete Höchstzahl.** `max_actions=37` bedeutet nicht, dass bei jeder Entscheidung 37 Aktionen angeboten werden. Nicht belegte Plätze werden durch Masken gekennzeichnet.

**`observation_schema`: Welche Felder können als Netzeingabe vorkommen?**

| Gruppe | Beschriebene Informationen |
| --- | --- |
| `context` | Simulationszeit, aktuell betrachtetes Objekt und auslösende Objekt-IDs. |
| `entities` | Objektzustände, Stores, Produkte, Operationen, Maschinen, Werkzeuge, Korridore, Layouts, Aufträge, Szenarien, Konfigurationsmaxima, vorgemerkte Aktionen und Routen. Dazu gehören die jeweiligen Tabellenmasken. |
| `candidates` | Aktionsart und Payload der angebotenen Aktionen sowie die Kandidatenmaske. |

Die Unter-Dictionaries beschreiben einzelne Felder. Ein gekürzter Ausschnitt lautet:

```json
{
  "context": {
    "time": "float",
    "current_object_id": {
      "value": {"id_from": "objects"},
      "allow_none": true
    }
  }
}
```

- `time: "float"` beschreibt ein Zahlenfeld, nicht einen gespeicherten Zeitpunkt.
- `id_from: "objects"` beschreibt einen Verweis auf eine Objekt-ID.
- `allow_none: true` erlaubt für dieses Feld den Wert `None`.
- Andere Felder beschreiben beispielsweise Kategorien, Listen mit `items`, ID-zu-Wert-Dictionaries mit `keys_from` oder ID-Sammlungen mit `members_from`.

**Damit sind die vorgesehenen Eingabefelder beschrieben, nicht die tatsächlichen Beobachtungen jedes Entscheidungsschritts.** Die aktuellen Zahlenarrays und ID-Zuordnungen entstehen erst während der Simulation im Encoder. Die numerische Umrechnung selbst wird vom Python-Code ausgeführt; der Text `"float"` enthält diesen Programmcode nicht.

###### 2. `baseline`: Wie wurden die Heuristikreferenzen bestimmt?

Dieses Dictionary dokumentiert die Standardheuristik-Läufe vor dem Netztraining.

| Eintrag | Bedeutung |
| --- | --- |
| `seeds` | Die zehn verwendeten Simulations-Seeds `31–40`. |
| `reference_values` | Die vier berechneten Zeitreferenzen. |
| `global_weights` | Bewertungsgewichte der Vorläufe. |
| `heuristic_weights` | Lokale Gewichte der dabei verwendeten Standardheuristik. |
| `metrics_by_seed` | Produktionskennzahlen je Seed, etwa Produktionsdauer, Verspätung, fertige Jobs und Ausschuss. |
| `elapsed_seconds` | Reale Gesamtlaufzeit dieser Vorläufe auf dem PC. |
| `run_statistics` | Je Lauf unter anderem Seed, tatsächlicher Simulationsendzeitpunkt, reale Laufzeit und Abschlussstatus. |
| `limit_calibration` | Berechnung der automatischen Simulationszeitgrenze. |
| `simulation_time_limit` | Ergebnis und Herkunft der verwendeten Zeitgrenze. |

In `limit_calibration` stehen unter anderem Methode, Einheit, Seeds, Anzahl der Läufe, Reservefaktor und beobachtete Endzeitpunkte. Für Example 5 ergab sich:

```text
Längster beobachteter Simulationslauf: 785 Stunden
Reservefaktor:                           2
Simulationszeitgrenze: ceil(785 × 2) = 1570 Stunden
```

`simulation_time_limit.mode="automatic"` kennzeichnet die automatische Bestimmung. Eine ausdrücklich angeforderte manuelle Grenze ist in diesem Lauf nicht gesetzt (`requested_max_simulation_time=null`).

**Dieses `baseline`-Dictionary beschreibt die Heuristikreferenzen. Es ist nicht die Lernbaseline `past-total-return`.** Einige Werte stehen zusätzlich in `artifact_context`, weil sie beim Laden der passenden Fabrik und Bewertung unmittelbar benötigt werden.

###### 3. `policy_kwargs`: Welche Größen hat das Netz?

| Eintrag | Wert | Bedeutung |
| --- | --- | --- |
| `embedding_dim` | `32` | Länge der vom Netz berechneten Merkmalsvektoren. |
| `hidden_dim` | `64` | Breite der versteckten Schicht im Scorer, der die Auswahlwerte der Kandidaten berechnet. Die Zeilenencoder verwenden dagegen `embedding_dim=32`. |

Hier stehen Größenangaben zum Netzaufbau, keine gelernten Gewichte.

###### 4. `hyperparameters`: Wie wurde gelernt?

| Eintrag | Gespeicherter Wert | Bedeutung |
| --- | --- | --- |
| `learning_rate` | `0.0001` | Lernrate für Adam. |
| `batch_size` | `64` | Gewünschte Eintragszahl je Lern-Minibatch. |
| `gamma` | `1` | Keine zeitliche Abwertung späterer Belohnungen. |
| `baseline_mode` | `past-total-return` | Mittelwert der Episodenreturns früherer Trainingsepisoden. Ein Episodenreturn ist hier die Summe aller Rewards dieser Episode. |
| `episodes_per_update` | `2` | Zwei neue Episoden vor einer Lernphase. Eine Lernphase kann mehrere Minibatches und Gewichtsupdates enthalten. |
| `buffer_type` | `growing` | Der Sammelpuffer vergrößert sich bei Bedarf. |
| `seed` | `201` | Startwert für Netzinitialisierung, Aktionsauswahl und Mischen der Lerndaten. |

Die Lernbaseline wird im [Trainingsablauf](#zusammenspiel-von-trainer-netz-und-rl-umgebung) erklärt. Sie verändert das Lernsignal, nicht die Produktionskosten.

###### 5. `reward_semantics`: Welche Bedeutung haben Reward und Kosten?

Dieses Dictionary enthält beschreibende Texte zu den verwendeten Formeln:

| Eintrag | Bedeutung |
| --- | --- |
| `base_terminal_reward` | Beschreibung der Basisendbelohnung. |
| `training_reward` | Während der Episode normalerweise `0`, am Ende `1 / (1 + training_cost)`. |
| `training_cost` | Globale Produktionskosten plus Zuschläge für unfertige Jobs, Zeitlimit und den gegebenenfalls gewichteten freiwilligen Warteanteil. |
| `total_cost` | Gemeinsame Vergleichskosten mit Wartegewicht `1`. |
| `episode_wait_penalty` | Bedeutung der protokollierten Differenz zwischen Basisreward und tatsächlichem Reward; kein zusätzlicher zweiter Abzug. |

**Die Texte dokumentieren die Berechnung. Die Berechnung selbst erfolgt im Python-Code.** Die vollständigen Formeln stehen bei [Belohnung und Episodenende](#reward-und-episodenende) und beim [Steuerungsvergleich](#auf-getrennten-test-seeds-vergleichen).

###### 6. `versions`: Welche Software wurde verwendet?

Die Datei nennt die beim Training verwendeten Versionen von PyTorch, Tianshou, Gymnasium und SpineML. Beim gespeicherten Example-5-Lauf sind das:

```text
torch     = 2.11.0+cu128
tianshou  = 2.0.1
gymnasium = 1.4.0
SpineML   = 0.1.0
```

Diese Angaben beschreiben den gespeicherten Lauf, nicht automatisch die aktuell installierten Pakete eines anderen Rechners.

###### 7. `runtime`: Auf welcher Hardware lief das Training?

| Eintrag | Gespeicherte Angabe |
| --- | --- |
| `requested_device` | Angefordertes Rechengerät: `cuda`. |
| `actual_device` | Tatsächlich verwendetes Rechengerät: `cuda`. |
| `cuda_available` | CUDA war verfügbar: `true`. |
| `gpu_name` | `NVIDIA RTX A1000`. |
| `torch_version` | Verwendete PyTorch-Version. |
| `torch_cuda_version` | CUDA-Version des verwendeten PyTorch: `12.8`. Nicht zwingend die Version eines separat installierten CUDA-Toolkits. |

Außerdem werden Gamma, Lernbaseline, Reward-Einstellungen und `reward_semantics` wiederholt. Dadurch bleibt nachvollziehbar, mit welchen Einstellungen das tatsächlich verwendete Rechengerät verbunden war. Die Angaben sind keine aktuelle Hardwareprüfung des Rechners, auf dem die Datei später geöffnet wird.

###### 8. `training_settings`: Welche Einstellungen gelten beim Fortsetzen?

Dieses Dictionary fasst die Einstellungen für die Wiederaufnahme zusammen:

- **Ziel und Parallelität:** `episodes=1000`, `workers=2`, `episodes_per_update=2`.
- **Simulations-Seeds:** `train_seeds=1–30`, `baseline_seeds=31–40`, `evaluation_seeds=91–100`.
- **Trainingszufall:** `seed=201`.
- **Lernverfahren:** Algorithmus, Lernrate, Minibatchgröße, Gamma und Lernbaseline wie oben beschrieben.
- **Umgebung:** `max_simulation_time=1570`, `device="cuda"`, `training_wait_weight=0`.
- **Sicherung:** `checkpoint_every=1` bedeutet eine Sicherung nach jeder vollständig gelernten Sammlung.
- **Entwicklungsprüfung:** `development_every=100` bedeutet eine Prüfung alle 100 Episoden.
- **Wartemaske:** `mask_wait=true` sperrt Warten bei gültigen Nicht-Wartealternativen.

Die Werte werden für das Fortsetzen übernommen. Sie sind keine Aufforderung, vor jedem Start manuell dieselben Parameter erneut einzugeben.

Neue Läufe speichern außerdem die verwendeten Netzgrößen (`embedding_dim`, `hidden_dim`), Entwicklungs-Seeds (`development_seeds`) und Reward-Zuschläge (`unfinished_job_weight`, `time_limit_penalty`). Die Zuschläge werden zusätzlich als `training_cost_parameters` im Manifest dokumentiert. Diese neuen Angaben sind nicht alle im älteren Example-5-Manifest enthalten; dessen oben beschriebene Werte bleiben unverändert.

**Ältere Wartefelder:** Im gespeicherten Manifest stehen außerdem `voluntary_wait_penalty=0`, `voluntary_wait_penalty_mode="constant"` und `voluntary_wait_penalty_cap=10`. Diese älteren Metadaten kommen in mehreren Gruppen vor. Der Abzugswert ist `0`; Modus und Obergrenze aktivieren deshalb keinen Warteabzug. Der aktuelle Loader entfernt diese alten Null-Einstellungen aus seiner Arbeitskopie, ohne das gespeicherte Manifest umzuschreiben.

###### 9. Weitere Einträge im Manifest

Nicht jeder Eintrag ist ein Dictionary. Die übrigen Angaben haben diese Bedeutung:

| Eintrag | Bedeutung |
| --- | --- |
| `algorithm`, `trainer`, `learning_rule` | Namen des Verfahrens und der verwendeten Trainingsklassen. |
| `policy_class` | Verwendete Actor-Klasse `MonteCarloPolicy`. |
| `checkpoint_file` | Verweis auf den Actor-Export `model.pt`. |
| `training_checkpoint_file` | Verweis auf den vollständigen Lernstand `training_checkpoint.pt`. |
| `train_seeds`, `evaluation_seeds` | Lern- und Test-Simulations-Seeds. Die Test-Seeds werden beim Start des Steuerungsvergleichs tatsächlich ausgeführt. |
| `development_seeds` bei neuen Läufen | Seeds der während des Trainings ausgeführten Zwischenprüfungen. |
| `workers`, `requested_workers` | Tatsächlich verwendete und angeforderte Workerzahl, hier jeweils `2`. |
| `requested_episodes` | Ursprüngliches Ziel von `1000` Trainingsepisoden. |
| `training_mode` | Lernen aus vollständigen neuen Episoden (`on_policy_complete_episodes`). |
| `return_estimation` | Hier `undiscounted`, passend zu Gamma `1`. |
| `reward_mode`, `training_wait_weight` | Kostenreward am Episodenende und Wartegewicht `0`. |
| `training_limit_semantics` | Beschreibung der Reward-Behandlung bei einem Zeitlimit. |
| `training_state_version` | Version des Trainingssicherungsformats, nicht die Version der Beobachtungskodierung. |
| `training_run_id` | Eindeutige Kennung dieses Trainingslaufs. |

##### 2. `model.pt`: Das Netz für die Aktionsauswahl

Diese binäre PyTorch-Datei enthält das gespeicherte Actor-Netz. Sie ist keine lesbare JSON-Datei.

| Inhalt | Bedeutung |
| --- | --- |
| `policy_state` | Gelernte Gewichte und Biaswerte der Teilnetze. |
| `embedding_dim`, `hidden_dim` | Größen des Netzaufbaus. |
| `observation_space` | Beschreibung der Eingabegruppen mit Formen und Datentypen. |
| `network_schema` | Zuordnung von Tabellenmasken und ID-Verbindungen zu den Zahlenspalten. |
| `action_count` | Vorbereitete Anzahl der Kandidatenplätze. |
| `wait_columns`, `mask_wait_columns` | Spalteninformationen für Warteaktionen und die gespeicherte Wartemaske. |
| `gamma`, `baseline_mode` | Zugehörige Einstellungen der Return- und Lernbaseline-Berechnung. |

Beim Laden werden Netzaufbau und Gewichte wiederhergestellt. Danach kann der Actor neue kodierte Beobachtungen verarbeiten und Kandidaten bewerten. **Es wird dabei nicht neu trainiert.**

Die Datei wird am Ende oder bei einer abgefangenen Unterbrechung exportiert; während des Trainings kann sie noch fehlen. Für die reine Aktionsauswahl darf eine inhaltlich identische Fabrikdatei auch an einem anderen Ort liegen. Fabrik, Eingabeschema und passende Netzgrößen werden weiterhin geprüft.

**`model.pt` enthält weder den vollständigen Adam-Zustand noch sämtliche früheren Netzeingaben. Zum Fortsetzen des Trainings reicht diese Datei allein nicht aus.**

##### 3. `training_checkpoint.pt`: Der vollständige Lernstand zum Fortsetzen

Ein **Checkpoint** ist ein gespeicherter Trainingsstand. Diese Datei enthält mehr als der Actor-Export:

| Inhalt | Bedeutung |
| --- | --- |
| `policy_state` und Netzbeschreibung | Gewichte, Biaswerte und Aufbau des Actors. |
| `optimizer_state` | Adams bisherige Rechenwerte und Updatezähler. |
| Lernparameter | Unter anderem Lernrate, Minibatchgröße, Gamma und Episoden je Lernphase. |
| `baseline_state` | Stand der Lernbaseline: bisherige Episodenzahl, Summe ihrer Returns und Mittelwert. |
| `last_learning_signal` | Kennzahlen des zuletzt protokollierten Lernsignals. |
| `statistics` | Episoden, Sammlungen, Entscheidungen, Gewichtsupdates und Episodenfortschritt je Worker. |
| `random_state` | Zustände der verwendeten Zufallsgeneratoren. |
| `training_run_id`, `training_signature` | Zuordnung und Prüfung des gespeicherten Trainingslaufs. |

Standardmäßig wird der Checkpoint nach jeder vollständig gelernten Sammlung erneuert. Die neue Datei ersetzt die alte erst, wenn sie vollständig geschrieben wurde.

**Gespeichert wird eine sichere Grenze zwischen Lernphasen, keine halb ausgeführte Fabriksimulation.** Noch nicht fertig gelernte Sammlungen werden nach einer Unterbrechung neu gesammelt. Alte On-Policy-Puffereinträge oder laufende Salabim-Threads sind nicht Teil dieser Sicherung.

##### 4. `training_report.json`: Ergebnis des Trainingsaufrufs

Diese lesbare Datei beantwortet die Frage, ob der Trainingsaufruf abgeschlossen wurde und welche Zahlen dabei erfasst wurden. Sie enthält keine Netzgewichte. Die Weboberfläche verwendet den Bericht auch, um einen fertigen Netzstand zu erkennen.

Ein echter gekürzter Ausschnitt des Example-5-Berichts lautet:

```json
{
  "status": "finished",
  "requested_episodes": 1000,
  "episodes": 1000,
  "completed_episodes": 1000,
  "limit_episodes": 0,
  "actual_timesteps": 416502,
  "gradient_updates": 6246,
  "collections_completed": 500
}
```

| Eintrag oder Gruppe | Bedeutung |
| --- | --- |
| `status` | Abschlussstatus des Aufrufs, hier erfolgreich beendet. |
| `requested_episodes`, `episodes` | Ziel und tatsächlich gelernte Episodenzahl. |
| `completed_episodes`, `limit_episodes`, `success_rate` | Regulär beendete und am Zeitlimit abgebrochene Trainingsepisoden sowie deren Abschlussquote. |
| `actual_timesteps` | Zahl der erfassten Entscheidungsschritte. |
| `collections_completed`, `gradient_updates` | Vollständig gelernte Sammlungen und ausgeführte Gewichtsupdates. |
| `last_loss` | Mittelwert der gemeldeten Minibatch-Losswerte der letzten Lernphase. |
| `mean_completed_global_cost` | Mittlere globale Produktionskosten der regulär beendeten Trainingsepisoden. |
| `mean_total_cost` | Mittlere Gesamtkosten der protokollierten Trainingsepisoden, einschließlich möglicher Zeitlimit-Zuschläge. |
| `baseline_state` | Stand der Lernbaseline mit `episode_count`, `return_sum` und `value`. |
| `last_learning_signal` | Zuletzt verwendete Baseline und Statistiken von Returns und Lerngewichten. |
| `runtime`, Reward-Einstellungen | Hardware- und Verfahrensangaben wie im Manifest. |
| `worker_pids` | Prozess-IDs der beteiligten Worker. |
| `resumed`, `timing_scope` | Ob der Lauf fortgesetzt wurde und für welchen Aufruf die Laufzeiten gelten. |
| `baseline_elapsed_seconds`, `training_elapsed_seconds`, `total_elapsed_seconds` | Reale Laufzeiten der Vorläufe, des Trainings und des gesamten Aufrufs. |

**Eine Abschlussquote von `1` bedeutet nicht, dass alle Produkte intakt waren.** Auch Jobs mit Ausschuss oder Herabstufung können ihren Ablauf regulär beendet haben.

Die Kostenmittelwerte dieses Berichts stammen aus Trainingsepisoden mit sich verändernden Netzgewichten. Sie sind **kein abschließender Test des fertigen Actors**. Dafür sind die getrennten Entwicklungs- und Vergleichsberichte vorgesehen.

##### 5. `episodes.jsonl`: Eine Protokollzeile je Trainingsepisode

Bei **JSONL** enthält jede Zeile ein eigenes JSON-Objekt. Die Datei protokolliert abgeschlossene Episoden, nicht jede einzelne Beobachtung und Aktion.

Ein echter gekürzter Ausschnitt der ersten Example-5-Episode lautet:

```json
{"episode": 1, "worker": 1, "seed": 2, "status": "completed", "completed_jobs": 24, "unfinished_jobs": 0, "simulation_end_time": 863.0, "elapsed_seconds": 90.2343022999994, "decisions": 448}
```

| Eintrag oder Gruppe | Bedeutung |
| --- | --- |
| `episode`, `worker`, `seed` | Episodennummer, Workernummer und Simulations-Seed. |
| `status`, `reason`, `cost_complete` | Abschlussart, Grund und Kennzeichnung eines regulär abgeschlossenen Laufs. |
| `completed_jobs`, `unfinished_jobs` | Fertige und noch offene Jobs. |
| `simulation_end_time` | Tatsächlicher Simulationsendzeitpunkt in Fabrikstunden, hier `863`. |
| `elapsed_seconds` | Reale Episodenlaufzeit auf dem PC, hier rund `90,23` Sekunden. |
| `decisions` | Erfasste Entscheidungen, hier `448`. |
| `metrics` | Produktionskennzahlen, etwa Dauer, Verspätung, Transportzeit, intakte Jobs, Nacharbeit und Ausschuss. |
| `global_cost`, `training_cost`, `total_cost` | Unterschiedliche Kostenangaben mit der zuvor erklärten Bedeutung. |
| `base_terminal_reward`, `training_return` | Basisendbelohnung und Summe der tatsächlich erhaltenen Rewards dieser Episode. |
| `voluntary_wait_count` | Freiwillige Wartewahlen trotz Nicht-Wartealternative. |

Die vollständige erste Zeile enthält unter anderem **17 intakte Jobs, sieben Ausschussjobs und einen Job mit Nacharbeit**. Nacharbeit ist ein zusätzliches Merkmal und keine vierte, getrennte Endqualitätsklasse.

In diesem älteren gespeicherten Protokoll stehen außerdem `wait_penalty_units` und `wait_penalty` mit Wert `0`. Sie dokumentieren keinen aktiven direkten Warteabzug.

##### 6. `collections.jsonl`: Eine Protokollzeile je gelernter Sammlung

Eine Sammlung besteht aus den neu erfassten Episoden vor einer Lernphase. Beim gespeicherten Example-5-Lauf sind das normalerweise zwei Episoden. Eine Lernphase verarbeitet deren Entscheidungseinträge in mehreren Minibatches.

Ein echter gekürzter Ausschnitt der ersten Sammlung lautet:

```json
{"collection": 1, "episodes": 2, "adam_steps": 14, "gradient_updates": 14, "checkpoint": "training_checkpoint.pt", "archive": null}
```

| Eintrag oder Gruppe | Bedeutung |
| --- | --- |
| `collection` | Nummer der vollständig gelernten Sammlung. |
| `episodes` | Gesamtzahl gelernter Episoden bis zu dieser Stelle, nicht nur die Episoden dieser einen Sammlung. |
| `loss` | Mittelwert der gemeldeten Minibatch-Losswerte dieser Lernphase. |
| `adam_steps` | Gewichtsupdates innerhalb dieser Sammlung, hier `14`. |
| `gradient_updates` | Gesamtzahl der Gewichtsupdates bis zu dieser Stelle, hier ebenfalls `14`. |
| `elapsed_seconds` | Reale Dauer des protokollierten Sammel-/Lernabschnitts. |
| `checkpoint` | Name der zugehörigen vollständigen Trainingssicherung. |
| `archive` | Zusätzlicher Zwischenstand an einer Prüfgrenze; `null` bedeutet, dass hier kein solcher Zwischenstand vorgesehen ist. |
| `learning_signal` | Verwendete Baseline sowie Statistiken der Returns und Lerngewichte. |
| `baseline_after` | Stand der Lernbaseline nach Aufnahme dieser Sammlung. |

**`learning_signal` beschreibt die Entscheidungseinträge der Sammlung:**

- `baseline_used`: während dieser Sammlung verwendeter Vergleichswert.
- `transitions`: Anzahl der Entscheidungseinträge.
- `raw_return_mean`, `raw_return_min`, `raw_return_max`, `raw_return_std`: Mittelwert, Minimum, Maximum und Streuung der Returns über diese Einträge.
- `advantage_mean`, `advantage_std`, `advantage_min`, `advantage_max`: dieselben Kennzahlen für die Lerngewichte `Return − Lernbaseline`.
- `positive`, `negative`, `zero`: Anzahl der Einträge mit positivem, negativem oder null Lerngewicht.

**`baseline_after` beschreibt dagegen abgeschlossene Episoden:** `episode_count` zählt die Episoden, `return_sum` addiert ihre Episodenreturns und `value` ist deren Mittelwert. Längere Episoden zählen für diesen Mittelwert nicht häufiger als kürzere.

Die erste Sammlung enthielt `945` Entscheidungseinträge und verwendete zunächst Baseline `0`. Nach den zwei Episoden betrug die neue Lernbaseline rund `0,05965`. Ein Return-Mittel über Entscheidungseinträge und ein Mittel über Episoden sind unterschiedliche Größen.

**Warum bleiben alle sechs Dateien erhalten?** `manifest.json` und `model.pt` werden zur Anwendung des Netzes verwendet. Der vollständige Checkpoint ermöglicht die Wiederaufnahme, der Trainingsbericht bestätigt den Abschluss für die Weboberfläche. Beim Fortsetzen eines Webtrainings werden zusätzlich die beiden JSONL-Protokolle auf Vollständigkeit geprüft. Sie sind deshalb nicht bloß entbehrliche Textkopien.

##### Zusätzliche Fortschritts- und Prüfdateien

- **`checkpoint_progress.json`:** Neue Läufe speichern hier gesicherte Episoden, Sammlungen und Gewichtsupdates sowie die Zuordnung zum Checkpoint. Diese kleine Datei dient der Fortschrittsanzeige und ersetzt nicht `training_checkpoint.pt`.
- **`checkpoint_<Episodenstand>.pt`:** Eingefrorener Netzstand für eine Entwicklungsprüfung. Während dieser Prüfung lernt das Netz nicht weiter.
- **`development_<Episodenstand>_deterministic.json` und `development_<Episodenstand>_stochastic.json`:** Ergebnisse tatsächlich ausgeführter Salabim-Prüfläufe auf den Entwicklungs-Seeds. Die deterministischen Berichte liefern die Entwicklungskurven und die Tabelle in der Weboberfläche. Diese Berichte sind keine Endtests auf den zurückgehaltenen Test-Seeds.

**Nur eigene oder vertrauenswürdige Netzdateien laden.** Die Worker-Umgebungen werden beim Verlassen der Lernmethode auch im Fehlerfall geschlossen.

<a id="technische-nutzung-ohne-weboberfläche"></a>

#### Optionale Nutzung ohne Weboberfläche

Die folgenden Aufrufe sind technische Ergänzungen. Für Optimierung, Training, Vergleich und Browseransicht im normalen Betrieb genügt die Weboberfläche.

<a id="interne-trainingsparameter"></a>

##### Interne Trainingsbefehle und Parameter für eigene Versuche

**Für den normalen Betrieb reicht die Weboberfläche.** Die folgenden Befehle sind für eigene Versuche gedacht. Ihre Standardwerte sind nicht dieselben wie beim Webtraining.

Beispiel: einen neuen Lauf mit 100 Episoden, Kostenreward und Entwicklungsprüfung starten:

```console
.\.venv-reinforce\Scripts\python.exe sources/apps/_internal/training/train_monte_carlo.py --algorithm monte-carlo --output trained_models/monte-carlo/mein_versuch --episodes 100 --workers 4 --episodes-per-update 4 --training-wait-weight 0 --development-every 100 --device cuda
```

- **Fabrik:** Ohne `--model` wird `example_5.py` verwendet.
- **Ausgabeordner:** Er muss neu oder leer sein. Vorhandene Modelle werden nicht überschrieben.
- **Hilfe:** `--help` zeigt die vollständigen Optionen, ohne eine Simulation zu starten.

Die wichtigsten Einstellungen:

| Option | Standard im internen Trainingsbefehl | Bedeutung |
| --- | --- | --- |
| `--episodes` | `100` | Trainingsepisoden insgesamt, nicht pro Worker. Auch Zeitlimit-Episoden zählen. |
| `--workers` | höchstens `4`, begrenzt durch die CPU-Anzahl | Angeforderte parallele Simulationsprozesse. |
| `--episodes-per-update` | kleinere Zahl aus Workern und Episodenziel | Neue Episoden je Lernphase, insgesamt über alle Worker. Erst werden diese Episoden gesammelt, danach ihre Entscheidungen in Minibatches gelernt. Nur die letzte Phase kann kürzer sein. |
| `--batch-size` | `64` | Gewünschte Zahl gespeicherter Entscheidungen je Lern-Minibatch und Gewichtsupdate, nicht die Zahl der Episoden. Ein zusammengeführter Rest kann zu einer anderen tatsächlichen Größe führen. |
| `--learning-rate` | `0.0001` | Schrittgröße für die Gewichtsänderungen durch Adam. |
| `--gamma` | `1.0` | Bei `1` werden spätere Belohnungen nicht abgewertet. |
| `--baseline-mode` | `none` | Keine Lernbaseline. `past-episode-mean` benötigt Gamma `1`; `past-total-return` unterstützt auch kleinere Gamma-Werte. |
| `--embedding-dim`, `--hidden-dim` | `32`, `64` | Größe der gelernten Zeilenmerkmale und des Bewertungsnetzes. |
| `--unfinished-job-weight`, `--time-limit-penalty` | `20`, `30` | Zuschläge für den Trainingsreward, nicht die optimierten Heuristikgewichte. |
| `--training-wait-weight` | nicht gesetzt | Im Beispiel aktiviert `0` den Kostenreward mit den Zuschlägen, ohne einen direkten Zuschlag für die Wartequote. |
| `--mask-wait` | aus | Mit diesem Schalter wird Warten bei gültigen Nicht-Wartealternativen gesperrt. |
| `--seed` | `0` | Startwert des Trainingszufalls, kein Simulations-Seed. |
| `--train-seeds` | `1–10` | Simulations-Seeds für die Lernerfahrungen. |
| `--baseline-seeds` | `31–40` | Heuristikläufe für Zeitreferenzen und Zeitgrenze. |
| `--development-seeds` | `41, 42` | Seeds für Zwischenprüfungen, getrennt von den anderen Gruppen. Sie allein starten noch keine Prüfungen. |
| `--development-every` | nicht gesetzt | Aktiviert Lernprotokolle und Entwicklungsprüfungen. Bei `100` wird nach jeder 100-Episoden-Marke an der ersten vollständig gelernten Phasengrenze geprüft, zusätzlich am Trainingsende. Ohne diesen Parameter finden im internen Trainingsbefehl keine Entwicklungsprüfungen statt. |
| `--evaluation-seeds` | `101–105` aus `TEST_SEEDS` der Webanwendung | Beim Training für den späteren Endvergleich gespeichert. Ausgeführt werden sie erst durch den Evaluator oder den Start des Webvergleichs. |
| `--max-simulation-time` | automatisch | Höchstens erlaubte simulierte Fabrikzeit je Episode, nicht reale PC-Sekunden. Ein manuell gesetzter positiver Wert ersetzt die automatisch bestimmte Zeitgrenze; die festen Zeitreferenzen für die Kostenberechnung bleiben davon unberührt. |
| `--limit-safety-factor` | `2.0` | Faktor für die automatische Simulationszeitgrenze. Bei `2` erhält die RL-Steuerung das Doppelte der simulierten Endzeit des längsten vollständig beendeten Heuristik-Referenzlaufs, auf volle Stunden aufgerundet. |
| `--device` | `cuda` | Netzberechnungen auf der NVIDIA-GPU. |
| `--checkpoint-every` | `1` | Anzahl vollständig gelernter Phasen zwischen regulären Trainingssicherungen. `1` sichert nach jeder Phase, `5` nach jeder fünften; gezählt werden weder einzelne Episoden noch Minibatches. Zusätzliche Sicherungen bei Start, Entwicklungsprüfungen und Trainingsende bleiben möglich. |

Die tatsächliche Workerzahl ist höchstens `min(workers, episodes, episodes_per_update)`. Im Beispiel laufen daher höchstens vier Simulationen parallel. Ohne `--development-every` führt der interne Trainingsbefehl keine Entwicklungsprüfungen aus; der Webstarter setzt dieses Intervall dagegen ausdrücklich.

**Viele Worker und lange Episoden benötigen viel CPU-RAM.** Vor einem langen Lauf freien Speicher, Kühlung und Standby-Einstellungen prüfen. Die Erklärung von Minibatches, Gamma und Lernbaseline steht im [Trainingsablauf](#zusammenspiel-von-trainer-netz-und-rl-umgebung).

##### Training im Terminal fortsetzen

Für einen direkt gestarteten internen Trainingslauf wird `--resume` verwendet. Der Beispielpfad ist durch den tatsächlichen Modellordner zu ersetzen:

```console
.\.venv-reinforce\Scripts\python.exe sources/apps/_internal/training/train_monte_carlo.py --resume trained_models/monte-carlo/mein_lauf --model sources/simulationexamples/example_5.py
```

Der Befehl lädt den vollständigen Lernstand und behält das gespeicherte Episodenziel sowie die Referenzen bei. Das Zahlenbeispiel und der normale Webablauf stehen unter [Training fortsetzen oder neu starten](#training-fortsetzen-oder-neu-starten).

**Dabei gelten diese Bedingungen:**

- **Gleiche Fabrik:** Der Inhalt der Fabrikdatei muss zur gespeicherten Prüfsumme passen. Ein anderer lokaler Pfad kann mit `--model` angegeben werden; das gespeicherte Manifest wird dafür nicht verändert.
- **Gleiche Anzahl sichtbarer CUDA-GPUs:** Diese Anzahl wird beim Laden geprüft. Ein anderer Rechner garantiert trotzdem keinen identischen Trainingsverlauf.
- **Nur ein Trainer je Laufordner:** Eine Betriebssystem-Sperre verhindert gleichzeitiges Schreiben. Das Manifest nicht verändern, um Prüfungen zu umgehen.
- **Vollständiger Checkpoint:** Ältere Läufe ohne diese Sicherung können nicht zuverlässig fortgesetzt werden.
- **Bei Webtrainings: unveränderter Webauftrag.** Die Oberfläche prüft Fabrik und Quellcode gegen den gespeicherten Startplan. Abweichungen werden als Fehler gemeldet, statt unbemerkt mit einem anderen Programmstand weiterzulernen. Diese zusätzliche Webauftragsprüfung betrifft keine ausschließlich im Terminal gestarteten Trainings.

Im direkt gestarteten internen Trainer bewirkt `Strg+C` den Rückgriff auf den letzten vollständig gesicherten Lernstand und versucht, diesen auch als `model.pt` zu exportieren. Für die Wiederaufnahme zählt `training_checkpoint.pt`.

Der neue Trainingsbericht ersetzt den alten Bericht. Seine Laufzeit gilt nur für den neuen Aufruf (`timing_scope=current_invocation`). Die Webauftragsanzeige führt dagegen die reale Laufzeit der bisherigen Aufrufe zusammen.

**Webläufe über die Oberfläche fortsetzen:** Dabei wird auch der Status des Webauftrags aktualisiert. Ein direkt eingegebener interner CLI-Befehl aktualisiert diesen Auftragsstatus nicht automatisch.

##### Optional: den Vergleich im Terminal starten

Dieser interne Befehl lädt das gespeicherte Netz und vergleicht es standardmäßig deterministisch mit Zufallssteuerung und Standardheuristik. Er startet kein Training. Der Beispielpfad ist durch den tatsächlichen Trainingsordner zu ersetzen:

```console
.\.venv-reinforce\Scripts\python.exe sources/apps/_internal/comparison/evaluate_trained_policy.py --run-dir trained_models/monte-carlo/mein_lauf --model sources/simulationexamples/example_5.py --output rl_runs/comparison/mein_vergleich.json
```

Benötigt werden `model.pt` und `manifest.json`. Für die Netzauswahl wird CUDA verwendet. Die gespeicherte Einstellung der Wartemaske wird übernommen.

| Option | Bedeutung |
| --- | --- |
| `--optimized-weights gewichte.json` | Zusätzlich die Heuristik mit diesen optimierten Gewichten vergleichen. |
| `--stochastic` oder `--explore` | Netzaktionen aus den Auswahlwahrscheinlichkeiten ziehen, statt den höchsten Wert zu wählen. |
| `--stochastic --policy-seeds 501 502 503` | Jeden Simulations-Seed mit drei Zufallsfolgen für die Netzauswahl prüfen. |
| `--seeds ...` | Andere Test-Simulations-Seeds angeben. Nicht die Lern-, Referenz-, Such- oder Entwicklungs-Seeds verwenden. |
| `--mask-wait` | Warten bei Nicht-Wartealternativen zusätzlich sperren. Bei einer bereits gespeicherten Wartemaske ist das nicht nötig. |
| `--skip-comparisons` | Nur das Netz prüfen, ohne die anderen Steuerungen. |
| `--output datei.json` | Speicherort des Berichts festlegen. **Eine vorhandene JSON-Datei wird überschrieben.** |

Für jede neue Auswertung einen neuen Berichtspfad wählen. Im JSON-Bericht heißt ein ungültiger Mittelwert `null`. Es gelten dieselben Vollständigkeitsregeln wie im Webvergleich.

**Beispiel für stochastische Prüfungen:**

```text
5 Simulations-Seeds × 3 Policy-Seeds = 15 Netzläufe
Zufallssteuerung und Standardheuristik: jeweils 5 Läufe
```

Zuerst werden die drei Netzläufe je Simulations-Seed gemittelt. Danach zählen die fünf Simulations-Seeds gleich viel. Es sind also fünf Fabrikfälle mit je drei Netzwiederholungen, nicht 15 unterschiedliche Fabrikfälle.

Ohne `--policy-seeds` verwendet der Evaluator denselben Zahlenwert für Simulations- und Policy-Seed. Es bleiben trotzdem zwei getrennte Zufallsgeneratoren; siehe [Seeds](#kalibrierung-und-seeds).

##### Trainiertes Netz im normalen Runner einsetzen

Ein fertiges Netz kann auch direkt eine Simulation steuern, ohne die Weboberfläche. **Dabei wird das gespeicherte Netz verwendet, nicht neu trainiert.**

`TrainedCandidatePolicy` verbindet das Netz mit der normalen Steuerungsschnittstelle. Die Bridge fragt es über `make_decision()` nach Aktionen. `predict()` liefert dabei einen Kandidatenindex, keinen vorhergesagten Fabrikzustand.

**Beispiel mit dem mitgelieferten Netz für Example 5:**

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

Das Beispiel macht Folgendes:

1. **Netz laden:** Der Ordner enthält die gespeicherten Gewichte und Begleitdateien.
2. **Fabrik laden:** `policy.model_path` verweist auf die geprüfte Fabrikdatei.
3. **Zeitgrenze übernehmen:** `till` verwendet die für das Netz gespeicherte Simulationszeitgrenze.
4. **Simulation starten:** `seed=83` bestimmt den Zufall der Fabrik. Das Netz wählt wegen `deterministic=True` jeweils den erlaubten Kandidaten mit dem höchsten Logit.

Für eine stochastische Netzauswahl werden `deterministic=False` und beispielsweise `seed=501` an `TrainedCandidatePolicy` übergeben. Dieser Policy-Seed steuert die Netzauswahl, nicht den Fabrikzufall.

Für einen Prozesspool gibt es `TrainedPolicyFactory`. Sie erstellt je Lauf eine eigene Policy, ohne ein neues Training zu starten. CUDA wird auch hier benötigt. Endet ein Lauf mit unfertigen Jobs, ist das kein vollständiger Fabrikabschluss.

<a id="mitgelieferte-modelle"></a>
<a id="mitgelieferte-modelle-und-entwicklungsstände"></a>

### 6. Ergebnisse und Grenzen

#### Welches Netz ist vorhanden?

Für Example 5 wird das Netz [`mc_masked_baseline_1000`](trained_models/monte-carlo/mc_masked_baseline_1000) mitgeliefert. Sein [Trainingsbericht](trained_models/monte-carlo/mc_masked_baseline_1000/training_report.json) enthält:

- **1.000 regulär beendete Trainingsepisoden**;
- **keine Zeitlimit-Episoden**;
- **500 gelernte Sammlungen**;
- **6.246 Gewichtsupdates**.

Die zugehörigen Einstellungen stehen im [Manifest](trained_models/monte-carlo/mc_masked_baseline_1000/manifest.json).

#### Was zeigen die Entwicklungsprüfungen?

Die Entwicklungs-Seeds **41 und 42** wurden bereits an Zwischenständen während des Trainings geprüft. Die folgende Tabelle zeigt die Prüfung am Stand nach **1.000 gelernten Episoden**. Beide Auswahlmodi beendeten dabei auf jedem Seed **24 von 24 Jobs**:

| Netzauswahl | Mittlere Gesamtkosten über die beiden Seeds |
| --- | ---: |
| Deterministisch | `10,637` |
| Stochastisch mit Policy-Seed `501` | `11,265` |

Die Einzelwerte stehen in den Berichten mit [deterministischer Auswahl](trained_models/monte-carlo/mc_masked_baseline_1000/development_1000_deterministic.json) und [stochastischer Auswahl](trained_models/monte-carlo/mc_masked_baseline_1000/development_1000_stochastic.json).

Im Modellordner liegen außerdem die Entwicklungsberichte der früheren Zwischenstände. Die Oberfläche stellt deren deterministische Ergebnisse nach Auswahl des Trainings per Häkchen unter **„4 · Trainingsergebnisse“** dar. Die Ergebnisse des abschließenden Testvergleichs erscheinen dagegen im Bereich **„Steuerungsvergleich“**, nachdem dieser ausdrücklich gestartet wurde.

**Diese Ergebnisse stammen aus Entwicklungsprüfungen, nicht aus dem abschließenden Vergleich auf den Test-Seeds.** Außerdem war die Wartemaske aktiv. Die Werte zeigen deshalb die Leistung von Netz und Maske gemeinsam. „24 Jobs beendet“ bedeutet nicht, dass alle Produkte intakt waren; Ausschuss und Herabstufungen werden in den Produktionskosten berücksichtigt.

#### Was lässt sich daraus noch nicht behaupten?

1. **Ein Netz für jede Fabrik:** Das Werkzeug kann verschiedene unterstützte Fabriken verwenden. Ein trainiertes Netz ist aber an seine Fabrik und Kodierung gebunden. Das Example-5-Netz wird nicht einfach für Example 1 oder 2 übernommen.
2. **Vollständige Kenntnis der Fabrik:** Der Actor erhält die von der Bridge bereitgestellten Daten, nicht alle internen Salabim-Werte. Zukünftige Zufallsergebnisse und nicht beobachtete Restdauern kennt er nicht.
3. **Verlustfreie Zahlenkodierung:** Skalierung und begrenzte `float32`-Genauigkeit können kleine Unterschiede verkleinern.
4. **Garantie gegen jede Blockade:** Die Kapazitätsprüfungen und Reservierungen sichern die untersuchten Fälle ab, beweisen aber nicht, dass jede mögliche Blockade ausgeschlossen ist.
5. **Überlegenheit durch mehr Training:** Mehr Episoden garantieren keine bessere Steuerung. Dafür brauchen wir den vollständigen [Steuerungsvergleich](#auf-getrennten-test-seeds-vergleichen) auf getrennten Testfällen.
