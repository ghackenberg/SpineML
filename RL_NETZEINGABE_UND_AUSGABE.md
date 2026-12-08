# Netzeingabe und Netzausgabe der Monte-Carlo-Policy

## 1. Netzeingabe

Das Actor-Netz erhält ein `observation`-Dictionary mit drei Eingabegruppen:
`context`, `entities` und `candidates`.

Nach `encode()` enthalten diese Gruppen Zahlenarrays:

```text
observation
├── context                    ← Zeit, aktuelles Objekt, Auslöser
│
├── entities
│   ├── objects                ← Zustände der Jobs, Roboter und Maschinen
│   ├── objects_mask
│   ├── stores                 ← Pufferzustände
│   ├── stores_mask
│   ├── products               ← Produktkonfiguration
│   ├── products_mask
│   ├── operations             ← Operationskonfiguration
│   ├── operations_mask
│   ├── machines               ← Maschinenkonfiguration
│   ├── machines_mask
│   ├── tools                  ← Werkzeugkonfiguration
│   ├── tools_mask
│   ├── corridors
│   ├── corridors_mask
│   ├── layouts
│   ├── layouts_mask
│   ├── orders
│   ├── orders_mask
│   ├── scenarios
│   ├── scenarios_mask
│   ├── configuration_maxima
│   ├── configuration_maxima_mask
│   ├── selected_actions       ← Bisherige Auswahl im selben Snapshot
│   ├── selected_actions_mask
│   ├── routes                 ← Mögliche verbleibende Bearbeitungswege
│   └── routes_mask
│
└── candidates
    ├── features               ← Eine Zahlenzeile pro Kandidatenplatz
    └── mask                   ← Welche Kandidatenplätze sind belegt?
```

Die Eingabe enthält die ganze beschriebene Fabriksituation. Die aktuellen
Kandidaten betreffen aber ein einzelnes wartendes Objekt.

Beispiel: Für einen leeren Roboter wird entschieden. `context` verweist auf
diesen Roboter. Dass er leer ist, steht in seiner Zeile unter `entities.objects`.
Die aufnehmbaren Jobs und eine Warteaktion stehen unter `candidates`.

### Masken

Eine Maske enthält einen Eintrag pro vorbereiteter Zeile:

- `1`: Die Zeile ist belegt.
- `0`: Die Zeile ist ein leerer Auffüllplatz.

Die Kandidatenmaske könnte beispielsweise so aussehen:

```python
# Beispiel mit sechs vorbereiteten Plätzen und vier angebotenen Kandidaten:
mask = [1, 1, 1, 1, 0, 0]
```

Nur die vier Kandidaten mit `1` sind auswählbar. Die Länge der Kandidatenmaske
bleibt `max_actions`; die Anzahl ihrer Einsen ändert sich mit den angebotenen
Kandidaten.

### Bereits ausgewählte Aktionen

`selected_actions` ist keine vierte Eingabegruppe. Die Tabelle liegt innerhalb
von `entities` und enthält die bereits für andere Objekte gewählten Aktionen
im selben Snapshot. Sie ist keine Historie aller Entscheidungen einer Episode.

Die Policy bearbeitet wartende Objekte nacheinander. Nach einer Auswahl wird
die gewählte Aktion ergänzt und bei der nächsten Entscheidung mit übergeben.
Auch automatisch übernommene Einzelkandidaten können darin stehen.

## 2. Direkte Netzausgabe

Das Actor-Netz liefert einen Logit pro Kandidatenplatz. Ein Logit ist ein roher
Auswahlwert, noch keine Wahrscheinlichkeit und keine geschätzte Belohnung.

Beispiel mit erfundenen Ausgabewerten:

```text
Logits
├── Kandidat 0:  0.2   → Job 1 aufnehmen
├── Kandidat 1:  1.4   → Job 2 aufnehmen
├── Kandidat 2: -0.3   → Job 3 aufnehmen
├── Kandidat 3: -0.1   → Warten
└── Leere Plätze: −∞  → Nicht auswählbar
```

Die leeren Plätze erhalten anhand der Kandidatenmaske den Wert `−∞`. Dadurch
werden sie bei der anschließenden Aktionsauswahl ausgeschlossen.

## 3. Anschließende Aktionsauswahl

```text
Logits des Actor-Netzes
   ↓
Kandidatenindex auswählen
   ↓
Zum Beispiel Index 1
   ↓
RLSimulationPolicy übernimmt „Job 2 aufnehmen“
   ↓
Die Aktion wird zu selected_actions hinzugefügt
   ↓
Die übrigen wartenden Objekte dieses Snapshots werden bearbeitet
   ↓
Die Policy gibt die gesammelten Aktionen an die Bridge zurück
   ↓
Die Bridge übergibt die Aktionen an die Simulationskomponenten
```

Beim Training werden die Logits in Auswahlwahrscheinlichkeiten umgerechnet.
Eine Aktion wird gemäß diesen Wahrscheinlichkeiten gezogen; es wird nicht
automatisch immer der höchste Logit gewählt.

Bei deterministischer Vorhersage wird dagegen der höchste Logit gewählt.
Im Beispiel ist das Index `1`, also „Job 2 aufnehmen“.

Die Unterscheidung ist deshalb:

- Direkte Actor-Netzausgabe: ein Logit pro Kandidatenplatz.
- Ergebnis der Aktionsauswahl: ein Kandidatenindex.
- Rückgabe der Simulationspolicy an die Bridge: die gesammelten vollständigen Aktionen.

## 4. Konkrete Spalten in Example 5

Die folgenden Größen wurden direkt aus dem aktuellen lokalen Encoder für
`example-5.py` ausgelesen. Für eine andere Fabrikkonfiguration können sich
Kapazitäten und Spaltenanzahlen ändern.

Die **vollständigen Spaltennamen ohne Auslassungen** stehen im
[Spaltenanhang zu Example 5](RL_NETZEINGABE_SPALTEN_EXAMPLE5.md).

### Spaltennamen sind noch keine Zustandswerte

`self.field_names` ist ein Dictionary mit Listen von Spaltennamen. Es enthält
nur die Kopfzeilen, noch keine Zahlenzeilen der Fabrik.

Beispielsweise bezeichnet `mount_time.value` einen Zahlenplatz. Der tatsächliche
kodierte Wert dieses Platzes steht später in `observation["entities"]["tools"]`.

### 4.1 Kontext: 55 Zahlenplätze

`context` ist ein eindimensionaler Zahlenvektor für die aktuelle Entscheidung.
Er verweist auf das aktuelle Objekt. Ob beispielsweise ein Roboter leer ist,
steht dagegen in dessen Zeile unter `entities.objects`.

Die Spalten heißen:

```text
present
known
time.present
time.known
time.value
time.positive_infinity
time.negative_infinity
current_object_id.present
current_object_id.known
current_object_id.value
policy_trigger_sender_ids.present
policy_trigger_sender_ids.known
policy_trigger_sender_ids[0].member
policy_trigger_sender_ids[1].member
...  # Nur die wiederholten Auslöserplätze sind hier abgekürzt.
policy_trigger_sender_ids[42].member
```

| Bestandteil | Spaltenanzahl | Bedeutung |
| --- | ---: | --- |
| `present`, `known` | 2 | Kennzeichnungen für den gesamten Kontext |
| `time.*` | 5 | Vorhanden, konkreter Wert, skalierte Zeit und zwei Unendlichkeitskennzeichnungen |
| `current_object_id.*` | 3 | Vorhanden, konkrete Kennung und Zahlenkennung des aktuellen Objekts |
| `policy_trigger_sender_ids.present/known` | 2 | Kennzeichnungen für die Auslösersammlung |
| `policy_trigger_sender_ids[0..42].member` | 43 | Ein 0/1-Platz pro vorbereitetem Simulationsobjekt |
| **Gesamt** | **55** | **2 + 5 + 3 + 2 + 43** |

Die Schreibweise `[0..42]` ist hier nur eine Kurzform für die 43 einzelnen
Spalten `[0]`, `[1]` bis `[42]`, kein zusätzlicher Spaltenname.

Ein `member`-Platz ist `1`, wenn die zugehörige registrierte Objekt-ID unter
den Auslösern dieses Snapshots steht, sonst `0`. Die Zuordnung erfolgt nach
der sortierten Reihenfolge der registrierten Objekt-IDs. Die Reihenfolge
oder Wiederholung derselben ID in der gelieferten Auslöserliste erzeugt
keine zusätzlichen Plätze.

Beispiel für das einzelne Zeitfeld:

```text
Quelldatum: time = 1.0

time.present | time.known | time.value | time.positive_infinity | time.negative_infinity
1            | 1          | 0.5        | 0                      | 0
```

Der endliche Wert wird mit `1 / (1 + abs(1)) = 0.5` skaliert. Diese fünf Zahlen
sind nur der Zeitabschnitt, nicht der vollständige Kontextvektor.

### 4.2 Entitäten: mehrere Tabellen mit eigenen Spalten

`entities` ist keine einzige gemeinsame Tabelle. Es enthält 13 getrennte
Tabellen. Jede Tabelle hat ihre eigene Spaltenliste und eine eigene Zeilenmaske.

Für Example 5:

| Tabelle unter `entities` | Vorbereitete Zeilen | Spalten pro Zeile | Inhalt |
| --- | ---: | ---: | --- |
| `objects` | 43 | 1597 | Zustände von Jobs, Robotern und Maschinen |
| `stores` | 35 | 2609 | Pufferzustände und enthaltene Jobs |
| `products` | 8 | 25 | Produktkonfiguration |
| `operations` | 12 | 27 | Operationskonfiguration |
| `machines` | 12 | 59 | Maschinenkonfiguration, nicht die laufenden Maschinenzustände |
| `tools` | 5 | 20 | Werkzeugkonfiguration |
| `corridors` | 3 | 61 | Korridorkonfiguration |
| `layouts` | 1 | 31 | Layoutkonfiguration |
| `orders` | 8 | 26 | Auftragskonfiguration |
| `scenarios` | 1 | 31 | Szenariokonfiguration |
| `configuration_maxima` | 1 | 22 | Größte konfigurierte Operations- und Produktwerte |
| `selected_actions` | 43 | 144 | Bereits gewählte Aktionen im aktuellen Snapshot |
| `routes` | 3024 | 37 | Mögliche verbleibende Bearbeitungswege je Job |

Die Zeilenanzahl ist die vorbereitete Kapazität, nicht notwendigerweise die
gerade belegte Anzahl. Bei `routes` sind beispielsweise 3024
Plätze für jobbezogene Routen vorbereitet, nicht zwingend so viele Routen
im aktuellen Snapshot vorhanden.

Innerhalb einer Tabelle haben alle Zeilen denselben Spaltenaufbau. Zwischen
den Tabellen unterscheiden sich die Spalten.

`self.entity_feature_size = 1597` betrifft nur eine Zeile der
Tabelle `objects`. Es bedeutet nicht, dass jede Entitätstabelle 1597
Spalten hat.

#### Beispiel: die vollständigen 20 Werkzeugspalten

```text
present
known
tool_type_id.present
tool_type_id.known
tool_type_id.value
mount_time.present
mount_time.known
mount_time.value
mount_time.positive_infinity
mount_time.negative_infinity
unmount_time.present
unmount_time.known
unmount_time.value
unmount_time.positive_infinity
unmount_time.negative_infinity
total_life_units.present
total_life_units.known
total_life_units.value
total_life_units.positive_infinity
total_life_units.negative_infinity
```

Die 20 Spalten ergeben sich aus:

```text
2  Kennzeichnungen für die gesamte Werkzeugzeile
3  Spalten für tool_type_id
5  Spalten für mount_time
5  Spalten für unmount_time
5  Spalten für total_life_units
──────────────────────────────────────────────────
20 Spalten pro Werkzeugzeile
```

Mit fünf Werkzeugzeilen ist `entities.tools` somit ein Zahlenarray der Form
`(5, 20)`. Seine Maske `entities.tools_mask` hat fünf Einträge.

Ein Ausschnitt aus zwei tatsächlich möglichen Werkzeugzeilen:

| Werkzeug, nur als Zeilenbeschriftung | mount_time.present | mount_time.known | mount_time.value |
| --- | ---: | ---: | ---: |
| Bohrwerkzeug mit Montagezeit 1 | 1 | 1 | 0.5 |
| Fräswerkzeug mit Montagezeit 2 | 1 | 1 | 0.6667 |

Hier sind nur drei der 20 Spalten gezeigt. Die Werkzeugnamen in der
linken Beschriftung sind kein unverarbeiteter Text im Zahlenarray.

#### Beispiel: Roboterzustand in der Objekttabelle

Alle Jobs, Roboter und laufenden Maschinenkomponenten stehen als eigene
Zeilen in `entities.objects`. Die gemeinsamen Spalten umfassen die Felder
aller dieser Objekttypen. Ein nicht zum jeweiligen Typ gehörendes Feld
wird als fehlend gekennzeichnet.

Für einen leeren Roboter können diese Feldabschnitte enthalten sein:

```text
is_empty.present | is_empty.known | is_empty.value
1                | 1              | 1

is_loaded.present | is_loaded.known | is_loaded.value
1                 | 1               | 0

current_job_id.present | current_job_id.known | current_job_id.value
1                      | 0                    | 0
```

`current_job_id = None` bedeutet hier ausdrücklich: Der Roboter trägt keinen
Job. Es liegt keine konkrete Jobkennung vor; der Zustand ist deshalb nicht
automatisch unklar.

#### Warum manche Tabellen so viele Spalten haben

Ein einzelnes Quellfeld kann mehrere Zahlenplätze benötigen. Hinzu kommen
die Kennzeichnungen verschachtelter Dictionaries und vorbereitete Plätze
für Listen oder ID-Sammlungen.

Die Storetabelle enthält beispielsweise Plätze für Jobzusammenfassungen und
weitere Joblisten. Auch ein aktuell leerer Store hat deshalb dieselbe
Spaltenanzahl wie ein gefüllter Store. Ein leerer Store ist trotzdem ein
vorhandener Store: Seine Zeilenmaske ist `1`.

### 4.3 Kandidaten: 37 Zeilen mit je 141 Spalten

`candidates.features` hat in Example 5 die Form
`(37, 141)`:

- 37 vorbereitete Kandidatenzeilen für ein einzelnes wartendes Objekt.
- 141 Zahlenplätze pro Kandidatenzeile.
- Eine getrennte Maske mit 37 Einträgen.

Der Anfang der Spaltenliste lautet:

```text
present
known
action_type.present
action_type.known
action_type.value[release_job]
action_type.value[wait_job]
action_type.value[complete_job]
action_type.value[job_rework_on_alternative_machine]
action_type.value[job_rework_on_defect_machine]
action_type.value[job_scrap]
action_type.value[downgrade_product]
action_type.value[pick_main_robot]
action_type.value[place_main_robot]
action_type.value[wait_main_robot]
action_type.value[pick_corridor_arm_robot]
action_type.value[place_corridor_arm_robot]
action_type.value[wait_corridor_arm_robot]
action_type.value[pick_machine_job]
action_type.value[process_machine_job]
action_type.value[wait_machine]
payload.present
payload.known
...  # Weitere Payload-Spalten; vollständig im Spaltenanhang.
```

`action_type` besitzt 16 mögliche Textwerte. Nach seinen beiden
Kennzeichnungen folgt ein eigener 0/1-Platz für jeden Aktionstyp. Bei einem
Pick-Kandidaten wird beispielsweise nur
`action_type.value[pick_main_robot]` auf `1` gesetzt. Das sind keine
Auswahlwahrscheinlichkeiten, sondern die Kodierung des angebotenen Aktionstyps.

Die 141 Spalten setzen sich zusammen aus:

| Bestandteil | Spaltenanzahl |
| --- | ---: |
| Kennzeichnungen für den gesamten Kandidaten | 2 |
| `action_type`: zwei Kennzeichnungen und 16 Typplätze | 18 |
| `payload`: Kennzeichnungen und sämtliche beschriebenen Payload-Felder | 121 |
| **Gesamt** | **141** |

Die Payload-Felder benötigen diese Zahlenplätze:

| Feldabschnitt | Spaltenanzahl |
| --- | ---: |
| Kennzeichnungen für das gesamte `payload`-Dictionary | 2 |
| `payload.target_type` | 9 |
| `payload.target_store_id` | 3 |
| `payload.selected_job_id` | 3 |
| `payload.queue_priority` | 5 |
| `payload.storage_in_time` | 5 |
| `payload.storage_out_time` | 5 |
| `payload.selected_operation_id` | 3 |
| `payload.selected_machine_id` | 3 |
| `payload.processing_state` | 5 |
| `payload.defect_recovery_strategy` | 6 |
| `payload.general_state` | 5 |
| `payload.downgraded` | 3 |
| `payload.downgrade_product_type_id` | 3 |
| `payload.due_state` | 4 |
| `payload.finish_process` | 3 |
| `payload.release_time` | 5 |
| `payload.released` | 3 |
| `payload.sim_corridor_id` | 3 |
| `payload.corridor_index` | 5 |
| `payload.sim_machine_id` | 3 |
| `payload.machine_index` | 5 |
| `payload.operation_id` | 3 |
| `payload.planned_machine_id` | 3 |
| `payload.tool_type_id` | 3 |
| `payload.total_life_units` | 5 |
| `payload.consumed_life_units` | 5 |
| `payload.remaining_life_units_before_operation` | 5 |
| `payload.tool_setup_action` | 6 |
| **Payload insgesamt** | **121** |

Alle Kandidaten haben denselben Spaltenaufbau. Bei einer Warteaktion ist
`payload = {}`: Das Payload-Dictionary selbst ist vorhanden, aber seine
nicht verwendeten Unterfelder sind als fehlend kodiert.

Ein einzelnes Feld eines Pick-Kandidaten kann beispielsweise lauten:

```text
Quelldatum: selected_job_id = "Housing batch A:0"

payload.selected_job_id.present | payload.selected_job_id.known | payload.selected_job_id.value
1                               | 1                             | 0.363636...
```

Die Zahl `0.363636...` ist die Kennung dieses Jobs im Objektverzeichnis von
Example 5, kein Score und keine geschätzte Belohnung.

#### Kandidatenmaske und bereits ausgewählte Aktionen

Bei vier angebotenen Kandidaten enthält die Kandidatenmaske vier Einsen
und anschließend 33 Nullen:

```text
candidates.mask = [1, 1, 1, 1, 0, ..., 0]
```

Die Zahl 141 beschreibt die Spalten eines einzelnen Kandidaten.
Die Zahl 37 beschreibt dagegen die maximale Anzahl der Kandidatenzeilen.

`entities.selected_actions` ist eine andere Tabelle: Sie enthält die bereits
für andere Objekte gewählten Aktionen desselben Snapshots. Zusätzlich zu den
Kandidatenfeldern steht dort `target_id`. Dieses ID-Feld benötigt drei
Zahlenplätze. Daher hat eine ausgewählte Aktion 144
Spalten statt 141.

### 4.4 Feldkennzeichnungen und Zeilenmasken sind verschieden

| Fall bei einem einzelnen Feld | present | known | Weitere Werte |
| --- | ---: | ---: | --- |
| Feld fehlt und darf fehlen | 0 | 0 | 0 |
| Feld ist vorhanden und enthält erlaubtes `None` | 1 | 0 | 0 |
| Feld enthält einen konkreten Wert, auch `False` oder `0` | 1 | 1 | Kodierter Wert |

Auch ein verschachteltes Dictionary oder eine Liste hat seine eigenen
`present`-/`known`-Plätze. Deshalb besteht ein Datensatz nicht nur aus den
Wertespalten seiner untersten Felder.

Die Tabellenmaske beantwortet eine andere Frage: Ist diese ganze Zeile
belegt oder nur ein Auffüllplatz? Sie ersetzt die Feldkennzeichnungen nicht.

Die vollständigen Namen aller Spalten stehen im
[Spaltenanhang zu Example 5](RL_NETZEINGABE_SPALTEN_EXAMPLE5.md).

