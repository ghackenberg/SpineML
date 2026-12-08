# RL-Encoder: Snapshot-Abgleich und schrittweise Erweiterung

Stand: 21. November 2026, lokaler Quellcode. Schritt 10 beschreibt das Datenformat mit Schema 6: Restanzahlen stehen nur bei den einzelnen Routen, nicht zusätzlich am Job oder in seinen Zusammenfassungen. Schritt 11 beschreibt die vereinfachte Schreibweise der Feldbeschreibung. Die Schritte 1 bis 9 und die anschließenden detaillierten Snapshot-Tabellen dokumentieren frühere Implementierungen und Prüfungen. Dort genannte Merkmalslisten, Formen, Speicherzahlen und offene Zuordnungen sind nicht durchgehend das aktuelle Eingabeformat. Der Encoder bleibt eine numerische Darstellung der von der Bridge bereitgestellten Daten, keine verlustfreie Kopie sämtlicher interner Simulationszustände.

## Schritt 1: Historischer Snapshot-Abgleich

Der Abgleich zeigte: Der Encoder bildet den Snapshot nicht vollständig ab. Er enthält bereits viele Job-, Maschinen- und Kandidatendaten. Andere Angaben werden nur für den gerade betrachteten Kandidaten gelesen, zusammengefasst oder gar nicht verwendet.

Die damals festgelegte Reihenfolge der Ergänzungen war:

1. Jobdaten vervollständigen: insbesondere gespeichertes Herabstufungsprodukt, Zielprodukt-Eigenschaften und Abschlusszeit.
2. Maschinen und Roboter vervollständigen: Typ, Korridor, Seite, Bewegungsphase und konkrete Zuordnungen.
3. Werkzeug- und Store-Daten vollständig zuordnen: nicht nur das gerade benötigte Werkzeug oder einen summierten Store-Inhalt darstellen.
4. Operationsbeziehungen ergänzen: Eingangsprodukt, Ausgangsprodukt, benötigter Maschinentyp und Werkzeug.
5. Echte Dopplungen innerhalb derselben Zeile entfernen und jede Ergänzung mit gezielt veränderten Eingabedaten prüfen.

Der Abgleich selbst änderte weder Encoder noch REINFORCE-Lernregel oder Salabim-Simulation. Die konkrete Erweiterung der Zahlenfelder sollte danach folgen. Ein geändertes Eingabeformat erfordert ein neues Training.

## Schritt 2: Jobdaten gezielt ergänzt

An `JOB_DETAIL_FEATURE_NAMES` sind sechs Merkmale angehängt. Sie werden für den zum aktuellen Objekt gehörenden Job im Kontext, in Objektzeilen und für den zugehörigen Job eines Kandidaten ausgegeben:

| Neues Merkmal | Quelle und Bedeutung |
| --- | --- |
| `job_downgrade_product_index` | Gespeichertes `downgrade_product_type_id` des Jobs, nicht das Produkt einer gerade angebotenen Herabstufungsaktion. |
| `job_target_product_length`, `job_target_product_width`, `job_target_product_depth`, `job_target_product_weight` | Die vier `target_product_*`-Werte des bestellten Zielprodukts. Sie bleiben vom aktuellen Bearbeitungsprodukt und vom aufgelösten Kandidatenprodukt getrennt. |
| `job_completed_time` | Tatsächlicher, bereits eingetretener `completed_time`, skaliert durch `_bounded` als `x / (1 + abs(x))`. Keine künftige Fertigstellungszeit oder ETA. |

Nur im Kontext kommt zusätzlich das Flag `job_completed` hinzu. Es unterscheidet `completed_time=None` von einem Abschluss zur Zeit `0`, obwohl beide Zeitwerte nach `_bounded` null ergeben. Die vorhandenen Flags `completed` in Objektzeilen und `job_completed` in Kandidaten bleiben erhalten; es entsteht dort kein gleichbedeutendes zweites Flag.

Die damaligen Formen nach Schritt 2 waren `context: (68,)`, `entities: (E, 89)` und `candidates: (A, 100)`; Masken und Zeilenkapazitäten blieben unverändert. Die geänderten Merkmalslisten waren ein neues Beobachtungsschema und erforderten neues Training. Vorhandene Modelldateien wurden nicht verändert. Die aktuellen Formen stehen in Schritt 5.

Dieser Schritt vervollständigt nicht den Encoder und auch nicht sämtliche Jobdaten. Auftragszugehörigkeit/-menge, Eigenschaften der Defektoperation sowie die übrigen unten genannten Lücken bleiben offen. Lernverfahren, Actor-Architektur, Simulationsverhalten und CPU-/GPU-Zuständigkeiten werden durch diese Ergänzung nicht geändert. Es wird damit kein Training durchgeführt.

Geprüft wurden die neuen Werte in Kontext, Jobzeilen, beiden Robotertypen, Maschinen und Kandidaten. Gezielte Eingabeänderungen prüfen jedes neue Merkmal sowie Abschlusszeit `None`, `0` und einen positiven Zeitpunkt. Ein Kandidatenprodukt darf den gespeicherten Herabstufungsprodukttyp nicht ersetzen. Leere Zeilen, Masken und die Ablehnung unbekannter Produktkennungen funktionieren weiterhin.

Zusätzlich wurden 80 Entscheidungen von `example-5.py` ohne Visualisierung geprüft, die aktuellen Modell-Metadaten validiert und ein altes Schema mit 61/83/94 Merkmalen bewusst abgewiesen. Ein einzelner und ein gruppierter Actor-Aufruf sowie die Gradientenberechnung wurden isoliert auf der CPU geprüft, ohne Adam-Schritt. Das ist kein Training und keine neue CPU-Ausweichmöglichkeit im produktiven CUDA-Training. Es wurden keine gespeicherten Modelle verändert und keine Änderungen gepusht.

## Schritt 3: Maschinen und Roboter gezielt ergänzt

Sieben zusätzliche Merkmale in `MACHINE_DETAIL_FEATURE_NAMES` beschreiben die jeweils aufgelöste Maschine in Kontext, Objekt- und Kandidatenzeilen:

| Neue Merkmale | Quelle und Bedeutung |
| --- | --- |
| `machine_type_index`, `machine_corridor_index`, `machine_side_left`, `machine_side_right` | Maschinentyp, Korridor und Seite aus der Laufzeitbeobachtung; fehlende statische Angaben werden aus `machines_by_id` ergänzt. |
| `machine_next_machine_index`, `machine_next_machine_is_this_machine` | Gespeicherte nächste Maschine des aktuellen Maschinenjobs und ihr Bezug zur beobachteten Maschine. Das ist nicht automatisch die Maschine des aktuellen Objekts oder Kandidatenjobs. |
| `machine_processing_variation` | Bereits gespeicherter zusätzlicher Laufzeitfaktor für die Bearbeitungsdauer, neu im Maschinen-Observer ausgegeben; kein künftiger Zufallswert. |

`ROBOT_DETAIL_FEATURE_NAMES` ist jetzt eine tatsächlich angehängte Gruppe aus 19 zusätzlichen Merkmalen, nur in Kontext und Objektzeilen:

| Neue Merkmale | Quelle und Bedeutung |
| --- | --- |
| `robot_move_waiting`, `robot_move_idle`, `robot_move_moving_x`, `robot_move_moving_y`, `robot_move_moving_z` | Genaue `move_state`-Phase. Der aktuelle Simulationsablauf setzt `waiting` und die drei Bewegungsachsen; `idle` wird defensiv als eigene Kategorie unterstützt. Fehlend oder unbekannt ergibt fünf Nullen. |
| `robot_corridor_index`, `robot_side_left`, `robot_side_right` | Eigener Korridor und eigene Seite des Korridorroboters. Beim Hauptroboter nicht zutreffend und daher null. |
| `robot_storage_in_time`, `robot_storage_out_time` | Konfigurierte Lagerzeiten des jeweiligen Roboters, zusätzlich zu den aktionsbezogenen Kandidatenzeiten. |
| `robot_movement_speed_multiplier`, `robot_effective_movement_speed` | Neu beobachteter, bereits gespeicherter Geschwindigkeitsfaktor und aktuelle effektive Geschwindigkeit. `movement_speed` bleibt die konfigurierte Geschwindigkeit; die effektive Geschwindigkeit ist beim Stillstand `0`. |
| `robot_next_corridor_index`, `robot_next_side_left`, `robot_next_side_right` | Korridor und Seite der bereits am getragenen Job ausgewählten nächsten Maschine. Keine Vorhersage einer noch nicht gewählten Route. |
| `robot_next_corridor_position`, `robot_next_machine_position` | Physische Korridorposition im Layout beim Hauptroboter bzw. Maschinenposition im eigenen Arm beim Korridorroboter. Keine kartesischen Koordinaten und keine alphabetischen Katalogpositionen. |
| `robot_next_machine_in_arm_side`, `robot_next_machine_same_corridor` | Ob die ausgewählte nächste Maschine zum eigenen Arm bzw. zum selben Korridor gehört. |

Im Kontext kommen außerdem `is_loaded`, `is_moving`, `movement_speed`, `robot_next_machine_index` und `machine_processing_speed_factor` hinzu. Die Objektzeilen hatten die entsprechenden Grundmerkmale sowie bei Robotern den Maschinenbezug über `machine_index` bereits; Kandidaten hatten den Maschinen-Geschwindigkeitsfaktor schon. Diese Angaben werden dort nicht doppelt ergänzt.

Typ- und Korridorkataloge werden wie die vorhandenen ID-Kataloge einmal aus sortierten Kennungen aufgebaut: positive Werte für vorhandene Kennungen, `0` für fehlend. Zwei Seitenflags unterscheiden links, rechts und nicht zutreffend/fehlend. Native Positionsindizes zählen ab `0`; vor `_bounded` wird `1` addiert, sodass erste Position und fehlender Wert verschieden bleiben. Fehlende nächste Maschine ist an ihrer Kennung `0` erkennbar. Bei anwendbaren Maschinen-/Armbeziehungen bedeutet ein falsches Lageflag bei positiver Kennung dagegen eine vorhandene andere Maschine bzw. eine andere Lage; die beiden Arm-Lageflags sind beim Hauptroboter nicht zutreffend.

Bei Picks bleibt eine ausdrücklich angegebene Quellmaschine der Kandidaten-Maschinenbezug, solange keine ausgewählte/geplante Maschine Vorrang hat. Sie wird nicht durch eine spätere Jobroute ersetzt. Die zusätzlichen `machine_next_machine_*`-Werte beschreiben unabhängig davon den aktuellen Job dieser aufgelösten Maschine.

Nach Schritt 3 sind die Formen `context: (99,)`, `entities: (E, 115)` und `candidates: (A, 107)`. Masken, Zeilenkapazitäten und Kandidatenreihenfolge blieben in diesem Schritt unverändert. Das geänderte Schema erforderte neues Training; ältere Merkmalslisten sind nicht kompatibel. Dieser Schritt führte kein Training und keinen Git-Push aus und veränderte keine gespeicherten Modelle. Lernverfahren, Actor-Architektur und CPU-/GPU-Zuständigkeiten blieben dabei unverändert.

Nur die Observer-Ausgabe wird um zwei bestehende Laufzeitwerte je Robotertyp und einen bestehenden Maschinenwert erweitert. Damit umfassen die sechs Beobachtungsmethoden jetzt 191 Feldnamen-Vorkommen: Jobs 39, Hauptroboter 40, Korridorroboter 44, Maschinen 38, Stores 13 und Jobzusammenfassung 17. Das sind fünf zusätzliche Vorkommen gegenüber Schritt 1, keine fünf neuen Simulationszustände. Simulationsablauf und Zufallsziehungen werden nicht geändert; Restdauern, zukünftige Ergebnisse und noch nicht getroffene Entscheidungen werden nicht erfunden.

Werkzeug- und Store-Zuordnungen waren nach Schritt 3 noch offen und wurden in Schritt 4 ergänzt. Operationsbeziehungen folgten in Schritt 5; die übrigen unten markierten Lücken bleiben offen. Diese begrenzte Erweiterung ist keine vollständige Snapshot-Abbildung. Die Prüfungen aus Schritt 2 beziehen sich auf das damalige Schema.

Schritt 3 wurde mit 80 Entscheidungen aus `example-5.py` ohne Visualisierung geprüft. Alle zuvor vorhandenen 68/89/100 Merkmale und beide Masken blieben dabei, nach Merkmalsnamen verglichen, exakt gleich. Gezielte Änderungen prüfen Maschinentyp, Korridor, links/rechts/fehlend, nächste Maschine, Bewegungsphasen, physische Position `0` gegenüber fehlend, Lagerzeiten sowie die Geschwindigkeits- und Dauerfaktoren. Eine ausdrücklich benannte Quellmaschine bleibt von der späteren Jobroute getrennt; statische Maschinendaten funktionieren auch ohne zugehörige Laufzeitzeile.

Observer-Prüfungen unterscheiden konfigurierte Robotergeschwindigkeit, zuletzt gezogenen Faktor und tatsächlich verwendete Geschwindigkeit. Im Stillstand ist nur die effektive Geschwindigkeit `0`; der letzte Faktor bleibt gespeichert und ist keine Vorhersage des nächsten Zufallswerts. `processing_variation` bleibt der einmal beim Maschinenaufbau gezogene Wert. Masken, Endbeobachtung, automatisch berechnete Kapazitäten, Modell-Metadaten, alte Schema-Ablehnung sowie einzelne und gruppierte Actor-Aufrufe mit Gradientenberechnung wurden ebenfalls geprüft. Es gab keinen Adam-Schritt und kein Training; der CPU-Netzaufruf war nur eine isolierte Diagnose, keine Änderung am CUDA-Training.

## Schritt 4: Werkzeugpaare und einzelne Stores ergänzt (historischer Stand)

Die damalige Implementierung ergänzte getrennte Tabellen; `context` mit 99, `entities` mit 115 und `candidates` mit 107 Merkmalen blieben unverändert. Die folgende Tabelle und die Prüfberichte dieses Abschnitts gehören ausschließlich zu Schritt 4, nicht zum aktuellen Schema. Für die damals vier festen Kapazitäten `A`, `E`, `P` und `S` galt:

| Feld | Form | Bedeutung |
| --- | --- | --- |
| `context` | `(99,)` | Aktuelle Entscheidung und bisherige Zusammenfassungen. |
| `entities`, `entity_mask` | `(E, 115)`, `(E,)` | Bisherige, nach Objekt-ID sortierte Objektzeilen und ihre Maske. |
| `candidates`, `action_mask` | `(A, 107)`, `(A,)` | Bisherige Kandidaten in unveränderter Reihenfolge und ihre Maske. |
| `machine_tools`, `machine_tool_mask` | `(P, 8)`, `(P,)` | Alle erlaubten Maschinen-/Werkzeugpaare im aktiven Layout. |
| `stores`, `store_mask` | `(S, 13)`, `(S,)` | Einzelne physische Stores, einschließlich leerer Stores. |
| `store_job_positions` | `(S, E)` | Vollständige Storezugehörigkeit und Listenposition jedes gespeicherten Jobs. |

Jedes Werkzeugpaar enthält Maschinen- und Werkzeugkennung, Bekanntheit und Wert der gespeicherten Restlebensdauer, gesamte Lebensdauer, Montage-/Demontagezeit und Montagezustand. Die Restlebensdauer stammt aus dem Snapshot; sie wird nicht auf den Zustand nach einer künftigen Operation fortgeschrieben. Werkzeuge von Maschinen außerhalb des aktiven Layouts erzeugen keine Zeilen.

Jeder Store erhält Kennung, Maschinen-/Korridorbezug, Belegung, Kapazität und freie Plätze sowie eine von sieben Rollen: Layout-Start/-Ende, Korridor-Haupt-/Links-/Rechtsstore oder Maschinen-Eingang/-Ausgang. Wiederholte Beobachtungen desselben Stores werden anhand der Store-ID zusammengeführt. Ein gemeinsamer Korridorstore wird keinem zufälligen Roboter als Besitzer zugeschrieben.

Die Spalten von `store_job_positions` entsprechen genau den bestehenden `entities`-Zeilen. Nicht-Jobspalten und nicht enthaltene Jobs bleiben `0`. Enthaltene Jobs erhalten `(Position + 1) / (E + 1)`, wobei die Position in `store.as_list()` ab `0` zählt. Damit bleiben Zugehörigkeit und Reihenfolge erhalten, ohne auf die ersten Jobs zu kürzen. Die Positionstabelle wird zusammen mit den 13 Storemerkmalen vom Storeteilnetz gelesen.

Alle vier Kapazitäten werden vor dem Training aus der Konfiguration bestimmt und im Manifest gespeichert. `E` zählt Jobmengen und aktive Maschinen/Roboter; `A` bleibt die bisherige Kandidatenobergrenze. `P = max(1, Summe der unterschiedlichen erlaubten Werkzeugtypen je aktiver Maschine)` und `S = 2 + 3 × C + 2 × M` für Korridorzahl `C` und aktive Maschinenzahl `M`. Bei `example-5.py` sind das `A = 37`, `E = 43`, `P = 18`, `S = 35`. Zu kleine Kapazitäten führen zu einem Fehler, nicht zu abgeschnittenen Tabellen.

Der Actor ergänzt zwei Teilnetze: Werkzeugzeile `8 → 32` und Storezeile einschließlich Jobpositionen `13 + E → 32`. Kontext und die Mittelwerte/Maxima der vier Zeilengruppen ergeben bei Standardgröße 32 eine gemeinsame Zusammenfassung mit 288 Werten. Eigene Kandidatenmerkmale sowie das per ID zugeordnete Maschinen-/Werkzeugpaar und der Quell-/Zielstore ergänzen je 32 Werte. Das Auswahlteilnetz erhält damit 384 Werte, gefolgt von 64 Neuronen und einem Auswahlwert je Kandidat. Die Tabellen werden also nicht nur erzeugt, sondern auch für die Auswahl gelesen; die allgemeine Zusammenfassung ist trotzdem keine verlustfreie Zustandsdarstellung.

Feature-Reihenfolge, vier Kapazitäten und Kodierung der Store-Jobpositionen gehörten zum damaligen Eingabeschema. Das neue Schema und die geänderte Actor-Architektur erforderten neues Training. REINFORCE-Lernregel, CUDA-Vorgabe und Simulationsablauf blieben unverändert; bestehende Modelldateien wurden nicht verändert. Schritt 4 wurde implementiert und geprüft; ein Training wurde nicht durchgeführt. Operationsbeziehungen waren der nächste fachliche Schritt und sind jetzt in Schritt 5 ergänzt.

Geprüft wurden 80 Entscheidungen in `example-5.py`: alle bisherigen 99/115/107 Merkmale und Masken blieben exakt gleich. Alle 18 Werkzeugpaare und 35 Stores wurden mit ihren Quelldaten, Rollen, Kapazitäten und geordneten Joblisten abgeglichen. Weitere Prüfungen unterscheiden unbekannte von tatsächlich nullwertiger Werkzeuglebensdauer und erhalten geänderte Jobreihenfolgen auch bei unveränderten Belegungszahlen. Zu kleine Kapazitäten lösen Fehler aus; leere Werkzeugmengen, leere Stores und Endbeobachtungen bleiben gültig.

Einzelne und gruppierte Actor-Aufrufe verwenden die exakt passenden Werkzeug- und Storezeilen. Gradienten erreichen beide Tabellen und die Jobpositionsmatrix. Maskierte Auffüllwerte beeinflussen die Auswahl nicht. Netzgewichte und alle Eingabeformen wurden im Arbeitsspeicher gespeichert und wiederhergestellt; der Manifest-Kontext besteht einen JSON-Rundlauf, ältere Beobachtungsschemata werden abgewiesen.

Zusätzlich liefen zwei getrennte Windows-Worker-Prozesse mit den erweiterten Umgebungen. Alle zehn Beobachtungsfelder wurden übertragen; Tianshous `DiscreteActorPolicy` wählte in vier Schritten je Worker gültige Kandidaten. Beide Prozesse wurden anschließend geschlossen. Die Netzprüfungen liefen isoliert auf der CPU, ohne Trainingslauf oder Adam-Schritt und ohne CPU-Ausweichmöglichkeit im produktiven CUDA-Training. Es gab keinen Git-Push und keine Änderungen an gespeicherten Modellen.

Die Storematrix beschreibt tatsächlich in Stores liegende Jobs. Während einer physischen Übernahme kann ein Job bereits aus dem Store entfernt sein, bevor der Roboter ihn als aktuellen Job führt. Dann ist er in keiner Storezeile enthalten; ein nicht bekannter Halter wird nicht erfunden.

## Schritt 5: Operationsbeziehungen und Maschinen-Doppelspalten

Implementierungsstand: Eine eigene Operationstabelle und ihre Maske sind in Encoder, Umgebung, Metadaten, geladener Policy und Actor angebunden. Fünf gleichbedeutende Maschinen-Doppelspalten sind aus den Objektzeilen entfernt. Die gezielten Prüfungen dieses Schritts sind abgeschlossen; ein Training oder Git-Push wurde nicht durchgeführt.

Das aktuelle Beobachtungsschema enthält zwölf Felder. Die fünf festen Kapazitäten sind `A = max_actions`, `E = max_entities`, `P = max_machine_tools`, `S = max_stores` und `O = max_operations`:

| Feld | Aktuelle Form | Bedeutung |
| --- | --- | --- |
| `context` | `(99,)` | Aktuelle Entscheidung und zusammengefasster Zustand. |
| `entities` | `(E, 110)` | Nach Objekt-ID sortierte Job-, Roboter- und Maschinenzeilen ohne fünf echte Doppelspalten. |
| `entity_mask` | `(E,)` | Belegte Objektzeilen. |
| `machine_tools` | `(P, 8)` | Alle erlaubten Maschinen-/Werkzeugpaare des aktiven Layouts. |
| `machine_tool_mask` | `(P,)` | Belegte Werkzeugpaarzeilen. |
| `stores` | `(S, 13)` | Einzelne physische Stores mit Rollen und Kapazitäten. |
| `store_mask` | `(S,)` | Belegte Storezeilen, auch für leere Stores. |
| `store_job_positions` | `(S, E)` | Storezugehörigkeit und geordnete Jobpositionen in den vorhandenen Objektspalten. |
| `operations` | `(O, 7)` | Alle konfigurierten Eingangs-/Ausgangsprodukt-Kanten mit benötigtem Maschinentyp, Werkzeug, Dauer und Verbrauch. |
| `operation_mask` | `(O,)` | Belegte Operationszeilen. |
| `candidates` | `(A, 107)` | Angebotene Aktionen in unveränderter Reihenfolge. |
| `action_mask` | `(A,)` | Gültige Kandidaten. |

`OPERATION_FEATURE_NAMES` legt die Spaltenfolge fest: `operation_index`, `input_product_index`, `output_product_index`, `machine_type_index`, `tool_index`, `duration`, `tool_consumption`. Die Tabelle enthält alle Einträge von `configuration_model.operations_by_id`, nach Operationskennung sortiert, auch derzeit nicht angebotene oder im gewählten Layout nicht ausführbare Operationen. Sie filtert weder nach aktuellen Kandidaten noch nach Erreichbarkeit oder Layout. Alle gelieferten Eingangs-/Ausgangsprodukt-Kanten bleiben erhalten; vollständige Pfade werden nicht vorberechnet und zusätzliche Aktionen nicht erzeugt.

`O = max(1, Anzahl unterschiedlicher Operationsnamen in OPERATION_TYPES)` verwendet denselben Konfigurationsumfang wie die Bridge. Die bisherigen Kapazitäten bleiben unverändert; bei `example-5.py` gilt `A = 37`, `E = 43`, `P = 18`, `S = 35`, `O = 12`. Alle fünf Kapazitäten und die genaue Operationsspaltenfolge werden im Artefaktkontext gespeichert und beim Laden geprüft. Zu kleine Kapazitäten führen zu einem Fehler, nicht zu abgeschnittenen Operationskanten.

Der Actor verwendet jetzt sechs Encoder, darunter `7 → 32` für jede Operation. Kontext sowie Mittelwerte und Maxima von Objekt-, Kandidaten-, Werkzeug-, Store- und Operationszeilen ergeben bei Standardgröße 32 eine gemeinsame Zusammenfassung aus `11 × 32 = 352` Werten. Dazu kommen je Kandidat vier Vektoren: eigene Merkmale, exakt zugeordnetes Maschinen-/Werkzeugpaar, Quell-/Zielstore und über `operation_index` exakt zugeordnete Operation. Das Auswahlteilnetz erhält `15 × 32 = 480` Werte, dann folgen 64 Neuronen und ein Auswahlwert. Maskierte Operationszeilen sind ausgeschlossen; ohne Operationsbezug ist der zugeordnete Vektor null. Die allgemeine Zusammenfassung bleibt verlustbehaftet und ersetzt keinen vollständigen Routenplan.

Die gemeinsame Gruppe `MACHINE_DETAIL_FEATURE_NAMES` enthält jetzt 21 Merkmale. Fünf ergänzende `MACHINE_OBJECT_FEATURE_NAMES` werden nur in Kontext und Kandidaten berechnet, wo die allgemeinen Objektbasisspalten fehlen. Objektzeilen behalten stattdessen `mounted_tool_index`, `is_idle`, `is_loaded`, `is_waiting_for_action` und `action_already_selected`; ihre Breite sinkt von 115 auf 110. Kontext und Kandidaten behalten 99 bzw. 107 Merkmale. Die konkrete Zuordnung steht im Abschnitt zu echten Dopplungen.

Das geänderte Schema und die Actor-Architektur erfordern neues Training; ältere Schemata werden abgewiesen und vorhandene Modelldateien nicht verändert. REINFORCE-Lernregel, CUDA-Vorgabe und Simulationsablauf bleiben unverändert. Vollständige Pfadpläne, weitere Layoutbeziehungen und Job-/Auftragsmetadaten sowie echte Restdauern bleiben außerhalb dieser Erweiterung.

Geprüft wurden 80 Entscheidungen in `example-5.py`: Alle zwölf Operationszeilen stimmen mit den sieben Konfigurationsangaben überein. Die erhaltenen Kontext-, Objekt- und Kandidatenmerkmale stimmen, nach Namen verglichen, exakt mit dem vorherigen Encoder überein; ebenso Werkzeug-/Storetabellen, Jobreihenfolge und Masken. Bei Maschinen entspricht jede entfernte Doppelspalte ihrer behaltenen allgemeinen Spalte. Für andere Objekttypen enthielten die entfernten Maschinenspalten nur null. Ein zusätzlicher Fall mit bereits ausgewählter Maschinenaktion prüft die getrennten Objekt-, Kontext- und Kandidatenmerkmale.

Gezielte Eingabeänderungen prüfen beide Produktenden, Maschinentyp, Werkzeug, Dauer und Werkzeugverbrauch. Auch eine nicht ausführbare Operation mit einem nur in der Operation verwendeten Maschinentyp bleibt enthalten. Leere Tabellen, Kapazitätsüberschreitung und unbekannte Produktkennungen werden korrekt behandelt. Der Actor nutzt die genau zugeordnete Operation, verarbeitet einzelne Beobachtungen und Batches und erhält Gradienten bis zu den Operationsmerkmalen. Maskierte Zeilen werden ausgeschlossen; nicht endliche aktive Werte werden abgewiesen. Netzgewichte wurden im Arbeitsspeicher wiederhergestellt, der Artefaktkontext über JSON geprüft und ein altes Schema zurückgewiesen.

Zwei getrennte Windows-Worker-Prozesse übertrugen alle zwölf Beobachtungsfelder einschließlich `operations` und der bereinigten Objektzeilen. Tianshous Policy wählte in vier Schritten je Worker gültige Kandidaten; beide Prozesse wurden anschließend geschlossen. Die Netzprüfungen liefen nur als isolierte CPU-Diagnosen, ohne Lernlauf oder Adam-Schritt. Die produktive CUDA-Vorgabe bleibt unverändert; es wurden keine gespeicherten Modelle überschrieben.

## Schritt 6: Drei Gruppen für Entscheidung, Fabrik und Kandidaten (historischer Stand)

Das Netz erhält ein verschachteltes Dictionary mit genau drei obersten Schlüsseln:

| Gruppe | Bedeutung |
| --- | --- |
| `context` | Aktuelle Zeit und Entscheidung, das auf eine Aktion wartende Objekt und seine zugehörigen Jobdaten. |
| `entities` | Zustands- und Konfigurationsdaten der gesamten beobachteten Fabrik, mit eigenen Tabellen und Zuordnungen. |
| `candidates` | `features` enthält die angebotenen Aktionen; `mask` markiert gültige Kandidatenplätze. |

Die frühere Tabelle `entities` heißt innerhalb der neuen Gruppe `entities.objects`. Sie enthält weiterhin die laufenden Jobs, Roboter und Maschinen. Werkzeuge, Stores und Operationen gehören jetzt ebenfalls zur Entitätengruppe, bleiben dort aber eigene Tabellen mit passenden Spalten. Unterschiedliche Tabellen bedeuten nicht unterschiedliche Steuerungen: Ein gemeinsamer Actor verarbeitet diese Eingabe und liefert einen Logit pro Kandidat.

Für `example-5.py` hat der Kontext aktuell die Form `(141,)`: vier Entscheidungsmerkmale und die 137 Merkmale des aktuellen Objekts. `entities.objects` hat die Form `(43, 137)`, `entities.summary` die Form `(10,)` und `candidates.features` die Form `(37, 152)`. Die Tabelle bereits ausgewählter Aktionen hat bis zu 43 Zeilen mit je 153 Werten: Zielobjektkennung plus die 152 Aktionsmerkmale. Die Merkmalslisten enthalten innerhalb jeder Zeile keine doppelten Spaltennamen.

Die zwölf automatisch ermittelten Kapazitäten des Beispiels sind 37 Kandidaten, 43 laufende Objekte, 18 aktive Maschinen-Werkzeug-Paare, 35 Stores, 12 Operationen, 8 Produkttypen, 5 Werkzeugtypen, 12 konfigurierte Maschinen, 3 Korridore, 1 Layout, 8 Aufträge und 1 Szenario. Diese Zahlen gelten für dieses Beispiel, nicht als feste allgemeine Vorgaben.

### Entitätstabellen und Datenquellen

| Tabelle unter `entities` | Fachliche Quelle und Aufgabe |
| --- | --- |
| `objects` | `simulation_object_states_by_id`: Job-, Roboter- und Maschinenzustände, aktuelle Jobs, gespeicherte Routen und bereits gewählte Aktionen. |
| `machine_tools` | Erlaubte Werkzeuge der aktiven Maschinen mit ihrer gespeicherten Restlebensdauer und ihrem Montagezustand. |
| `stores` | Alle beobachteten physischen Stores; gleiche Store-IDs werden zusammengeführt. |
| `store_job_positions` | Geordnete `job_ids` der Stores, zugeordnet zu den sortierten Objektzeilen. |
| `operations` | Alle Einträge aus `configuration_model.operations_by_id`, nicht nur die aktuell angebotenen Operationen. |
| `products` | Alle Einträge aus `product_types_by_id`, mit einzelnen Abmessungen und Gewicht. |
| `tools` | Alle Einträge aus `tools_by_id`, auch derzeit nicht verwendete Werkzeugtypen. |
| `machines` | Maschinenkonfiguration aus `machines_by_id`, getrennt vom Zustand der laufenden Maschine. |
| `corridors`, `layouts` | Konfiguration der Korridore und Layouts mit ihren Lagerkapazitäten und Lagerzeiten. |
| `orders`, `scenarios` | Alle gelieferten Konfigurationseinträge aus `orders_by_id` und `scenarios_by_id`; beobachtete Job-/Roboterzuordnungen kennzeichnen das aktuell ausgeführte Szenario. |
| `selected_actions` | Bereits ausgewählte Aktionen dieses Snapshots, jeweils mit Zielobjekt und Aktionsmerkmalen. |
| `summary` | Globale Anteile und Anzahlen, beispielsweise Produktionsfortschritt und Maschinenbelegung. |

Eine Kennung allein beschreibt keine Zuordnung. Deshalb bleiben diese Beziehungen als eigene Zahlenfelder erhalten:

- `layout_corridor_positions`: Zugehörigkeit und Reihenfolge der Korridore im Layout.
- `corridor_machine_positions`: Zugehörigkeit und Reihenfolge der Maschinen im Korridor.
- `machine_allowed_tools`: erlaubte Werkzeugtypen je konfigurierter Maschine.
- `robot_machine_positions`: bediente Maschinen und ihre Reihenfolge beim Roboter.
- `robot_store_x`, `robot_store_y`, `robot_store_z`, `robot_store_mask`: bekannte Positionen eines Stores aus Sicht des Roboters; die Maske unterscheidet fehlende Koordinaten von echten Koordinatenwerten `0`.

Auch die Entitätstabellen besitzen Masken. Auffüllzeilen sind nicht mit echten, aber leeren Stores oder einem tatsächlich nullwertigen Werkzeugvorrat gleichzusetzen. Beziehungen und Tabellen werden gemeinsam mit ihren Feldnamen und Formen im Beobachtungsschema gespeichert.

`ConfigurationObjectObserver.build_policy_configuration_model()` erhält zusätzlich die konfigurierten Aufträge und Szenarien. Die Bridge übergibt die vorhandenen Register `ORDERS` und `SCENARIOS`; eine Konfiguration ohne laufenden Job bleibt damit ebenfalls sichtbar. Die zuvor sieben fachlichen Konfigurationsgruppen werden um `orders_by_id` und `scenarios_by_id` ergänzt. `configuration_maxima` bleibt eine aus der übrigen Konfiguration ableitbare Hilfsgruppe.

### Zusätzlich erhaltene Objekt- und Payload-Angaben

Die Objektzeilen enthalten jetzt zusätzlich die Zuordnung zu Layout, Szenario und Auftrag, Jobnummer und Auftragsmenge, Startstore, den frühesten Freigabezeitpunkt und die Deadline als absolute Zeiten, bekannte Priorität/Defektschwere und die Eigenschaften der letzten Defektoperation. Maschinen erhalten den benötigten Werkzeugtyp und dessen Wechselzeiten/Lebensdauer; Bekannt-Marker unterscheiden fehlende Werkzeugwerte von tatsächlichen Nullwerten. Roboter erhalten ihre expliziten Store- und nächsten Operationsbezüge. Ein Merkmal kennzeichnet die Absender, die den aktuellen Snapshot ausgelöst haben.

Kandidaten und bereits ausgewählte Aktionen ergänzen die bisherigen Ausgangszustandsmerkmale um ausdrücklich gelieferte Payload-Angaben:

- Vorhandensein und Wert ausgewählter Operations-/Maschinenkennungen. Ein ausdrücklich vorhandenes `None` bleibt so vom fehlenden Payload-Feld unterscheidbar.
- Vorgegebener Produkttyp bzw. besonderer Bearbeitungsstatus, Freigabe, Herabstufung, Abschlussflag, Qualitäts- und Terminstatus sowie Defektstrategie.
- Quellmaschinenobjekt und Quellmaschine, Korridor sowie physische Korridor-/Maschinenposition.
- Mitgelieferte Werkzeuglebensdauer, Verbrauch und Restlebensdauer sowie Zielart und Werkzeugwechselart.

Diese `payload_*`-Merkmale beschreiben Angaben der angebotenen Aktion. Die bisherigen aufgelösten Job-/Maschinenmerkmale beschreiben ihren Kontext; sie werden nicht nachträglich als garantierter Zustand nach der Aktion ausgegeben.

### Abgrenzung von Zustand, Konfiguration und Aktionswirkung

- Der Kontext beschreibt das aktuell entscheidende Objekt. Der allgemeine Fabriküberblick steht unter `entities.summary`.
- Eine laufende Maschine und ihre Maschinenkonfiguration sind getrennte Sichten. Die Konfiguration beschreibt erlaubte Werkzeuge und Kapazitäten, der Zustand beispielsweise den aktuellen Job, das montierte Werkzeug und laufende Geschwindigkeitsfaktoren.
- Das bestellte Zielprodukt, der aktuelle Bearbeitungsprodukttyp, ein gespeichertes Herabstufungsprodukt und das Produkt eines angebotenen Kandidaten dürfen sich nicht gegenseitig ersetzen.
- Kandidaten und bereits ausgewählte Aktionen behalten ihre jeweilige Zielobjektzuordnung. Der gewählte Kandidatenindex gilt nur für die aktuelle Kandidatenliste.
- Eine konfigurierte Operation erzeugt nicht automatisch einen ausführbaren Kandidaten. Die technische Zulässigkeit prüft weiterhin der ActionGenerator.

### Speicherformat und Grenzen

Das gruppierte Beobachtungsschema hat Version `2`. Auch Checkpoints speichern die verschachtelten Beobachtungsformen. Alte flache Beobachtungen und ihre trainierten Modelle werden mit einem Hinweis auf erneutes Training abgewiesen; vorhandene Dateien werden nicht verändert oder stillschweigend umgerechnet.

Die Umstellung verändert weder Tianshous REINFORCE-Lernregel noch die Zuständigkeit der Hardware: Salabim läuft auf der CPU, Netzberechnungen auf der CUDA-GPU. Die Zeilenkapazitäten werden vor dem Training aus dem Produktionsfall bestimmt und bleiben für dieses Netz fest.

Die Darstellung ist weiterhin nicht verlustfrei: Werte werden skaliert und als `float32` verarbeitet; Teilnetze fassen Zeilen zusammen. Technische Ereigniskennungen und Zustandsversionen, gleichbedeutende Kopien und Platzhalter werden nicht als zusätzliche Fachmerkmale eingeführt. Freier Ortstext wird nicht als Text an das Netz übergeben. Nicht beobachtete Restdauern und zukünftige Zufallswerte werden nicht erfunden. Vollständigere Eingaben garantieren keine bessere Steuerung; das muss ein getrennter Produktionsvergleich zeigen.

### Prüfungen der gruppierten Eingabe

Die alten Objekt- und Kandidatenmerkmale sowie Werkzeug-, Store- und Operationstabellen wurden bei echten Entscheidungen nach ihren Merkmalsspalten mit dem vorherigen Encoder verglichen. Sie bleiben gleich. Die bisherigen Fabrikzusammenfassungen stehen unverändert in `entities.summary`; der Objektanteil des Kontexts entspricht exakt der betreffenden Zeile aus `entities.objects`.

Gezielte Eingabeänderungen prüfen Produktabmessungen und die Korridorreihenfolge eines Layouts. Erneutes Laden derselben Konfiguration vergrößert die Kapazitäten nicht: Gezählt werden unterschiedliche Konfigurationskennungen, nicht wiederholte Registereinträge. Der Standardheuristik-Lauf mit Seed 101 liefert weiterhin exakt dieselben Kennzahlen und 24 abgeschlossene Jobs wie vor dem Umbau.

Ein echter Probelauf mit zwei Worker-Prozessen beendete zwei Episoden regulär: 1.621 Entscheidungen, 25 Adam-Schritte, kein Sicherheitsabbruch. 64 Netzparametertensoren änderten sich gegenüber der Initialisierung. Speichern/Laden erhält Parameter und Logits exakt; geladene Modelle wählen gültige Kandidaten und funktionieren auch über `TrainedCandidatePolicy`. Weitere CUDA-Prüfungen decken einzelne und gruppierte Beobachtungen, Gradienten aller zusätzlichen Eingabefelder sowie maskierte Auffüllwerte ab. Dies bestätigt die technische Anbindung, nicht eine bessere Steuerungsqualität.

Die Prüfungen wurden lokal ausgeführt. Vorhandene Modelle wurden nicht überschrieben; Schema-1-Modelle werden weiterhin nicht als Schema 2 geladen.

## Schritt 7: Fachliche Feldbeschreibung statt manueller Merkmalsauswahl

Die drei obersten Gruppen bleiben erhalten. Die bisher von Hand ausgewählten und berechneten Merkmale werden jedoch durch eine systematische Kodierung der beschriebenen Quellfelder ersetzt. `ObservationSchema.py` beschreibt die fachlichen Datentypen und ihre Beziehungen; `RLObservationEncoder.py` wendet diese Beschreibung an. Ein Quellfeld wird damit nicht nur dann berücksichtigt, wenn eine eigene Dispatching- oder Zustandskennzahl dafür programmiert wurde.

| Gruppe | Aktuelle fachliche Quelle |
| --- | --- |
| `context` | Entscheidungskontext mit Zeit und `PolicyObservation.current_object_id`; die Objektkennung verweist auf die entsprechende Objektzeile. |
| `entities.objects` | Die Datensätze in `simulation_object_states_by_id`, einschließlich ihrer beschriebenen verschachtelten Felder. |
| `entities.stores` | Eindeutig über `store_id` bezeichnete physische Stores. Wiederholte Storebeschreibungen werden als Verweise zugeordnet. |
| Konfigurationstabellen unter `entities` | Produkte, Werkzeuge, Operationen, Maschinen, Korridore, Layouts, Aufträge und Szenarien aus `configuration_model`. |
| `entities.configuration_maxima` | Die im Konfigurationsmodell bereitgestellten Maximalwerte als eigene Datenzeile. |
| `entities.selected_actions` | Bereits gewählte Aktionen aus `DecisionRequest.selected_actions`, mit Zielobjekt, Aktionstyp und beschriebenem Payload. |
| `candidates.features`, `candidates.mask` | Die angebotenen Datensätze aus `DecisionRequest.candidates` und ihre Zeilenmaske. |

Die Feldbeschreibung umfasst Zahlen, Wahrheitswerte, Zustände, Referenzen, Datensätze, Listen und ID-Mappings. Sie legt auch die Reihenfolge der erzeugten Zahlen fest. Referenzen verwenden die bekannten Konfigurations- und Simulationskennungen; Listen behalten ihre Reihenfolge und Zuordnung. Das Modell bekommt keine unverarbeiteten Python-Objekte oder Text-Dictionaries.

Diese Implementierung berechnet keine eigene Dringlichkeit, keinen Ersatzabstand zu einem Zielstore und keine ausgewählten Produktionsquoten mehr. Beispielsweise bleiben aktuelle Zeit und Jobdeadline ihre Quellwerte; ihr Zusammenhang muss aus den Eingaben gelernt werden. Ebenso werden ausdrücklich gelieferte Aktions-Payloads nicht durch eine aus dem vorherigen Jobzustand abgeleitete vermutete Route ersetzt.

Ein unbekanntes Quellfeld wird mit seinem Feldpfad gemeldet. Seine fachliche Beschreibung muss ergänzt werden, bevor damit trainiert werden kann. Damit können neue Bridge-Felder nicht unbemerkt aus der Netzeingabe verschwinden. Die Beschreibung bleibt erforderlich: Sie erklärt den Datentyp und die Bedeutung von Referenzen, statt beliebige Werte automatisch zu erraten.

Fehlendes Feld, ausdrücklich gesetztes `None`, `False` und der Zahlenwert `0` bleiben unterscheidbar. Masken trennen belegte Zeilen von Auffüllplätzen; ein leerer Store bleibt eine belegte Storezeile. Die Kapazitäten und das Schema werden vor dem Training festgelegt und mit dem Modell gespeichert. `max_jobs` begrenzt die beschriebenen Joblisten. Die frühere manuelle Werkzeugpaar-Merkmalstabelle und ihr Parameter `max_machine_tools` entfallen; Werkzeuglisten und Restlebensdauern stehen nun in ihren beschriebenen Quellfeldern.

Der Actor liest die Zahlenfelder und verwendet die vom Schema beschriebenen Referenzen, um das aktuelle Objekt und zugehörige Kandidatenobjekte gezielt zuzuordnen. Er erhält dadurch keine zweite, separat zusammengesetzte Objektkopie im Kontext. Seine Netzeingabe, das Speicherformat und die Referenzmetadaten müssen dieselbe Feldbeschreibung verwenden.

Das aktuelle Beobachtungs- und Checkpointformat hat Version `3`. Modelle aus Version `1` oder `2` werden nicht stillschweigend umgerechnet und müssen neu trainiert werden. REINFORCE-Lernregel, CUDA-Vorgabe und Salabim-Ausführung bleiben unverändert.

Die Vollständigkeitsprüfung bezieht sich auf die beschriebenen fachlichen Quellfelder, nicht auf beliebige interne Attribute der Salabim-Komponenten. Technische Ereigniskennungen und Zustandsversionen sind ausdrücklich abgegrenzt. Skalierung und `float32` sind nicht verlustfrei; das Netz kann Informationen bei seiner Merkmalsbildung zusammenfassen. Nicht beobachtete Restdauern oder künftige Zufallswerte werden nicht ergänzt. Die bisherigen Testberichte gehören zu den jeweils dort bezeichneten älteren Schemata und belegen noch kein Training oder keine Qualitätsverbesserung mit Schema 3.

### Prüfungen von Schema 3

Der Feldabgleich mit den Observern umfasst alle 40 Job-, 41 Hauptroboter-, 45 Korridorroboter- und 39 Maschinenfelder einschließlich des Bridge-Merkmals `is_waiting_for_action`. Hinzu kommen sämtliche 13 Storefelder, 17 Jobzusammenfassungsfelder und 28 erzeugten Payload-Felder. Die Konfigurationstabellen verwenden die ursprünglichen Quellfelder. Die vereinigte Objekttabelle beschreibt 113 unterschiedliche Feldnamen, keine Auswahl berechneter Dispatching-Merkmale.

Prüfungen unterscheiden fehlendes Feld, `None`, `False`, `0` sowie Unendlich von endlichen Zahlen. Gezielte Änderungen an Rohfeldern erreichen die Zahlenfelder; unbekannte Eigenschaften in Objekt, Konfiguration, Store und Payload werden abgewiesen. 80 echte externe Entscheidungen aus `example-5.py` wurden mit dem neuen Eingabeformat geprüft. Ein zusätzlicher Diagnoseversuch mit starrer Wahl von Kandidat 0 lief in das bestehende Antwortzeitlimit; er ist kein Nachweis einer erfolgreichen Steuerung.

Der separate produktive Trainingsweg mit zwei Worker-Prozessen beendete dagegen zwei vollständige Episoden regulär: 1.572 Entscheidungen, 24 Adam-Schritte und kein Sicherheitsabbruch. 60 Parametertensoren änderten sich. Speichern/Laden erhält Gewichte, Eingabeformat, Referenzmetadaten und Logits exakt; die geladene Policy wählt gültige Kandidaten und liefert auch über die Simulation-Policy einen Aktionssatz für 43 wartende Objekte. CUDA-Prüfungen decken Einzel-/Batchaufrufe, Gradienten der Eingaben, maskierte Auffüllwerte und die Ablehnung älterer Checkpoints ab. Das bestätigt die technische Anbindung, keine bessere Produktionssteuerung.

Die dichtere Eingabe benötigt in diesem Beispiel 639.397 Byte je Beobachtung ohne zusätzliche Trainingskopien. Der Funktionstest verwendete ausdrücklich `--buffer-size 3000`; die automatische Worst-Case-Kapazität ist nicht auf jedem Rechner speicherverträglich. Vorhandene Modelle wurden nicht überschrieben und keine Dateien gepusht.

## Schritt 8: Pflichtfelder, erlaubtes None und echte Jobzähler (Schema 4)

Dieser Schritt ist historisch. Die hier beschriebene Entfernung der beiden Restanzahlfelder wurde in Schritt 9 zurückgenommen und durch eine gemeinsame Routenberechnung ersetzt.

Der erneute Abgleich zeigte zwei irreführende Beobachtungsfelder: `remaining_operation_count` war bei vorhandenem Job stets `None`; `remaining_machine_count` bezeichnete nur, ob eine Maschine ausgewählt war (`0` oder `1`). Beide Felder entfallen. Es existiert keine gespeicherte, fest gewählte vollständige Produktionsroute, aus der eine eindeutige Restanzahl gelesen werden könnte. Eine neue Routenschätzung wird deshalb nicht erfunden. Die vorhandenen Kennungen der gewählten Operation und Maschine bleiben erhalten.

Die tatsächlichen Jobzähler `defect_count`, `rework_count` und `scrap_count` werden aus `SimOrderJob` in die Jobbeobachtung und die Jobzusammenfassungen übernommen. Sie zählen Ereignisse am jeweiligen Job; ein Job kann mehrere Defekte oder Nacharbeiten haben. Es handelt sich nicht um heuristische Scores oder zusätzlich erfundene Produktionsziele.

Die Feldbeschreibung unterscheidet nun Pflichtfelder, optionale Felder und Felder mit ausdrücklich erlaubtem `None`. Standardmäßig muss ein Feld vorhanden und nicht `None` sein. `optional=True` erlaubt das Fehlen, `nullable=True` erlaubt `None`. Ein unbekanntes zusätzliches Feld, ein fehlendes Pflichtfeld oder ein unzulässiges `None` wird mit seinem Feldpfad gemeldet. Die gemeinsame Objekttabelle besitzt auch Spalten anderer Objekttypen; für die Pflichtfeldprüfung wird deshalb zusätzlich die Beschreibung des konkreten Job-, Roboter- oder Maschinentyps verwendet. Leere Auffüllzeilen werden nicht wie reale Objekte behandelt.

Fachlich berechtigtes `None` bleibt erhalten, beispielsweise bei noch nicht gewählter Maschine oder noch nicht gesetztem Terminstatus. Fehlend, `None`, `False`, `True` und Zahlenwert `0` bleiben numerisch unterscheidbar. Die Beschreibungen werden weiter ausdrücklich im Schema gepflegt; sie werden nicht automatisch aus beliebigen neuen Python-Attributen abgeleitet.

Artefaktkontext und Monte-Carlo-Checkpoint verwenden Version `4`. Dreamer speichert ebenfalls `input_schema_version = 4`; alte Dateien ohne diesen aktuellen Eingabestand werden nicht als kompatible Netze geladen. Vorhandene Netzdateien werden nicht umgeschrieben. Modelle aus Schema 3 und älter müssen für das geänderte Format neu trainiert werden.

Die synthetische Prüfung des Schreibers deckt Pflichtfeldfehler, verbotenes `None`, zulässiges Fehlen beziehungsweise `None`, verschachtelte Records, Listenausfüllplätze und Mapping-Werte ab. Eine reine Feldnamenliste behält ihre bisherige Namensprüfung. Diese technischen Prüfungen belegen noch keine bessere RL-Steuerung oder vollständige Abdeckung sämtlicher interner Simulationsattribute. Die in Schritt 7 protokollierten Trainings- und Speicherzahlen gehören weiterhin zu Schema 3.

Zusätzlich wurden kleine verschachtelte Monte-Carlo- und Dreamer-Netze auf CUDA mit Schema-4-Kennzeichnung gespeichert und erneut geladen. Alle Parametertensoren blieben exakt gleich; Vorhersagen lieferten gültige Kandidaten. Ein Monte-Carlo-Checkpoint mit Version `3`, ein Dreamer-Checkpoint ohne aktuelle Eingabeversionskennung und ein Artefaktkontext mit Version `3` wurden ausdrücklich abgewiesen. Diese Kompatibilitätsprüfung verändert keine vorhandenen Netzdateien.

Ein vollständiger Example-5-Lauf mit Seed `3` und zufälliger Nicht-Warteauswahl endete nach 453 externen Entscheidungen regulär. Der heuristische Evaluator war dabei absichtlich gesperrt und wurde nicht aufgerufen. Beobachtet wurden unter anderem Defekt, Ausschuss, Werkzeugmontage und Bearbeitung; sämtliche tatsächlich angefragten Beobachtungen erfüllten die neuen Feldregeln. Gegenproben mit entferntem `general_state` und mit `general_state=None` wurden am konkreten Feld zurückgewiesen. Leere Warte-Payloads und das ausdrückliche Löschen der Route bei Ausschuss sind dagegen erlaubt; eine unvollständige Freigabe oder eine Nacharbeit ohne ausgewählte Maschine wird abgewiesen.

Zusätzlich durchliefen die normalen Trainingsbefehle mit Schema 4 je zwei bewusst auf vier Entscheidungen begrenzte Episoden in zwei Simulationsprozessen. Monte Carlo führte einen Adam-Schritt aus und speicherte `model.pt`; Dreamer führte Sammlung, Weltmodell-Update, zurückgehaltene Prüfung und Imagination-Update aus und speicherte `model.zip`. Berichte liegen in `rl_runs/encoder_contract4_monte_carlo_20261118` und `rl_runs/encoder_contract4_dreamer_20261118`. Die begrenzten Trainingsproben sind Funktionstests und kein Nachweis einer guten Steuerung. Feld- und Datentypregeln ersetzen außerdem keine vollständige formale Prüfung aller denkbaren widersprüchlichen Zustandskombinationen.

## Schritt 9: Restangaben je möglicher Route (Schema 5)

Dieser Schritt ist historisch. Seine zusätzlichen zusammenfassenden Restanzahlfelder werden in Schritt 10 entfernt; die genauen Anzahlen je Route bleiben erhalten. Die nachfolgenden Prüfungen und Speicherzahlen gehören zum damaligen Schema 5.

`remaining_operation_count` und `remaining_machine_count` sind wieder vorhanden. Der ActionGenerator bereitet vor der Policy-Auswahl für jeden Job alle technisch möglichen Rest-Routen auf. Die Bridge liefert sie unter `remaining_routes_by_job_id`; damit erhalten Heuristik und RL dieselben vorbereiteten Angaben, ohne den heuristischen Evaluator aufzurufen. Die bisherigen Bewertungsformeln des Evaluators lesen diese beiden Felder nicht. Durch diese Korrektur werden weder ihre Gewichte noch ihre Formeln geändert.

Jede Route enthält ihre `operation_sequence`, `machine_sequence` und beide Restanzahlen. Die Anzahlen sind die Längen der jeweiligen Folgen. Maschinen werden als Einsätze gezählt, nicht als unterschiedliche physische Maschinen. Wiederholte Verwendung einer Maschine zählt deshalb mehrfach. Bereits gewählte nächste Schritte werden berücksichtigt; eine laufende Operation zählt bis zum tatsächlichen Ergebnisabschluss noch zur verbleibenden Folge. Nacharbeit enthält die Wiederholung der defektverursachenden Operation und die danach nötige Restfolge, nicht nur einen pauschalen Einzelschritt.

Ein gemeinsamer Einzelwert am Job, an seiner Zusammenfassung beziehungsweise am transportierenden oder bearbeitenden Objekt wird nur gesetzt, wenn alle möglichen Rest-Routen dieselbe Länge haben. Unterschiedliche Längen bleiben pro Route sichtbar; sie werden nicht auf ein willkürliches Minimum reduziert. Der Einzelwert ist dann `None`. Auch ein unfertiger Job ohne technisch mögliche Produktionsfolge hat keinen bekannten Restanzahl-Einzelwert. Für abgeschlossene, als Ausschuss markierte oder herabgestufte Jobs und für ein Objekt ohne aktuellen Job ist die Restanzahl `0`. Technische Routenmöglichkeiten sind keine Zusage unmittelbarer Maschinen- oder Pufferverfügbarkeit.

Der Encoder übernimmt die Routendaten einmal in die kanonische Entitätstabelle `routes` mit der jeweiligen Jobkennung. Vollständige Folgen werden nicht zusätzlich in jede Jobsummary oder Storezeile kopiert. `max_routes` begrenzt die gesamte Routentabelle, `max_route_steps` die Länge einer Folge. Beide Kapazitäten werden aus der Konfiguration ermittelt; überschüssige Routen oder Schritte werden nicht abgeschnitten. Die bisherigen Pflichtfeld- und None-Regeln bleiben erhalten.

Die Angabe „einmal“ betrifft die Datenanordnung in einer aktuellen Netzeingabe, nicht eine einmalige Berechnung am Simulationsanfang. Die Bridge verwendet bei den mitgelieferten Policies deren konkrete ActionGenerator-Instanz; auch die geladene neuronale Policy stellt dafür den Generator ihrer Simulationsanbindung bereit. Die Routenaufbereitung und die Place-Erzeugung greifen auf dieselben berechneten Grundrouten zurück. Identische Abfragen für Produktzustand, Zielprodukt und Layout beziehungsweise eine Nacharbeitsoperation werden nur innerhalb des aktuellen Snapshots wiederverwendet. Beim nächsten Snapshot wird dieser Berechnungsstand verworfen. Eine bereits gewählte nächste Operation und Maschine kann die Restfolgen einschränken, ohne die für die Aktionserzeugung benötigten Grundalternativen zu löschen. Zielpuffer-, Kapazitäts- und weitere aktuelle Aktionsprüfungen bleiben in der Place-Erzeugung. Dies ergänzt keine weitere Netztabelle und ändert das Schema-5-Eingabeformat nicht.

Für Example 5 sind die ermittelten Kapazitäten `max_routes = 3024` und `max_route_steps = 3`; die Routentabelle hat die Form `(3024, 37)`. Die gesamte leere Eingabe umfasst einschließlich Masken `1.180.853` Byte. Bei `40000` Pufferplätzen sind das allein rund `47.2 GB` für Beobachtungen, ohne zusätzliche Kopien oder Worker. Die frühere Angabe `639.397` Byte in Schritt 7 gehört ausdrücklich zum damaligen Schema 3. Die normale Routensuche lässt keinen wiederholten Produktzustand innerhalb einer Folge zu; ausdrücklich gewählte Nacharbeit wird gesondert aus dem Eingangsprodukt der defektverursachenden Operation aufgebaut.

Artefaktkontext, Monte-Carlo-Checkpoint und Dreamers gespeicherte Eingabeversionskennung verwenden nun Version `5`. Dateien aus Schema 4 und älter werden nicht umgeschrieben oder als passend ausgegeben; für die erweiterte Netzeingabe ist ein neues Training notwendig. Die zusätzlichen Routendaten ändern die Eingabegröße. Ein Geschwindigkeitsgewinn oder eine bessere Steuerungsqualität ist dadurch nicht belegt. Die Funktionstests aus den vorherigen Schritten bleiben ausdrücklich Tests der jeweils damaligen Version.

Kleine verschachtelte Monte-Carlo- und Dreamer-Netze wurden auf CUDA mit Version `5` gespeichert und wieder geladen. Alle Parametertensoren blieben exakt gleich; die deterministische Vorhersage blieb ebenfalls gleich. Temporär erstellte Version-4-Kopien beider Checkpointarten und ein Artefaktkontext mit Version `4` wurden ausdrücklich abgewiesen. Die temporären Prüfdateien wurden anschließend entfernt; bestehende Modelle blieben unverändert.

### Gemeinsame Routenabfragen für Place und Beobachtung

Die doppelte Grundberechnung bei Snapshot-Aufbereitung und anschließender Place-Erzeugung ist zusammengeführt. Die Bridge verwendet den Generator der jeweiligen Policy; auch die geladene RL-Anbindung und die Heuristik-Factory reichen dieselbe Generatorinstanz weiter. `_operation_machine_routes()` stellt innerhalb eines Snapshots die gemeinsame Abfrage für Produktzustand, Zielprodukt, Layout und gegebenenfalls Nacharbeitspräfix bereit. Der nächste Snapshot setzt diesen Bestand zurück. Es wird keine Route am Simulationsanfang festgeschrieben. Die kontextabhängigen Projektionen und die bestehenden Place-Kapazitäts-/Verfügbarkeitsprüfungen bleiben erhalten.

Ein Vergleich von 16 Main-/Korridor-Place-Fällen einschließlich gespeicherter Auswahl, Nacharbeit, Terminalzuständen und vollen Puffern ergab identische Aktionslisten und Reihenfolgen zum vorherigen Stand. Ein vollständiger RL-Umgebungslauf mit Seed `3` endete nach 453 Entscheidungen regulär; bei 353 Place-Aufrufen wurden keine Operations- oder Maschinenfolgen erneut berechnet. Der vollständige Heuristiklauf mit Seed `101` enthielt 159 Place-Aufrufe ohne erneute Grundberechnung und lieferte sämtliche Produktionskennzahlen exakt wie die gespeicherte Vergleichsbasis. Ein neuer Snapshot berücksichtigt eine geänderte Maschinenkonfiguration auch bei derselben Modellreferenz. Direkte Aufrufe ohne vorbereiteten Snapshot berechnen weiterhin frisch.

Explizite Nacharbeit bleibt auch bei einer Qualitätsoperation mit gleichem Eingangs-/Ausgangsprodukttyp ein erforderlicher Schritt. Die automatische Kapazitätsberechnung berücksichtigt diesen Präfix: Eine synthetische Qualitätsoperation auf zwei möglichen Maschinen ergab zwei Rest-Routen und passende Kapazität `2` bei einem Schritt. Die Example-5-Eingabeformen und Schema-Version `5` bleiben unverändert. Diese Prüfungen belegen die Wiederverwendung und Verhaltensgleichheit, nicht einen gemessenen Gesamtgeschwindigkeitsgewinn.

## Schritt 10: Restanzahlen ausschließlich je Route (Schema 6)

Die zusätzlichen Felder `remaining_operation_count` und `remaining_machine_count` entfallen aus der Jobbeobachtung, aus Jobzusammenfassungen sowie aus den Beobachtungen von Robotern und Maschinen. Damit verschwinden auch ihre Kopien in Store-Zusammenfassungen. Die zusammenfassenden Werte waren aus den bereits vorhandenen Routendaten ableitbar und wurden von den bisherigen heuristischen Bewertungsformeln nicht gelesen.

Jede einzelne Route behält dagegen ihre `operation_sequence`, `machine_sequence` und beide genauen Restanzahlen. Die Bridge liefert weiterhin `remaining_routes_by_job_id`; der Encoder bildet diese Daten weiterhin in `entities["routes"]` ab. Zwei mögliche Wege mit zwei und drei Operationen behalten somit jeweils die Zahl `2` beziehungsweise `3`, ohne ein zusätzliches gemeinsames Feld mit `None` am Job. `remaining_machine_count` zählt unverändert Maschineneinsätze, nicht unterschiedliche physische Maschinen.

Für die Restangaben bereitet der ActionGenerator nur noch die Routendaten vor. Die Bildung gemeinsamer Einzelwerte und deren rekursive Übernahme in Objekt- und Storebeobachtungen entfallen. Die Routenabfragen bleiben pro Snapshot mit der Place-Erzeugung geteilt; diese Änderung legt keine Route fest und entfernt keine technisch mögliche Alternative.

Das geänderte Eingabeformat verwendet Schema `6` im Artefaktkontext, im Monte-Carlo-Checkpoint und in Dreamers gespeicherter Eingabeversionskennung. Vorhandene Dateien aus Schema 5 und älter bleiben unverändert gespeichert, werden aber nicht als passend zum neuen Format geladen. Für Schema 6 ist ein neues Training erforderlich. Die früheren Speicher- und Trainingsangaben dieses Dokuments sind keine Messwerte oder Funktionstests des neuen Formats.

Der Alt-/Neu-Vergleich über 64 echte Example-5-Entscheidungen ergab identische Routen, angebotene Aktionen und sämtliche beibehaltenen Zahlenfelder. Die entfernten Zusammenfassungsfelder fehlen auch in verschachtelten Job- und Storebeobachtungen. Ein zusätzlicher Fall mit Rohteil B und Ziel Gehäuse behält Restfolgen mit zwei und drei Operationen samt ihren genauen Anzahlen.

Kurze CUDA-Funktionstests mit jeweils zwei auf zwei Entscheidungen begrenzten Episoden prüften Monte Carlo und Dreamer einschließlich Lernschritten, Speichern und Laden. Die gespeicherten Gewichte blieben beim erneuten Laden exakt gleich; Schema-5-Kontexte und alte Eingabeversionskennungen wurden abgewiesen. Die vorübergehenden Prüfdateien wurden entfernt, vorhandene Netzstände nicht verändert. Diese begrenzten Tests belegen die Anbindung, keine verbesserte Steuerungsqualität.

Die Example-5-Beobachtung benötigt mit Schema 6 einschließlich Masken `1.143.813` Byte. Die Tabellenformen sind `objects (43, 1597)`, `stores (35, 2609)` und weiterhin `routes (3024, 37)`. Schon 40000 Beobachtungen benötigen damit allein etwa `45,75 GB`; zusätzliche Kopien und Worker sind darin nicht enthalten. Die automatische große Pufferkapazität bleibt deshalb eine Speichergefahr; die Funktionstests verwendeten ausdrücklich einen kleinen Puffer.

## Schritt 11: Direkte Dictionaries als Feldbeschreibung

Die Schema-Schreibweise verzichtet auf die zusätzlichen `kind`-Hüllen und die Konstruktorfunktionen `number()`, `boolean()`, `ref()`, `enum()`, `record()`, `sequence()`, `mapping()`, `reference_set()`, `product_state()`, `location()`, `nullable()`, `optional_fields()` und `table()`. Die Zusammenführung bereits vorhandener Feldgruppen mit `merge_fields()` bleibt erhalten.

Stattdessen stehen Zahlen als `float`, Wahrheitswerte als `bool` und erlaubte Textzustände als Tupel im Dictionary. `{"id_from": "machines"}` beschreibt eine Maschinenkennung; `special_values` ergänzt die besonderen Produktzustände. Verschachtelte Feld-Dictionaries ersetzen `record()`. `items` und `max_length` beschreiben Listen, `keys_from` und `values` die Dictionaries mit ID-Schlüsseln und `members_from` eine ungeordnete ID-Sammlung. Ein `value`-Wrapper mit `allow_none` beziehungsweise `allow_missing` bewahrt die Bedeutung von `None` und fehlenden Feldern einschließlich ihrer fachlichen Erklärung.

`FieldEncoder` liest diese Beschreibung direkt. `columns()` benennt weiterhin die Zahlenplätze, `width()` liefert deren Anzahl und `encode()` kodiert die tatsächlichen Werte. `references()` bleibt für die Zuordnung der ID-Felder zu den passenden Entitätsdaten im Monte-Carlo-Netz erhalten. Es werden keine Quellfelder, Zustände, Routen oder Netzbezüge allein wegen dieser Schreibweisenänderung entfernt.

Der eigene Alt-/Neu-Vergleich prüfte 44 bisherige Schemakonstanten sowie 402 gültige und fehlerhafte Eingabefälle über 28 Feldgruppen einschließlich zusätzlicher Struktur-Sonderfälle. Spaltennamen, Breiten, ID-Zuordnungen, Fehlerklassen und Fehlermeldungen blieben gleich; die gültigen Zahlenarrays wurden byteweise verglichen. Bei 128 echten Example-5-Beobachtungen auf zwei Seeds und vier weiteren Beobachtungen nach dem abschließenden Strukturcheck waren alle Zahlenarrays, Masken, Gymnasium-Spaces und das Netzschema ebenfalls gleich. Der kanonische Schema-6-Export ist unverändert und JSON-fähig.

Auf CUDA wurden identische Monte-Carlo-Logits für alte und neue Eingaben, ein Rückwärtslauf mit Adam-Schritt und ein Gewichts-Speicher-/Ladevergleich geprüft. Ein Schema-6-Checkpoint mit bisherigen Eingabemetadaten ließ sich laden, erneut speichern und mit identischen Gewichten wieder laden. Bei Dreamers Inferenznetz waren Aktionswahl und rekurrenter Zustand vor und nach der Eingabeumstellung identisch; auch dessen Gewichte ließen sich unverändert wieder laden. Diese begrenzten Funktionstests sind kein neues vollständiges Training, kein Qualitätsnachweis und keine Laufzeitmessung. Temporäre Prüfdateien werden nicht Teil des Projekts.

## Schritt 12: Echte Nullwerte bei Anzahlen und Kapazitäten

`_configuration_count()` gibt die Anzahl unterschiedlicher Objektnamen zurück, auch `0`. `_route_capacities()` liefert die benötigte Routenzahl und die maximale Routenlänge ohne künstliches `max(1, ...)`. Leere Operationsfolgen zählen nicht als Route; Aufträge mit Stückzahl `0` tragen keine Routen oder Routenschritte bei.

Die übrigen Objekt-, Job- und Konfigurationskapazitäten werden ebenfalls nicht mehr auf `1` angehoben. Encoder und Artefaktkontext erlauben nichtnegative Tabellen- und Listengrößen. Tabellen ohne Einträge und ihre Masken besitzen tatsächlich `0` Zeilen. Da Gymnasiums `MultiBinary` keine Länge `0` zulässt, verwendet nur eine solche leere Maske eine leere `int8`-Box. Positive Tabellengrößen behalten ihr bisheriges Format. Der Monte-Carlo-Actor verarbeitet leere Tabellen ohne ungültige Maximumsbildung; ihre Zusammenfassungen und fehlenden Referenzbeiträge sind null. Dreamers flache Verarbeitung unterstützt sie bereits.

Ein tatsächlicher Main-Roboter, angebotene Warte-/Ablageaktionen und der einzelne Datensatz für Konfigurationsmaxima bleiben echte Daten, keine Auffüllobjekte. Eine aktive Aktionswahl und ein Trainingslauf benötigen weiterhin mindestens einen Kandidaten beziehungsweise positive Trainingsparameter. Schutz vor Division durch null bleibt ebenfalls erhalten; er verändert keine Objektanzahl.

Geprüft wurden leere Konfigurationstabellen, keine Routen und keine Routenschritte, Aufträge mit Stückzahl `0`, Ablehnung negativer Kapazitäten und die Metadatenprüfung. Ein echter Salabim-Lauf ohne Maschinen, Werkzeuge und Operationen endete nach sechs RL-Entscheidungen regulär; dieselbe Umgebung absolvierte mit einem Worker einen Tianshou-Lernlauf mit zwei Adam-Schritten auf CUDA. Für diesen technischen Test wurden explizite positive Bewertungsreferenzen vorgegeben; eine automatische Baseline-Kalibrierung für Zeitkennzahlen mit Wert `0` wurde dadurch nicht geändert. Monte-Carlo-Vorhersagen, gruppierte Eingaben, Rückwärtslauf und Speichern/Laden mit Nullkapazitäten wurden geprüft. Dreamers CUDA-Prüfungen umfassten Vorhersage, Weltmodell- und Imagination-Update sowie endliche Prüfkennzahlen bei leeren Tabellen. Das sind technische Funktionstests, kein Nachweis besserer Steuerungsqualität oder Laufzeit.

Die früheren `max(1, ...)`-Formeln in den historischen Abschnitten beschreiben den damaligen Stand, nicht die jetzige Berechnung. Schema 6 und die Eingabegrößen von `example-5.py` bleiben unverändert. Vorhandene Modelldateien werden nicht umgeschrieben.

## Schritt 13: Gespeicherte Feldbeschreibung ohne alte `kind`-Hüllen

Die in Schritt 11 zunächst beibehaltene Umwandlung in das alte Feld-Exportformat entfällt. `_describe_field()` und `_describe()` sind entfernt. `_schema_for_storage()` macht nur noch die vorhandenen Dictionaries speicherbar: Die Python-Typen `float` und `bool` werden zu den Textnamen `"float"` und `"bool"`, Tupel zu Listen. Verschachtelte Felder, ID-Verzeichnisse, Listenbeschreibungen und None-/Missing-Erklärungen bleiben in ihrer direkten Struktur erhalten. Die gespeicherte Feldbeschreibung trägt die Kennzeichnung `description_format = "plain_dict"` und enthält keine `kind`-Einträge.

Die Metadatenprüfung vergleicht nicht nur Dictionary-Werte, sondern auch deren Reihenfolge über die geordnete JSON-Darstellung. Damit wird eine veränderte Spaltenreihenfolge weiterhin erkannt. Ältere Feldbeschreibungen ohne die aktuelle Kennzeichnung werden mit einer Meldung zum Metadatenformat abgewiesen; eine automatische Altformat-Konvertierung wird nicht hinzugefügt.

Die Zahlenkodierung, Kapazitätsberechnung, Encoderklasse, Gymnasium-Spaces, Netzschema und Gewichte werden nicht verändert. Deshalb bleiben die numerische Eingabeversion und die getrennten Checkpointformate bei Version `6`. Die separate Speicherung von Gymnasium-Spaces im Monte-Carlo-Modell ist keine fachliche Feldbeschreibung und bleibt unverändert. Vorhandene Modelldateien werden nicht umgeschrieben. Eine andere Metadaten-Schreibweise allein erfordert keine neuen Netzgewichte; zum Laden müssen die Metadaten jedoch weiterhin tatsächlich zum Modell passen.

Geprüft wurden JSON-Speicherung und -Rundlauf, die direkte Feldstruktur ohne `kind` sowie Annahme aktueller und Ablehnung alter oder veränderter Metadaten. Bei acht echten Example-5-Beobachtungen mit Seed `101` waren sämtliche Zahlenarrays einschließlich Masken byteweise identisch; Spaltennamen, Gymnasium-Spaces und Netzschema hatten ebenfalls identische Prüfsummen. Die Kapazitätsfunktionen und die gesamte Encoderklasse blieben im Quellvergleich unverändert. Es wurde dafür kein neues Training durchgeführt.

## Historische Snapshot-Tabellen vor Schema 2

Die folgenden Tabellen bewahren den Quellenabgleich aus den Schritten 1 bis 5. Ihre Aussagen wie „fehlt“, frühere Spaltennamen und Größen beziehen sich auf den damaligen flachen Encoder. Die damalige Gruppierung steht in Schritt 6, die schemaorientierte Kodierung in Schritt 7, die Pflichtfeldregeln in Schritt 8 und die Rest-Routen in den Schritten 9 und 10.

### Wie die historischen Tabellen zu lesen sind

- **Enthalten:** Der Encoder stellt die Angabe als Zahl, Kennung oder Zustandsmerkmal dar.
- **Abgeleitet:** Statt des ursprünglichen Feldes wird eine daraus berechnete Angabe verwendet.
- **Teilweise:** Nur bestimmte Fälle oder ein Teil der Information erreichen das Netz.
- **Fehlt:** Keine ausdrückliche Darstellung dieser Information vorhanden.
- **Doppelte Quelle:** Derselbe Sachverhalt kommt an anderer Stelle im Snapshot vor und wird dort gelesen.
- **Technik/Platzhalter:** Keine zusätzliche fachliche Information, die automatisch als neues Netzmerkmal übernommen werden sollte.

Eine Kennung bezeichnet ein Objekt, enthält aber nicht dessen Eigenschaften oder Beziehungen. Eine Maschinenkennung sagt beispielsweise nicht ausdrücklich, zu welchem Korridor die Maschine gehört.

„Enthalten“ bedeutet außerdem nicht verlustfreie Speicherung: Zahlen werden skaliert und als `float32` verarbeitet. Das aktuelle Netz fasst Zeilen durch Mittelwert und Maximum zusammen und ordnet seit Schritt 4 passende Werkzeug- und Storezeilen sowie seit Schritt 5 passende Operationszeilen zusätzlich gezielt pro Kandidat zu. Auch vollständigere Encoderfelder allein garantieren deshalb keine vollständige Zustandsdarstellung im Netz oder bessere Ergebnisse.

## Quellen des Abgleichs

- [InterfaceTypes.py](sources/SpineML/SimulationInterface/InterfaceTypes.py): erzeugte Zustands- und Konfigurationsfelder.
- [SimulationBridge.py](sources/SpineML/SimulationInterface/SimulationBridge.py): äußerer Snapshot und Aktionsverteilung.
- [RLObservationEncoder.py](sources/SpineML/Control/RLPolicy/Shared/RLObservationEncoder.py): tatsächlich gelesene und ausgegebene Merkmale.
- [ActionGenerator.py](sources/SpineML/Control/ActionGeneration/ActionGenerator.py): angebotene Aktionen und ihre Payloads.
- [MonteCarloPolicy.py](sources/SpineML/Control/RLPolicy/MonteCarlo/MonteCarloPolicy.py): nachfolgende Verarbeitung im Actor.

## Äußerer Snapshot und Entscheidungsanfrage

| Quelle/Feld | Aktuelle Darstellung |
| --- | --- |
| `time` | Enthalten: skalierte Simulationszeit; Grundlage für Restzeiten und Defektalter. |
| `state_version` | Technik: Die Bridge verwendet sie für die Gültigkeitsprüfung einer Entscheidung, nicht der Encoder als Netzmerkmal. |
| `simulation_object_states_by_id` | Teilweise: eine Objektzeile pro registriertem Job, Roboter und Maschine; Details siehe unten. |
| `configuration_model` | Teilweise: Eigenschaften werden bei Objekt-/Kandidatenbezügen nachgeschlagen; seit Schritt 4 zusätzlich Werkzeugdaten aller erlaubten Paare aktiver Maschinen, seit Schritt 5 sämtliche gelieferten Operationskanten in `operations`. Weitere Konfigurationsgruppen sind nicht vollständig als Tabellen dargestellt; vollständige Pfadpläne werden nicht vorbelegt. |
| `policy_trigger_event_ids` | Technik: fortlaufende Ereigniskennungen werden nicht encodiert. |
| `policy_trigger_sender_ids` | Fehlt: Absender der Änderungen nicht ausdrücklich dargestellt. Nicht mit dem gerade entscheidenden Objekt gleichsetzen. |
| `PolicyObservation.current_object_id` | Enthalten: Kontextkennung und Kennzeichen `is_current_object` in der Objektzeile. Liegt außerhalb des Snapshots. |
| `DecisionRequest.candidates` | Teilweise: Kandidatenzeilen, Aktionstyp und ausgewählte Payload-Angaben. |
| `DecisionRequest.selected_actions` | Teilweise: Anzahl, bereits bediente Objekte und für Pick reservierte Jobs. Andere bereits gewählte Aktionstypen und Payload-Inhalte fehlen. |

## Gemeinsame Objektfelder

Diese Angaben kommen in den vier Objektbeobachtungen vor. Die Bridge ergänzt außerdem `is_waiting_for_action`.

| Felder | Aktuelle Darstellung |
| --- | --- |
| `object_type` | Enthalten: vier getrennte Typmerkmale. |
| `object_id` | Enthalten über den identischen Schlüssel in `simulation_object_states_by_id`; bei Maschinen zusätzlich für die bereits getroffene Auswahl verwendet. |
| `time` | Doppelte Quelle: Der Encoder liest die gemeinsame Snapshot-Zeit. Die aktuelle Bridge erstellt die Objektzeiten zum selben Zeitpunkt. |
| `is_waiting_for_action` | Enthalten: Objektmerkmal und Anteil wartender Objekte im Kontext. |

## Jobs: alle 39 Beobachtungsfelder

Die gemeinsamen Felder `object_type`, `object_id`, `time` sind oben beschrieben.

| Jobfelder | Aktuelle Darstellung |
| --- | --- |
| `job_id` | Enthalten: Jobkennung. |
| `number`, `order_id`, `quantity` | Fehlen als eigene Angaben. Eine Jobkennung ersetzt weder die Jobnummer noch die Auftragszugehörigkeit oder Auftragsmenge. |
| `layout_id`, `scenario_id`, `start_store_id` | Fehlen als ausdrückliche Jobzuordnungen. Der spätere Freigabekandidat kann den Startstore nennen. |
| `target_product_type_id`, `processing_product_type_id` | Enthalten: bestellter und aktuell vorhandener Produkttyp sind getrennte Kennungen. |
| `target_product_length`, `target_product_width`, `target_product_depth`, `target_product_weight` | Seit Schritt 2 enthalten als getrennte skalierte Jobmerkmale des bestellten Zielprodukts. Kandidatengewicht/-volumen beschreiben weiterhin unabhängig davon das aufgelöste Aktionsprodukt. |
| `earliest_start_time`, `latest_end_time` | Abgeleitet: Abstand zur aktuellen Zeit als `release_remaining` und `deadline_remaining`. |
| `released`, `downgraded`, `recovery_in_progress` | Enthalten: getrennte Zustandsmerkmale. |
| `downgrade_product_type_id` | Seit Schritt 2 enthalten als gespeicherte Produktkennung am Job (`job_downgrade_product_index`), unabhängig vom Produkt eines angebotenen Herabstufungskandidaten. |
| `queue_priority`, `defect_severity` | Enthalten: skalierte Zahlen. Fehlend und tatsächlich null sind dabei nicht ausdrücklich getrennt. |
| `processing_state` | Abgeleitet: besonderer Zustand `unconfigured` bzw. `defect`; normale Produktzustände über `processing_product_type_id`. |
| `general_state` | Enthalten für `intact`, `defect`, `scrap`, getrennt vom Produkttyp. |
| `due_state` | Enthalten für `on-time`, `late`. Nicht gesetzter Status ergibt beide Merkmale null. |
| `defect_detected_time` | Abgeleitet: Bekanntheitsmerkmal und nicht negatives Alter des Defekts. Kein eigener absoluter Zeitstempel; zukünftige Werte würden auf Alter null begrenzt. |
| `defect_operation_id`, `defect_machine_id` | Enthalten: Operation und Maschine des letzten Defekts als Kennungen. |
| `defect_operation_duration`, `defect_operation_consumed_life_units` | Nicht direkt aus diesen Jobfeldern gelesen. Seit Schritt 5 sind Dauer und Verbrauch aller konfigurierten Operationen in `operations` enthalten; die Defektoperationskennung steht am Job. Es gibt keine eigene Actor-Zuordnung dieser Tabelle zur Defektoperation jedes Jobs; Kandidaten können eine andere Operation beschreiben. |
| `defect_product_state_before`, `defect_product_state_target` | Enthalten: Produkt vor der Defektoperation und ihr erwartetes Ausgangsprodukt. |
| `defect_recovery_strategy` | Enthalten für Nacharbeit auf derselben/alternativen Maschine, Herabstufung und Ausschuss. |
| `completed_time` | Seit Schritt 2 enthalten als skalierter tatsächlicher Abschlusszeitpunkt `job_completed_time`. Das Abschlussflag bleibt getrennt und unterscheidet fehlenden Abschluss von einem Abschluss zur Zeit `0`. |
| `location` | Andere Quelle: Der rohe Text wird nicht gelesen. Der Encoder rekonstruiert Aufenthaltsort aus Store-Inhalten und dem aktuellen Job von Robotern/Maschinen. Das ist keine verlustfreie Kopie des Textfeldes. |
| `selected_operation_id`, `selected_machine_id` | Enthalten: gespeicherte nächste Operation und Maschine auf der Jobzeile. |

## Roboter: gemeinsame Felder beider Typen

Zusammen mit den typspezifischen Tabellen werden alle 40 Felder des Hauptroboters und alle 44 Felder des Korridorroboters erfasst.

| Roboterfelder | Aktuelle Darstellung |
| --- | --- |
| `object_type`, `object_id`, `time` | Siehe gemeinsame Objektfelder. |
| `x`, `y`, `z`, `movement_speed` | Enthalten als skalierte Objektmerkmale; die aktuelle Position steht auch im Kontext. Achtung: Der Observer liefert unter `movement_speed` die konfigurierte Geschwindigkeit, nicht die aktuell zufällig veränderte effektive Geschwindigkeit. |
| `movement_speed_multiplier`, `effective_movement_speed` | Seit Schritt 3 neu beobachtet und als skalierte Roboterdetails in Kontext und Objektzeilen enthalten: bereits gespeicherter Faktor und aktuelle effektive Geschwindigkeit, beim Stillstand `0`. |
| `is_loaded`, `is_moving` | Enthalten: geladen und in Bewegung. |
| `is_empty`, `load_state` | Doppelte Quelle: im normalen Ablauf leer/geladen bereits durch `is_loaded` beschrieben. |
| `move_state` | Seit Schritt 3 enthalten als fünf getrennte Phasenmerkmale für `waiting`, defensiv `idle`, `moving_x`, `moving_y`, `moving_z`. Fehlend/unbekannt ergibt überall null. |
| `current_job_id` | Enthalten: Jobbezug; Grundlage für aktuelle Jobdaten und Job-Aufenthalt. |
| `current_job_summary` | Teilweise: wird mit dem vollständigen Jobdatensatz zusammengeführt; der vollständige Datensatz hat Vorrang. Siehe Zusammenfassung unten. |
| `current_job_queue_priority`, `current_job_processing_state`, `current_job_general_state` | Doppelte Quellen: Die gleichartigen Jobdaten werden über den zugehörigen Job gelesen, nicht über diese flachen Felder. |
| `current_job_selected_operation_id`, `current_job_selected_machine_id`, `current_job_defect_operation_id`, `current_job_defect_machine_id` | Doppelte Quellen: gespeicherte Route und Defektbezug kommen aus dem vollständigen Job. |
| `next_operation_id` | Enthalten als Ersatzquelle für die Operation, wenn die vorherige Quelle keine ID liefert. |
| `next_machine_id` | Seit Schritt 3 im Roboter-Kontext ausdrücklich als `robot_next_machine_index`; Roboterspalte `machine_index` enthält weiterhin den aufgelösten Job-/Maschinenbezug. Zusätzlich Quelle der nächsten Korridor-/Seitenzuordnung. |
| `remaining_operation_count`, `remaining_machine_count` | Platzhalter, nicht encodiert: Die Observer liefern derzeit nur `None`/`0` bzw. `0`/`1`. Das sind keine ermittelten Restlängen einer Route. |
| `storage_in_time`, `storage_out_time` | Seit Schritt 3 als Roboterdetails in Kontext und Objektzeilen enthalten. Passende Aktions-Payloads liefern weiterhin die getrennten Kandidatenzeiten. |
| `store_positions_by_id` | Teilweise: Position des gerade gewählten Kandidatenstores wird zu Luftlinienabstand und Positionsbekanntheit reduziert. Einzelne Wegachsen und die tatsächliche Transportdauer sind damit nicht dargestellt. |

### Hauptroboter: zusätzliche Felder

| Felder | Aktuelle Darstellung |
| --- | --- |
| `layout_id`, `scenario_id` | Fehlen als ausdrückliche Zuordnungen. |
| `next_corridor_index`, `next_corridor_id`, `next_machine_side` | Seit Schritt 3 enthalten: physische Korridorposition (vor Skalierung `+1`), Korridorkennung und zwei Seitenflags. Katalogkennung und Layoutposition bleiben getrennt. |
| `start_store_id`, `end_store_id` | Seit Schritt 4 über dieselben Storekennungen mit den Rollen Layout-Start/-Ende in der getrennten Store-Tabelle enthalten. |
| `start_storage`, `end_storage`, `corridor_storages` | Seit Schritt 4 einzelne Stores mit Rolle, Zuordnung, Kapazität und geordnetem Jobinhalt; zusätzlich bleiben die bisherigen Summen erhalten. |
| `corridor_storages[].corridor_index`, `corridor_storages[].corridor_id` | Seit Schritt 4 Korridorkennung am jeweiligen Store; die physische Position der gesamten Korridorliste bleibt nicht ausdrücklich dargestellt. |
| `corridor_storages[].main`, `corridor_storages[].left`, `corridor_storages[].right` | Seit Schritt 4 getrennte Rollen Korridor-Haupt-/Links-/Rechtsstore. |

### Korridorroboter: zusätzliche Felder

| Felder | Aktuelle Darstellung |
| --- | --- |
| `robot_name` | Anzeigename nicht encodiert; Identität kommt über die Objektkennung. |
| `corridor_id`, `direction` | Seit Schritt 3 enthalten als eigene Korridorkennung und zwei Seitenflags für `left`/`right`; nicht aus Textkennungen abgeleitet. |
| `machine_names` | Fehlt als Liste der bedienten Maschinen. |
| `next_machine_index`, `next_machine_in_arm_side`, `next_machine_same_corridor` | Seit Schritt 3 enthalten als Position innerhalb des eigenen Arms (vor Skalierung `+1`) und zwei Lageflags. Ohne passende Maschine im eigenen Arm fehlt der Positionsindex. |
| `store_in_id`, `store_other_arm_input_id`, `store_main_id` | Seit Schritt 4 dieselben physischen Stores mit Korridor- und Links-/Rechts-/Hauptrolle. Keine zusätzliche roboterbezogene Alias-Tabelle. |
| `sim_corridor_store_arm_input`, `sim_corridor_store_other_arm_input`, `sim_corridor_store_main`, `machine_storages` | Seit Schritt 4 einzelne Stores anhand der Store-ID zusammengeführt, mit Korridor- bzw. Maschinenbezug und geordnetem Jobinhalt. Ein gemeinsamer Store erhält keinen Roboterbesitzer. |
| `machine_storages[].machine_index`, `machine_storages[].machine_name`, `machine_storages[].sim_machine_id` | Fehlen als Beziehung zwischen Arm, Maschine und deren Position in der Liste. Ein Aktions-Payload kann unabhängig davon eine Quellmaschine nennen. |
| `machine_storages[].input`, `machine_storages[].output` | Seit Schritt 4 Eingangs-/Ausgangsrolle und Maschinenkennung am Store; eine zusätzliche explizite Roboter-Maschinen-Liste fehlt weiterhin. |

## Maschinen: alle 38 Beobachtungsfelder

Die gemeinsamen Felder `object_type`, `object_id`, `time` sind oben beschrieben.

| Maschinenfelder | Aktuelle Darstellung |
| --- | --- |
| `machine_name` | Enthalten als Maschinenkennung. |
| `machine_type_id`, `corridor_id`, `left` | Seit Schritt 3 enthalten als Typ-/Korridorkennung und zwei Seitenflags, bei Bedarf mit Konfigurationsfallback. |
| `state` | Enthalten: Zustandsbekanntheit und sechs Phasen `waiting`, `blocked`, `unmounting`, `mounting`, `working`, `returning`. |
| `processing_speed_factor`, `defect_probability` | Enthalten: aufgelöste Laufzeitwerte. |
| `processing_variation` | Seit Schritt 3 neu beobachtet und als skalierter, bereits gespeicherter zusätzlicher Bearbeitungsfaktor in Maschinen-Details enthalten. |
| `is_idle`, `has_current_job`, `can_process_current_job`, `dummy_tool_mounted` | Enthalten. Belegung wird zusätzlich aus `current_job_id` ermittelt. |
| `mounted_tool_type_id` | Enthalten: montierter Werkzeugtyp als Kennung. |
| `tool_type_names` | Seit Schritt 4 alle erlaubten Maschinen-/Werkzeugpaare der aktiven Maschinen in `machine_tools`, unabhängig von angebotenen Aktionen. |
| `remaining_life_units_by_tool` | Seit Schritt 4 gespeicherte Restlebensdauer je erlaubtem Maschinen-/Werkzeugpaar mit Bekannt-Marker; keine auf das Operationsende fortgeschriebene Lebensdauer. |
| `current_job_id`, `current_job_summary` | Enthalten bzw. teilweise zusammengeführte Jobdaten wie bei Robotern. |
| `current_job_queue_priority`, `current_job_processing_state`, `current_job_general_state` | Doppelte Quellen: vollständiger Job bzw. Zusammenfassung wird stattdessen gelesen. |
| `remaining_operation_count`, `remaining_machine_count` | Nicht encodierte Platzhalter wie bei Robotern, keine echten Restlängen. |
| `next_operation_id` | Ersatzquelle für die ausgewählte Operation des Jobs. |
| `next_machine_id` | Seit Schritt 3 getrennt als `machine_next_machine_index` enthalten. `machine_index` auf der Maschinenzeile bezeichnet weiterhin die Maschine selbst. |
| `next_machine_is_this_machine` | Seit Schritt 3 ausdrücklich als `machine_next_machine_is_this_machine` enthalten. Fehlende nächste Maschine ist über deren Kennung `0` von einer vorhandenen anderen Maschine unterscheidbar. `can_process_current_job` bleibt ein strengeres, eigenes Merkmal. |
| `required_tool_type_id`, `required_tool_mount_time`, `required_tool_unmount_time`, `required_tool_total_life_units` | Teilweise: passende Kandidaten lesen Werkzeugdaten aus Operation/Payload und Konfiguration, nicht aus diesen Maschinenfeldern. Keine vollständige eigene Darstellung des benötigten Werkzeugs in der Maschinenzeile. |
| `consumed_life_units`, `remaining_life_units_before_operation`, `has_enough_tool_life`, `needs_tool_change` | Enthalten. Bei diesen allgemeinen Objektspalten werden fehlende Werte nicht von tatsächlichem Nullwert bzw. `False` unterschieden. |
| `input_storage`, `output_storage` | Seit Schritt 4 getrennte Storezeilen mit Eingangs-/Ausgangsrolle, Maschinenbezug, Belegung, Kapazität und vollständiger Jobreihenfolge. |

## Stores: alle 13 Beobachtungsfelder

Stores sind seit Schritt 4 eigenständige Zeilen in `stores`, nicht zusätzliche Zeilen in `entities`. Die zugehörige Positionstabelle verbindet sie mit den vorhandenen Jobzeilen.

| Storefelder | Aktuelle Darstellung |
| --- | --- |
| `store_id` | Seit Schritt 4 eigene positive Kennung je physischem Store, auch bei leerem oder nicht ausgewähltem Store. Aliase werden anhand dieser ID zusammengeführt. |
| `count`, `available_capacity` | Seit Schritt 4 einzeln je Store skaliert enthalten; bisherige objektbezogene Summen bleiben zusätzlich bestehen. |
| `capacity` | Seit Schritt 4 für jeden Store skaliert enthalten. |
| `is_empty`, `has_items`, `has_capacity` | Doppelte Quellen: je Store aus Belegung und freien Plätzen ableitbar, keine zusätzlichen Flags nötig. |
| `job_ids` | Seit Schritt 4 vollständig in `store_job_positions`: Jobspalte über die vorhandene Objektzeile, positive Listenposition für Mitgliedschaft, `0` für abwesend. Keine Kürzung auf erste Jobs. |
| `job_summaries`, `job_queue_priorities`, `job_processing_states`, `job_general_states`, `job_due_states` | Listen werden nicht doppelt encodiert. Die Jobattribute stehen im normalen Snapshot in vollständigen Jobzeilen; `store_job_positions` erhält nun deren Storezugehörigkeit und Reihenfolge. |

## Verschachtelte Jobzusammenfassung: alle 17 Felder

Diese Zuordnung gilt für `current_job_summary`. Listen unter `store.job_summaries` werden vom Encoder nicht als Ersatz für vollständige Jobzeilen gelesen.

| Zusammenfassungsfelder | Aktuelle Darstellung |
| --- | --- |
| `job_id`, `processing_product_type_id`, `selected_operation_id`, `selected_machine_id` | Enthalten als Kennungen; vollständiger Jobdatensatz hat Vorrang. |
| `target_product_type_name` | Ersatzquelle für die Zielproduktkennung. |
| `general_state`, `due_state`, `processing_state`, `released`, `downgraded`, `queue_priority` | Zustandsmerkmale bzw. skalierte Zahl wie bei Jobs. |
| `earliest_start_time`, `latest_end_time` | Relative Zeitangaben wie bei Jobs. |
| `completed_time` | Seit Schritt 2 skalierter tatsächlicher Abschlusszeitpunkt und getrenntes Abschlussflag wie bei Jobs. |
| `target_product_weight` | Seit Schritt 2 skaliertes Zielproduktgewicht wie bei Jobs; der vollständige Jobdatensatz hat Vorrang. |
| `order_name`, `number` | Fehlen als eigene Angaben. |

## Konfigurationsmodell: sieben Gruppen, 42 mögliche Feldnamen innerhalb der Gruppen

Die Kataloge kennen Kennungen aller konfigurierten Produkte, Operationen, Maschinen und Werkzeuge sowie seit Schritt 3 der Korridore und der an Maschinen vorkommenden Maschinentypen. Seit Schritt 5 werden auch Maschinentypen konfigurierter Operationen ohne aktive Maschine katalogisiert. Ihre vollständigen Eigenschaften werden damit nicht automatisch an das Netz übergeben; die Operationskanten bilden jetzt eine eigene Tabelle.

| Gruppe und Felder | Aktuelle Darstellung |
| --- | --- |
| `configuration_maxima`: `operation_duration`, `operation_tool_consumption`, `product_weight`, `product_volume` | Nicht verwendet. Der Encoder skaliert mit `x / (1 + abs(x))`, nicht mit diesen Maxima. Die Maxima sind aus der übrigen Konfiguration ableitbar. |
| `product_types_by_id`: `product_type_id` | Doppelte Quelle: Katalog nutzt die Dictionary-Schlüssel, nicht das innere ID-Feld. |
| `product_types_by_id`: `length`, `width`, `depth`, `weight` | Teilweise: Gewicht und berechnetes Volumen des Kandidatenprodukts. Keine getrennten Abmessungen oder vollständige Produkttabelle. |
| `operations_by_id`: `operation_id` | Doppelte Quelle: Katalog und Operationszeile verwenden den Dictionary-Schlüssel. |
| `operations_by_id`: `duration`, `consumed_life_units`, `tool_type_id`, `consumes_product_type_id` | Seit Schritt 5 für alle gelieferten Operationen in `operations` enthalten, unabhängig von aktuellen Kandidaten; bestehende Kandidatenmerkmale bleiben erhalten. |
| `operations_by_id`: `machine_type_id`, `produces_product_type_id` | Seit Schritt 5 ausdrücklich als benötigter Maschinentyp und Ausgangsprodukt enthalten. Zusammen mit Eingangsprodukt und Operationskennung bleiben die vollständigen gelieferten Operationskanten erhalten, nicht bereits berechnete Routenpläne. |
| `machines_by_id`: `machine_id` | Doppelte Quelle: Katalog nutzt die Schlüssel. |
| `machines_by_id`: `machine_type_id`, `corridor_id`, `left` | Seit Schritt 3 als Typ-/Ortsbeziehung in Maschinendetails bzw. als statischer Fallback enthalten; außerdem Quelle der Roboter-Zielzuordnung. |
| `machines_by_id`: `layout_id`, `tool_type_ids` | `layout_id` fehlt weiterhin als ausdrückliche Beziehung. Seit Schritt 4 steht die erlaubte Werkzeugausstattung jeder aktiven Maschine in `machine_tools`. |
| `machines_by_id`: `input_storage_capacity`, `output_storage_capacity` | Nicht direkt gelesen; seit Schritt 4 enthalten die einzelnen Laufzeitpuffer ihre Kapazität in der Store-Tabelle. |
| `machines_by_id`: `defect_probability` | Ersatzquelle beim Kandidaten; der aufgelöste Laufzeitwert hat Vorrang. |
| `machines_by_id`: `dummy_tool_mount_time`, `dummy_tool_unmount_time` | Enthalten für die jeweils aufgelöste Maschine in Maschinen-Detailmerkmalen. |
| `tools_by_id`: `tool_type_id` | Doppelte Quelle: Katalog nutzt die Schlüssel. |
| `tools_by_id`: `mount_time`, `unmount_time`, `total_life_units` | Seit Schritt 4 je erlaubtem Maschinen-/Werkzeugpaar im aktiven Layout enthalten, nicht nur für den aktuellen Kandidaten. Unbenutzte globale Werkzeugtypen erhalten keine eigene Zeile. |
| `corridors_by_id`: `corridor_id` | Seit Schritt 3 sind die Schlüssel Korridorkatalog; eigene und nächste Korridorzuordnungen stehen in Maschinen-/Roboterdetails. Keine eigenständigen Korridorzeilen. |
| `corridors_by_id`: `layout_id`, `machine_ids` | Fehlen weiterhin als vollständige Layout-/Maschinenzuordnung und geordnete Liste. |
| `corridors_by_id`: `storage_capacity`, `storage_in_time`, `storage_out_time` | Teilweise über Laufzeitstores, passende Aktions-Payloads und seit Schritt 3 Lagerzeiten des Korridorroboters. Keine vollständige Korridortabelle. |
| `layouts_by_id`: `layout_id`, `corridor_ids` | Vollständige Zuordnung und Reihenfolge fehlen weiterhin. Seit Schritt 3 enthält nur die bereits ausgewählte Hauptroboter-Zielroute ihre physische Korridorposition. |
| `layouts_by_id`: `storage_capacity`, `storage_in_time`, `storage_out_time` | Teilweise über Laufzeitstores, passende Aktions-Payloads und seit Schritt 3 Lagerzeiten des Hauptroboters. Keine vollständige Layouttabelle. |

## Kandidaten: Aktionstyp und alle 28 erzeugten Payload-Feldnamen

`action_type` wird über 16 getrennte Typmerkmale dargestellt. Der Inhalt von `payload` wird selektiv gelesen:

| Payload-Felder | Aktuelle Darstellung |
| --- | --- |
| `selected_job_id` | Enthalten: wählt den zugehörigen Job und dessen Merkmale. |
| `selected_operation_id`, `operation_id` | Enthalten als aufgelöster Operationsbezug. Seit Schritt 5 liest der Actor über dieselbe Kennung zusätzlich die exakt passende Operationszeile. |
| `selected_machine_id`, `planned_machine_id` | Enthalten als aufgelöster Maschinenbezug. |
| `sim_machine_id` | Teilweise: Ersatzquelle zur Auflösung der Maschine, wenn keine ausgewählte/geplante Maschine gesetzt ist. Keine unabhängige Quellmaschinen-Spalte. |
| `tool_type_id` | Enthalten; sonst Werkzeug aus der Operation. |
| `downgrade_product_type_id` | Enthalten als bevorzugte Quelle des Kandidatenprodukts. |
| `processing_state` | Teilweise: Kandidatenprodukt als Ersatzquelle. Kein allgemeines Merkmal für den Zustand nach Ausführung. |
| `target_store_id` | Enthalten: Storekennung, Belegung, Kapazität und bedingt Abstand. Seit Schritt 4 liest der Actor zusätzlich die passende Storezeile mit Jobpositionen. Bei Picks bezeichnet dieses Feld den Quellstore, nicht das Ablageziel. |
| `queue_priority`, `release_time`, `storage_in_time`, `storage_out_time` | Enthalten als Priorität, relative Freigabezeit und Übernahme-/Ablagezeiten. |
| `target_type` | Payload nicht direkt gelesen. Seit Schritt 4 enthält die über `target_store_id` zugeordnete Storezeile ihre kanonische Rolle. |
| `sim_corridor_id`, `corridor_index`, `machine_index` | Fehlen als ausdrückliche Transport-/Positionsbeziehungen. |
| `defect_recovery_strategy` | Payload nicht gelesen. Aktueller Jobstatus und einige Aktionstypen decken den üblichen Zweck ab, aber nicht jeden strategietragenden Transport-Payload. |
| `general_state`, `downgraded`, `released`, `due_state`, `finish_process` | Payload nicht ausdrücklich als Ergebnis der Aktion dargestellt. Der Encoder beschreibt weitgehend den aktuellen Job plus Aktionstyp. |
| `total_life_units`, `consumed_life_units`, `remaining_life_units_before_operation` | Payload nicht gelesen; Werkzeugkonfiguration, Operationskonfiguration und Laufzeit-Werkzeugkarte dienen stattdessen als Quellen. Im aktuellen Generator normalerweise gleiche Ausgangsdaten, keine allgemeine Payload-Treue. |
| `tool_setup_action` | Nicht als eigener Wert dargestellt. Im üblichen Generator aus Dummy/Montagezustand, Werkzeugpassung und Lebensdauervergleich ableitbar. |

Wichtig: Ein explizites `None` bei `selected_operation_id` oder `selected_machine_id` verhindert derzeit nicht den Rückgriff auf die gespeicherte Jobroute. Bei Herabstufung/Ausschuss können diese Kandidatenspalten deshalb noch eine bestehende Zuordnung beschreiben. Sie sind keine verlässliche Darstellung der Route **nach** der Aktion. Das muss bei einer künftigen Trennung von Ausgangszustand und Aktionswirkung berücksichtigt werden.

## Echte Dopplungen und bewusst wiederholte Angaben

Schritt 5 entfernt ausschließlich diese fünf gleichbedeutenden Spalten aus Objektzeilen:

| Entfernte Maschinen-Doppelspalte | Erhaltene Objektbasisspalte |
| --- | --- |
| `machine_mounted_tool_index` | `mounted_tool_index` |
| `machine_is_idle` | `is_idle` |
| `machine_has_current_job` | `is_loaded` |
| `machine_is_waiting_for_action` | `is_waiting_for_action` |
| `machine_action_already_selected` | `action_already_selected` |

Die allgemeinen Belegungs-/Wartemerkmale haben für andere Objekttypen weiterhin eine Aufgabe. Sie bleiben erhalten. Die fünf Maschinenmerkmale werden nur noch für Kontext und Kandidaten durch `_machine_object_features` berechnet und über `MACHINE_OBJECT_FEATURE_NAMES` angehängt; dort fehlen die gleichbedeutenden Objektbasisspalten. `MACHINE_DETAIL_FEATURE_NAMES` umfasst die verbleibenden 21 gemeinsamen Merkmale. Damit wird dieselbe Information je Objektzeile einmal geliefert, nicht aus anderen Sichten entfernt.

Die Wiederholung eines Jobmerkmals in Jobzeile, aktuellem Kontext und passendem Kandidaten ist dagegen nicht automatisch ein Fehler. Das aktuelle Netz verwendet weiterhin zusammengefasste Objektmerkmale; seit Schritt 4 schlägt es zusätzlich passende Werkzeugpaare und Stores sowie seit Schritt 5 passende Operationen anhand der IDs nach. Andere Job-/Objektbeziehungen werden dadurch nicht allgemein ersetzt. Ihre Entfernung wäre eine eigene Architekturänderung. Auch mathematisch ableitbare, aber fachlich unterschiedliche Angaben, etwa konfigurierte und effektive Geschwindigkeit oder Werkzeugverbrauch und Werkzeugreserve, bleiben getrennt.

`ROBOT_STATE_FEATURE_NAMES` und `ROBOT_POSITION_FEATURE_NAMES` behalten ihre bisherigen Basisspalten in den Objektzeilen. Seit Schritt 3 ist `ROBOT_DETAIL_FEATURE_NAMES` eine davon getrennte Gruppe aus 19 neuen Merkmalen, die tatsächlich einmal an Kontext und Objektzeilen angehängt wird, nicht an Kandidaten. Grundmerkmale werden dadurch nicht doppelt angehängt.

## Fehlende Werte sind nicht immer von null getrennt

`_bounded(None)` und `_bounded(0)` ergeben beide `0`. Ebenso ergeben `bool(None)` und `bool(False)` beide `False`.

- Bereits getrennt: Defektzeit bekannt, Restlebensdauer des montierten Werkzeugs bekannt, Kandidaten-Werkzeugdaten bekannt, Zielposition bekannt. Eine Abschlusszeit `0` zählt korrekt als vorhandener Abschluss.
- Seit Schritt 4 zusätzlich getrennt: unbekannte Restlebensdauer und tatsächlich verbrauchtes Werkzeug mit Restlebensdauer `0` je Maschinen-/Werkzeugpaar. Bei Store-Jobpositionen unterscheidet eine positive erste Position den enthaltenen Job von `0` für abwesend.
- Nicht allgemein getrennt: fehlende und nullwertige Defektschwere, Werkzeugverbrauch, allgemeine Restlebensdauer, fehlende und falsche Werkzeugpassung/-wechselangaben sowie einige fehlende Produkt-/Operations-/Storewerte.
- Fehlende Kennungen erhalten `0`; vorhandene Katalogkennungen sind positiv. Eine unbekannte, nicht leere Kennung löst einen Fehler aus.
- Seit Schritt 3 unterscheiden zwei Seitenflags links, rechts und fehlend/nicht zutreffend. Physische Korridor-/Armpositionen werden vor `_bounded` um `1` erhöht, damit Position `0` nicht mit fehlend zusammenfällt. Eine nächste Maschinenkennung `0` kennzeichnet die fehlende Zuordnung; bei positiver Kennung unterscheiden anwendbare Maschinen-/Arm-Lageflags die tatsächlichen Beziehungen. Die Arm-Lageflags sind beim Hauptroboter nicht zutreffend.

Bei jeder Ergänzung ist festzulegen, ob „nicht vorhanden“, „nicht zutreffend“ und „tatsächlich null“ für die Entscheidung verschieden sind. Nur dann ist ein zusätzliches Bekanntheitsmerkmal erforderlich; nicht pauschal jede Zahl verdoppeln.

## Grenzen von Schritt 1 und Prüfplan

- Schritt 1 war ein statischer Quellcodeabgleich. Alle 186 Feldnamen-Vorkommen auf oberster Ebene der sechs Objekt-/Store-/Zusammenfassungsmethoden wurden aufgenommen, zusätzlich verschachtelte Zuordnungen, Bridge-, Konfigurations- und Kandidatenfelder. Die Zahl ist keine Anzahl unabhängiger Informationen; viele Felder wiederholen sich zwischen Methoden.
- In Schritt 1 erfolgten keine Änderungen am Encoder, Actor, Training oder Simulationsverhalten. Kein Training und kein Git-Push in diesem Schritt; die späteren Ergänzungen sind oben separat als Schritt 2 bis Schritt 5 beschrieben. Seit Schritt 3 sind es 191 Feldnamen-Vorkommen in den sechs Beobachtungsmethoden; Schritt 4 und Schritt 5 benötigen dafür keine neuen Observerfelder.
- Ein vollständigerer Snapshot-Encoder ist nicht automatisch ein vollständiges Modell des internen Simulationszustands. Seit Schritt 3 liefert der Roboter-Observer zwar den gespeicherten Geschwindigkeitsfaktor und die aktuelle effektive Geschwindigkeit, aber weiterhin nicht die gesamte laufende Bewegung mit Zielkoordinaten und Zielzeiten. Nicht verfügbare Restdauern oder zukünftige Zufallsergebnisse werden nicht erfunden.
- Für jede spätere Ergänzung: Ausgangssnapshot encodieren, genau die fachliche Eigenschaft ändern, erneut encodieren und die betroffenen Zahlenfelder vergleichen. Fehlend/null sowie unabhängige Produkt- und Qualitätszustände ausdrücklich prüfen.
- Anschließend die vollständigen Eingabeformen, Masken, Kandidatenreihenfolge, Endbeobachtung, Modell-Metadaten und Actor-Ausgabe prüfen. Erst danach neu trainieren und Produktionsergebnisse sowie Laufzeit vergleichen.
