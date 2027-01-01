from collections.abc import Mapping
import math
from numbers import Real

import numpy as np


MISSING = object()


class FieldEncoder:
    # Speichert Kapazitäten und legt leere Zwischenspeicher und ID-Verzeichnisse an.
    # Schematische Eingabe: capacities={"max_route_steps": 3, "max_tools": 5}.
    # Ausgabe: None; Objekt speichert diese Kapazitäten und startet mit _widths={} und registries={}.
    def __init__(self, capacities):
        self.capacities = capacities
        self._widths = {}
        self.registries = {}

    # Setzt Feldnamen mit einem Punkt zusammen.
    # Eingabe: field_name="current_job_summary", name="released" (aus CURRENT_JOB_FIELDS/JOB_SUMMARY_FIELDS).
    # Ausgabe: "current_job_summary.released".
    @staticmethod
    def _join_field_name(field_name, name):
        if field_name:
            return f'{field_name}.{name}'
        else:
            return name

    # Liest die Feldbeschreibung sowie die Erlaubnisse für None und fehlende Felder.
    # Eingabe aus JOB_FIELDS["completed_time"]: schema = {
    #     "value": float, "allow_none": True,
    #     "none_means": "Job noch nicht abgeschlossen.",
    # }
    # Ausgabe: (float, True, False).
    @staticmethod
    def _unwrap(schema):
        allow_none = False
        allow_missing = False

        while isinstance(schema, Mapping) and "value" in schema and (
            isinstance(schema.get("allow_none"), bool)
            or isinstance(schema.get("allow_missing"), bool)
        ):
            allow_none = allow_none or schema.get("allow_none", False)
            allow_missing = allow_missing or schema.get("allow_missing", False)
            schema = schema["value"]

        return schema, allow_none, allow_missing

    # Gibt die Anzahl der für die Kodierung benötigten Zahlenplätze zurück.
    # Eingabe: schema=float, wie in JOB_FIELDS["target_product_width"].
    # Ausgabe: 5.
    def width(self, schema):
        key = id(schema)
        if key not in self._widths:
            self._widths[key] = len(self.columns(schema))
        return self._widths[key]

    # Erstellt die Namen der benötigten Zahlenplätze per Feld, auch für Unterfelder.
    # Eingabe: schema=bool aus MACHINE_FIELDS["dummy_tool_mounted"], field_name="dummy_tool_mounted".
    # Ausgabe: ["dummy_tool_mounted.present", "dummy_tool_mounted.known", "dummy_tool_mounted.value"].
    # Jeder Name entspricht einem Zahlenplatz; dieses Feld benötigt also 3 Zahlenplätze.
    # columns() liefert die Namensliste; width() zählt sie und liefert 3.
    def columns(self, schema, field_name=""):
        schema, _, _ = self._unwrap(schema)
        names = [self._join_field_name(field_name, "present"), self._join_field_name(field_name, "known")]

        if schema is float:
            names.append(self._join_field_name(field_name, "value"))
            names.append(self._join_field_name(field_name, "positive_infinity"))
            names.append(self._join_field_name(field_name, "negative_infinity"))

        elif schema is bool:
            names.append(self._join_field_name(field_name, "value"))

        elif isinstance(schema, tuple):
            for value in schema:
                names.append(self._join_field_name(field_name, f"value[{value}]"))

        elif isinstance(schema, Mapping):

            if isinstance(schema.get("id_from"), str):

                names.append(self._join_field_name(field_name, "value"))
                for value in schema.get("special_values", ()):
                    names.append(self._join_field_name(field_name, f"value[{value}]"))

            elif "items" in schema and isinstance(schema.get("max_length"), str):
                for index in range(self.capacities[schema["max_length"]]):
                    names.extend(self.columns(schema["items"], f"{field_name}[{index}]"))

            elif isinstance(schema.get("keys_from"), str):
                key_schema = {"id_from": schema["keys_from"]}
                for index in range(self.capacities[schema["max_length"]]):
                    names.extend(self.columns(key_schema, f"{field_name}[{index}].key"))
                    names.extend(self.columns(schema["values"], f"{field_name}[{index}].value"))

            elif isinstance(schema.get("members_from"), str):
                for index in range(self.capacities[schema["max_length"]]):
                    names.append(f"{field_name}[{index}].member")

            else:
                for name, child in schema.items():
                    names.extend(self.columns(child, self._join_field_name(field_name, name)))
        else:
            raise ValueError(f"Unbekannte Feldbeschreibung {schema!r}.")
        return names

    # Liefert nur die Namen der .value-Spalten, die IDs enthalten, und den zugehörigen ID-Verzeichnisnamen.
    # Keine present-/known-Spalten und keine gewöhnlichen Zahlenfelder.
    # Reales Beispiel aus ObservationSchema.py: MACHINE_FIELDS["tool_type_names"].
    # Eingabe:
    # schema = {
    #     "items": {"id_from": "tools"},
    #     "max_length": "max_tools",
    # }
    # field_name = "tool_type_names"
    # Voraussetzung: self.capacities["max_tools"] = 5.
    # Ausgabe: [
    #     ("tool_type_names[0].value", "tools"),
    #     ("tool_type_names[1].value", "tools"),
    #     ("tool_type_names[2].value", "tools"),
    #     ("tool_type_names[3].value", "tools"),
    #     ("tool_type_names[4].value", "tools"),
    # ]
    # An diesen Stellen sind Zahlenkennungen von Werkzeugen aus tools vorgesehen.
    # Die Ausgabe beschreibt auch unbenutzte Listenplätze; sie enthält keine konkreten Werkzeugnamen oder Kennungen.
    def references(self, schema, field_name=""):
        result = []
        schema, _, _ = self._unwrap(schema)
        if not isinstance(schema, Mapping):
            return result
        if isinstance(schema.get("id_from"), str):
            if schema["id_from"] != "locations":
                result.append((self._join_field_name(field_name, "value"), schema["id_from"]))
        elif "items" in schema and isinstance(schema.get("max_length"), str):
            for index in range(self.capacities[schema["max_length"]]):
                result.extend(self.references(schema["items"], f"{field_name}[{index}]"))
        elif isinstance(schema.get("keys_from"), str):
            for index in range(self.capacities[schema["max_length"]]):
                result.append((f"{field_name}[{index}].key.value", schema["keys_from"]))
                result.extend(self.references(schema["values"], f"{field_name}[{index}].value"))
        elif not isinstance(schema.get("members_from"), str):
            for name, child in schema.items():
                result.extend(self.references(child, self._join_field_name(field_name, name)))
        return result

    # Prüft erlaubte Feldnamen, Pflichtfelder und die Zulässigkeit von None.
    # Eingabe: value={"x": 0.0, "y": 0.0, "z": 0.0}, fields=POSITION_FIELDS={"x": float, "y": float, "z": float},
    # field_name="store_positions_by_id[0].value".
    # Ausgabe: None, ohne Fehler.
    @staticmethod
    def check_fields(value, fields, field_name):
        if not isinstance(value, Mapping):
            raise TypeError(f"{field_name} muss ein Dictionary sein.")

        unknown = set(value) - set(fields)
        if unknown:
            raise ValueError(f"Nicht beschriebene Felder in {field_name}: {sorted(unknown)}. ObservationSchema ergänzen.")

        if isinstance(fields, Mapping):
            for name, descriptor in fields.items():
                _, allow_none, allow_missing = FieldEncoder._unwrap(descriptor)
                child_field_name = FieldEncoder._join_field_name(field_name, name)
                if name not in value:
                    if not allow_missing:
                        raise ValueError(f"Pflichtfeld {child_field_name} fehlt.")
                elif value[name] is None and not allow_none:
                    raise ValueError(f"{child_field_name} darf nicht None sein.")

    # Erstellt ein Zahlenarray und kodiert die übergebenen Daten nach der Feldbeschreibung.
    # Reserviert width(schema) Plätze, lässt _write() die Werte eintragen und gibt das Array zurück.
    # Eingabe: schema=bool aus MACHINE_FIELDS["dummy_tool_mounted"], value=False, field_name="dummy_tool_mounted".
    # Ausgabe: np.array([1.0, 1.0, 0.0], dtype=np.float32).
    # Reihenfolge wie bei columns(): dummy_tool_mounted.present, dummy_tool_mounted.known, dummy_tool_mounted.value.
    # Bedeutet: Feld vorhanden, Wert bekannt, Dummy-Werkzeug nicht montiert.
    # Mit value=True lautet die Ausgabe np.array([1.0, 1.0, 1.0], dtype=np.float32).
    def encode(self, schema, value, field_name="observation"):
        result = np.zeros(self.width(schema), np.float32)
        self._write(schema, value, result, 0, field_name)
        return result

    # Schlägt die Zahlenkennung einer ID im zugehörigen Verzeichnis nach.
    # Schematische Vorbedingung: self.registries["products"]["Base body"]=1/9.
    # Eingabe: table="products", value="Base body", field_name="processing_state".
    # Ausgabe: 1/9, ungefähr 0.11111111.
    def _reference(self, table, value, field_name):
        if isinstance(value, Mapping):
            if table != "stores":
                raise TypeError(f"{field_name} benötigt eine ID, kein Objekt.")
            value = value["store_id"]
        try:
            return self.registries[table][str(value)]
        except KeyError as error:
            raise ValueError(f"Unbekannte {table}-Kennung {value!r} in {field_name}.") from error

    # Liefert für jede registrierte ID ihre Tabellenposition ab 0.
    # Vorbedingung: self.registries["tools"] = {
    #     "Drill tool": 1/6, "Milling tool": 2/6, "Polishing tool": 3/6,
    #     "Precision tool": 4/6, "Roughing tool": 5/6,
    # } (schematisches Verzeichnis).
    # Eingabe: table="tools".
    # Ausgabe: {"Drill tool": 0, "Milling tool": 1, "Polishing tool": 2, "Precision tool": 3, "Roughing tool": 4}.
    def _registry_positions(self, table):
        positions = {}
        for index, key in enumerate(self.registries[table]):
            positions[key] = index
        return positions

    # Schreibt eine skalierte Zahl und ihre Unendlichkeitskennzeichnungen ins Array.
    # Endliche Zahlen werden mit value / (1 + abs(value)) in den Bereich -1 bis +1 gebracht.
    # abs(value) ist der Betrag ohne Minuszeichen; das Vorzeichen des Ergebnisses bleibt erhalten.
    # Beispiele: 0 -> 0; 1 -> 0.5; 16 -> 16/17, ungefähr 0.94118; -1 -> -0.5.
    # Größere Beträge nähern sich -1 beziehungsweise +1; jede Zahl wird einzeln umgerechnet.
    # Dafür sind keine Minimal- oder Maximalwerte aus der Fabrik nötig.
    # Reales Zahlenfeld: CONFIGURED_MACHINE_FIELDS["dummy_tool_mount_time"] = float; Standardwert der Maschine: 1.0.
    # Eingabe: value=1.0, result=np.array([1.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32),
    # start=2, field_name="dummy_tool_mount_time".
    # Die ersten zwei Plätze present/known hat _write() bereits gesetzt; sie bleiben unverändert.
    # Ab start folgt der Zahlenanteil: 1/(1+1)=0.5; beide Unendlichkeitskennzeichnungen bleiben 0.
    # Ausgabe: None; result enthält danach [1.0, 1.0, 0.5, 0.0, 0.0].
    # Reihenfolge: present | known | Zahlenwert | positiv unendlich | negativ unendlich.
    @staticmethod
    def _write_number(value, result, start, field_name):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise TypeError(f"{field_name} benötigt eine Zahl.")
        number = float(value)
        if math.isnan(number):
            raise ValueError(f"{field_name} darf kein NaN enthalten.")
        if math.isinf(number):
            result[start] = math.copysign(1, number)
            result[start + 1] = float(number > 0)
            result[start + 2] = float(number < 0)
        else:
            result[start] = number / (1 + abs(number))

    # Trägt ein Feld und seine Unterfelder in das vorbereitete Zahlenarray ein.
    # Reales Zahlenfeld: CONFIGURED_MACHINE_FIELDS["dummy_tool_mount_time"] = float; Standardwert der Maschine: 1.0.
    # Eingabe: schema=float, value=1.0, result=np.zeros(5, dtype=np.float32),
    # offset=0, field_name="dummy_tool_mount_time".
    # Setzt zuerst present und known: result = [1.0, 1.0, 0.0, 0.0, 0.0].
    # Ruft danach _write_number() mit start=offset+2=2 für die übrigen drei Plätze auf.
    # Ausgabe: None; result enthält danach [1.0, 1.0, 0.5, 0.0, 0.0].
    # Reihenfolge: present | known | Zahlenwert | positiv unendlich | negativ unendlich.
    def _write(self, schema, value, result, offset, field_name):
        schema, allow_none, allow_missing = self._unwrap(schema)
        if value is MISSING:
            if not allow_missing:
                raise ValueError(f"Pflichtfeld {field_name} fehlt.")
            return
        result[offset] = 1
        if value is None:
            if not allow_none:
                raise ValueError(f"{field_name} darf nicht None sein.")
            return
        result[offset + 1] = 1
        start = offset + 2
        # Zahlenfeld, z. B. dummy_tool_mount_time: skaliert die Zahl über _write_number().
        if schema is float:
            self._write_number(value, result, start, field_name)
        # Boolean, z. B. dummy_tool_mounted: akzeptiert nur Boolean-Werte; True wird 1, False wird 0.
        elif schema is bool:
            if not isinstance(value, (bool, np.bool_)):
                raise TypeError(f"{field_name} benötigt True oder False.")
            result[start] = float(value)
        # Zustandsauswahl, z. B. general_state mit intact/defect/scrap.
        # Prüft den Zustand und setzt seinen eigenen Zahlenplatz auf 1; die anderen bleiben 0.
        elif isinstance(schema, tuple):
            if value not in schema:
                raise ValueError(f"Unbekannter Zustand {value!r} in {field_name}.")
            result[start + schema.index(value)] = 1
        # Andere unterstützte Feldbeschreibungen müssen Dictionaries sein; sonst wird ein Fehler gemeldet.
        elif not isinstance(schema, Mapping):
            raise ValueError(f"Unbekannte Feldbeschreibung {schema!r}.")

        # ID-Feld, z. B. selected_machine_id: liest die Zahlenkennung aus dem passenden ID-Verzeichnis.
        # Erlaubte Sondertexte wie unconfigured/defect erhalten stattdessen ihren eigenen 0/1-Platz.
        elif isinstance(schema.get("id_from"), str):
            special_values = schema.get("special_values", ())
            if value in special_values:
                result[start + 1 + special_values.index(value)] = 1
            else:
                result[start] = self._reference(schema["id_from"], value, field_name)
        # Liste, z. B. operation_sequence: kodiert die vorhandenen Einträge hintereinander.
        # Prüft die maximale Länge; unbenutzte Listenplätze bleiben 0.
        elif "items" in schema and isinstance(schema.get("max_length"), str):
            if not isinstance(value, (list, tuple)):
                raise TypeError(f"{field_name} benötigt eine Liste oder ein Tupel.")
            capacity = self.capacities[schema["max_length"]]
            if len(value) > capacity:
                raise ValueError(f"{field_name} überschreitet seine Listenlänge {capacity}.")
            width = self.width(schema["items"])
            for index, item in enumerate(value):
                self._write(schema["items"], item, result, start + index * width, f"{field_name}[{index}]")
        # Dictionary mit ID-Schlüsseln, z. B. remaining_life_units_by_tool.
        # Kodiert pro Eintrag die Werkzeug-ID und ihre Restlebensdauer am festen Werkzeugplatz.
        elif isinstance(schema.get("keys_from"), str):
            if not isinstance(value, Mapping):
                raise TypeError(f"{field_name} benötigt ein Dictionary mit Objektkennungen.")
            positions = self._registry_positions(schema["keys_from"])
            item_width = self.width(schema["values"])
            for key, item in value.items():
                key_value = self._reference(schema["keys_from"], key, field_name)
                position = positions[str(key)]
                item_offset = start + position * (3 + item_width)
                result[item_offset:item_offset + 3] = (1, 1, key_value)
                self._write(schema["values"], item, result, item_offset + 3, f"{field_name}[{key!r}]")
        # ID-Sammlung, z. B. policy_trigger_sender_ids: setzt für enthaltene Objekte je einen Platz auf 1.
        # Reihenfolge und Wiederholungen spielen dabei keine Rolle.
        elif isinstance(schema.get("members_from"), str):
            if not isinstance(value, (list, tuple, set)):
                raise TypeError(f"{field_name} benötigt eine Menge oder Liste von IDs.")
            positions = self._registry_positions(schema["members_from"])
            for item in value:
                self._reference(schema["members_from"], item, field_name)
                result[start + positions[str(item)]] = 1
        # Verschachteltes Feld-Dictionary, z. B. current_job_summary.
        # Prüft die Felder und kodiert jedes Unterfeld durch einen erneuten _write()-Aufruf.
        else:
            self.check_fields(value, schema, field_name)
            for name, child in schema.items():
                self._write(child, value.get(name, MISSING), result, start, self._join_field_name(field_name, name))
                start += self.width(child)
