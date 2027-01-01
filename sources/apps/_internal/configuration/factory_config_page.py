"""Erstellt einen getrennten Fabrikentwurf; Eingaben starten keine Simulation."""

from copy import deepcopy
from pathlib import Path


def _replace_draft(st, config, *, reset_counts=True):
    st.session_state["factory_config_base"] = deepcopy(config)
    st.session_state["factory_config_draft"] = deepcopy(config)
    st.session_state["factory_config_revision"] = st.session_state.get("factory_config_revision", 0) + 1
    if reset_counts:
        st.session_state["factory_config_counts"] = {
            "corridors": min(32, len(config["corridors"])), "machines": 2,
            "ends": min(12, max(1, sum(row.get("role") == "end" for row in config["products"]))),
            "raws": min(12, max(1, sum(row.get("role") == "raw" for row in config["products"])))}


def render_factory_configurator(st, *, selected_model_path, examples, project_root, blocked=False):
    import pandas as pd
    from .factory_config import (default_config, new_config, validate_config, save_factory,
                                 read_config, read_example_config, configuration_summary)
    from .factory_preview import preview_scene
    from apps._internal.visualization.browser_scene_view import render_browser_scene

    with st.container(border=True):
        st.header("1 · Fabrikkonfigurator")
        st.caption("Eine Vorlage laden oder eine eigene Fabrik erstellen. Die 3D-Vorschau zeigt den Aufbau; dabei läuft noch keine Produktion.")
        st.caption("Tabellen und Vorschau zeigen den Entwurf. Die oben ausgewählte Fabrik wird erst mit „Fabrik speichern und verwenden“ durch die gespeicherte eigene Konfiguration ersetzt.")
        if "factory_config_base" not in st.session_state:
            _replace_draft(st, default_config())
        elif not st.session_state.get("factory_config_on_page", False):
            _replace_draft(st, st.session_state.get("factory_config_draft", st.session_state["factory_config_base"]), reset_counts=False)
        st.session_state["factory_config_on_page"] = True
        if st.session_state.get("factory_config_saved_message"):
            st.success(st.session_state.pop("factory_config_saved_message"))
        template, start = st.columns(2)
        with template:
            st.subheader("Vorlage übernehmen")
            st.caption("Die ausgewählte Fabrik wird als bearbeitbarer Entwurf geladen. Ihre Originaldatei bleibt unverändert.")
            if st.button("Ausgewählte Fabrik als Vorlage laden", key="factory_config_load_template", disabled=blocked):
                try:
                    config = read_config(Path(selected_model_path))
                    if config is None:
                        with st.spinner("Fabrikkonfiguration wird geladen …"):
                            config = read_example_config(Path(selected_model_path), project_root=project_root)
                    _replace_draft(st, config)
                except (OSError, ValueError, TypeError, RuntimeError) as error:
                    st.error(f"Vorlage konnte nicht geladen werden: {error}")
                else:
                    st.rerun()
        with start:
            st.subheader("Neues Grundgerüst")
            st.caption("Ersetzt nur den aktuellen Entwurf. Alle Details können anschließend in den Tabellen geändert werden.")
            first, second = st.columns(2)
            revision = st.session_state["factory_config_revision"]
            base = st.session_state["factory_config_base"]
            counts = st.session_state["factory_config_counts"]
            prefix = f"factory_config_input_counts_{revision}_"
            corridors = first.number_input("Anzahl Korridore", min_value=1, max_value=32,
                value=counts["corridors"], key=prefix + "corridors", disabled=blocked)
            machines = second.number_input("Maschinen je Korridorseite", min_value=1, max_value=8,
                value=counts["machines"], key=prefix + "machines", disabled=blocked)
            ends = first.number_input("Anzahl Endprodukte", min_value=1, max_value=12,
                value=counts["ends"], key=prefix + "ends", disabled=blocked)
            raws = second.number_input("Anzahl Startprodukte", min_value=1, max_value=12,
                value=counts["raws"], key=prefix + "raws", disabled=blocked)
            st.session_state["factory_config_counts"] = {"corridors": corridors, "machines": machines, "ends": ends, "raws": raws}
            if st.button("Grundgerüst erstellen", key="factory_config_new_skeleton", disabled=blocked):
                try:
                    config = new_config(corridor_count=int(corridors), end_product_count=int(ends),
                                        raw_product_count=int(raws), machines_per_side=int(machines))
                    _replace_draft(st, config)
                except (ValueError, TypeError) as error:
                    st.error(str(error))
                else:
                    st.rerun()

        base = st.session_state["factory_config_base"]
        revision = st.session_state["factory_config_revision"]
        prefix = f"factory_config_form_{revision}_"
        draft = deepcopy(base)
        inputs, preview = st.columns([1.25, 1])
        with inputs:
            draft["name"] = st.text_input("Name der eigenen Fabrik", value=base["name"], key=prefix + "name", disabled=blocked)
            layout_tab, machines_tab, products_tab, operations_tab, orders_tab = st.tabs(
                ["Layout", "Maschinen und Werkzeuge", "Produkte", "Bearbeitungen", "Aufträge"])

            def editor(table, config):
                columns = list(config)
                frame = pd.DataFrame(base[table], columns=columns)
                edited = st.data_editor(frame, num_rows="dynamic", hide_index=True,
                    width="stretch", column_config=config, disabled=blocked,
                    key=f"factory_config_editor_{revision}_{table}")
                return edited.astype(object).where(pd.notna(edited), None).to_dict("records")

            def number(label, *, minimum=0, integer=False):
                return st.column_config.NumberColumn(label, min_value=minimum, step=1 if integer else None, required=True)

            def choice(label, options):
                return st.column_config.SelectboxColumn(label, options=options, required=True)

            def names(table):
                return [row["name"] for row in draft.get(table, []) if isinstance(row.get("name"), str) and row["name"].strip()]

            with layout_tab:
                st.caption("Je belegter Korridorseite entsteht automatisch ein Seitenroboter. Hinzu kommt ein Hauptroboter.")
                first, second, third = st.columns(3)
                draft["layout"]["storage_capacity"] = first.number_input("Start-/Endlager: Kapazität", min_value=1,
                    value=int(base["layout"]["storage_capacity"]), key=prefix + "storage_capacity", disabled=blocked)
                draft["layout"]["storage_in_time"] = second.number_input("Einlagerzeit (h)", min_value=0.0,
                    value=float(base["layout"]["storage_in_time"]), key=prefix + "storage_in_time", disabled=blocked)
                draft["layout"]["storage_out_time"] = third.number_input("Auslagerzeit (h)", min_value=0.0,
                    value=float(base["layout"]["storage_out_time"]), key=prefix + "storage_out_time", disabled=blocked)
                draft["corridors"] = editor("corridors", {
                    "name": st.column_config.TextColumn("Korridorname", required=True),
                    "storage_capacity": number("Pufferkapazität", minimum=1, integer=True),
                    "storage_in_time": number("Einlagern (h)"), "storage_out_time": number("Auslagern (h)")})
            with machines_tab:
                st.caption("Namen dienen als Verweise zwischen den Tabellen. Nach einer Umbenennung müssen die zugehörigen Verweise ebenfalls angepasst werden.")
                draft["machine_types"] = editor("machine_types", {"name": st.column_config.TextColumn("Maschinentyp", required=True)})
                draft["tools"] = editor("tools", {
                    "name": st.column_config.TextColumn("Werkzeug", required=True),
                    "mount_time": number("Montieren (h)"), "unmount_time": number("Demontieren (h)"),
                    "life_units": number("Standzeit-Einheiten", minimum=1, integer=True)})
                draft["machines"] = editor("machines", {
                    "name": st.column_config.TextColumn("Maschine", required=True),
                    "machine_type": choice("Typ", names("machine_types")),
                    "corridor": choice("Korridor", names("corridors")),
                    "side": st.column_config.SelectboxColumn("Seite", options=["left", "right"],
                        format_func=lambda value: {"left": "Links", "right": "Rechts"}.get(value, value), required=True),
                    "input_capacity": number("Eingangspuffer", minimum=1, integer=True),
                    "output_capacity": number("Ausgangspuffer", minimum=1, integer=True),
                    "tools": st.column_config.MultiselectColumn("Erlaubte Werkzeuge", options=names("tools"), required=True),
                    "defect_probability": st.column_config.NumberColumn("Defektwahrscheinlichkeit", min_value=0.0, max_value=1.0, format="%.3f", help="Leer bedeutet: seedabhängige Wahrscheinlichkeit des Fabrikmodells.", required=False)})
            with products_tab:
                st.caption("Startprodukte sind Rohteile. Zwischenprodukte entstehen während der Bearbeitung. Endprodukte sind die Ziele der Aufträge.")
                draft["products"] = editor("products", {
                    "name": st.column_config.TextColumn("Produkt", required=True),
                    "role": st.column_config.SelectboxColumn("Rolle", options=["raw", "intermediate", "end"],
                        format_func=lambda value: {"raw": "Startprodukt", "intermediate": "Zwischenprodukt", "end": "Endprodukt"}.get(value, value), required=True),
                    "length": number("Länge", minimum=0.001), "width": number("Breite", minimum=0.001),
                    "depth": number("Tiefe", minimum=0.001), "weight": number("Gewicht", minimum=0.001)})
            with operations_tab:
                st.caption("Jede Zeile wandelt genau ein Eingangsprodukt in ein Ausgangsprodukt um. Mehrere Zeilen können alternative Herstellungswege bilden. Die konkrete Maschine wählt später die Steuerung.")
                st.caption("Bei der Jobfreigabe verwendet der Generator das Startprodukt der ersten ermittelten Herstellungsroute. Ab diesem Zustand bleiben die technisch passenden Bearbeitungs- und Maschinenalternativen erhalten.")
                draft["operations"] = editor("operations", {
                    "name": st.column_config.TextColumn("Bearbeitung", required=True),
                    "input_product": choice("Eingangsprodukt", names("products")),
                    "output_product": choice("Ausgangsprodukt", names("products")),
                    "machine_type": choice("Maschinentyp", names("machine_types")),
                    "tool": choice("Werkzeug", names("tools")), "duration": number("Dauer (h)", minimum=0.001),
                    "life_units": number("Werkzeugverbrauch", minimum=1, integer=True)})
            with orders_tab:
                st.caption("Die Stückzahl erzeugt die Jobs eines Auftrags. Freigabe und Deadline sind Zeitpunkte in simulierten Fabrikstunden.")
                draft["orders"] = editor("orders", {
                    "name": st.column_config.TextColumn("Auftrag", required=True),
                    "product": choice("Endprodukt", [row["name"] for row in draft["products"] if row.get("role") == "end" and row.get("name")]),
                    "quantity": number("Stückzahl", minimum=1, integer=True),
                    "release_time": number("Freigabe (h)"), "deadline": number("Deadline (h)")})

        st.session_state["factory_config_draft"] = deepcopy(draft)
        try:
            validated = validate_config(draft)
        except (ValueError, TypeError, KeyError) as error:
            validated = None
            validation_error = str(error)
        with preview:
            st.subheader("Fabrikvorschau")
            render_browser_scene(st, preview_scene(draft), key="factory_config_preview", height=550)
            if validated is None:
                st.warning("Entwurf noch nicht speicherbar: " + validation_error)
            else:
                info = configuration_summary(validated)
                st.caption(info["description"] + " Zusätzlich ist ein Hauptroboter vorhanden.")
                st.success("Konfiguration geprüft: Für die Auftragsziele bestehen technisch passende Herstellungswege.")
            st.caption("Die Vorschau zeigt keine Produktionsleistung und garantiert keinen störungsfreien Simulationsabschluss.")
        if blocked:
            st.info("Während eines laufenden Rechenauftrags bleibt die Fabrikkonfiguration gesperrt.")
        if st.button("Fabrik speichern und verwenden", type="primary", key="factory_config_save",
                     disabled=blocked or validated is None):
            try:
                saved = save_factory(validated, project_root=project_root)
                st.session_state["selected_factory"] = Path(saved).resolve()
                st.session_state["factory_config_saved_message"] = "Eigene Fabrik gespeichert und für die folgenden Seiten ausgewählt."
            except (OSError, ValueError, TypeError) as error:
                st.error(f"Fabrik konnte nicht gespeichert werden: {error}")
            else:
                st.rerun()
