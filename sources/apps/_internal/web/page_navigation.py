"""Session-local book navigation and persistence for editable page inputs.

Only the input-key namespaces below are copied. Job state, action buttons and
dataframe selection events deliberately remain outside this navigation helper.
"""

from __future__ import annotations

from copy import deepcopy


_PAGE_KEY = "book_page"
_INPUTS_KEY = "_book_page_inputs"
_PAGE_LABELS = {
    1: "Fabrikkonfiguration",
    2: "Heuristikoptimierung",
    3: "Neuronale Netze",
    4: "Steuerungsvergleich",
    5: "Simulation mit Visualisierung",
}
_PAGE_COUNT = len(_PAGE_LABELS)
# Scalar configurator widgets are cached here. Its data_editor widgets use
# factory_config_editor_ instead; their readonly event state is not restorable.
# The configurator keeps the edited tables in its own non-widget draft.
_INPUT_PREFIXES = {
    1: ("factory_config_input_", "factory_config_form_"),
    2: ("optimization_es_input_", "optimization_input_", "optimization_extra_rounds_"),
    3: ("training_form_", "training_choice_"),
    4: ("comparison_controls_", "comparison_heuristics_", "comparison_models_"),
    5: ("visualization_input_",),
}
_INPUT_KEYS = {
    1: frozenset(("factory_picker",)),
    4: frozenset(("comparison_cpu_workers",)),
}


def _validate_page(page: int) -> int:
    if type(page) is not int or not 1 <= page <= _PAGE_COUNT:
        raise ValueError("Die Buchseite muss zwischen 1 und 5 liegen.")
    return page


def _is_page_input(page: int, key) -> bool:
    """The reserved namespaces contain editable widgets, never actions."""
    return isinstance(key, str) and (
        key.startswith(_INPUT_PREFIXES[page]) or key in _INPUT_KEYS.get(page, ())
    )


def current_book_page(st) -> int:
    """Return the active page (1..5), initializing invalid or absent state."""
    page = st.session_state.get(_PAGE_KEY)
    if type(page) is not int or not 1 <= page <= _PAGE_COUNT:
        page = 1
        st.session_state[_PAGE_KEY] = page
    return page


def _saved_page_inputs(st) -> dict:
    """Assign cached widgets by namespace, including older page groupings.

    Page numbers can change when a section is inserted. Widget namespaces do
    not: regrouping preserves the existing form values without restoring
    button or dataframe-selection events on the wrong page.
    """
    saved_pages = st.session_state.get(_INPUTS_KEY, {})
    result = {}
    if not isinstance(saved_pages, dict):
        return result
    for saved_inputs in saved_pages.values():
        if not isinstance(saved_inputs, dict):
            continue
        for key, value in saved_inputs.items():
            for page in _PAGE_LABELS:
                if _is_page_input(page, key):
                    result.setdefault(page, {})[key] = value
                    break
    return result


def restore_page_inputs(st, page: int) -> None:
    """Restore missing widget keys before rendering this page's inputs.

    Existing live values always win, including edits from the current rerun.
    Copies prevent mutable widget values from changing the saved snapshot.
    """
    page = _validate_page(page)
    saved_inputs = _saved_page_inputs(st).get(page, {})
    for key, value in saved_inputs.items():
        if _is_page_input(page, key) and key not in st.session_state:
            st.session_state[key] = deepcopy(value)


def _navigate(st, outgoing_page: int, target_page: int) -> None:
    """Snapshot before Streamlit cleans up the outgoing page's widgets."""
    outgoing_page = _validate_page(outgoing_page)
    target_page = _validate_page(target_page)
    if current_book_page(st) != outgoing_page:
        return
    saved_pages = _saved_page_inputs(st)
    previous_inputs = saved_pages.get(outgoing_page, {})
    saved_inputs = dict(previous_inputs) if isinstance(previous_inputs, dict) else {}
    for key in list(st.session_state):
        if _is_page_input(outgoing_page, key):
            saved_inputs[key] = deepcopy(st.session_state[key])
    saved_pages[outgoing_page] = saved_inputs
    st.session_state[_INPUTS_KEY] = saved_pages
    st.session_state[_PAGE_KEY] = target_page


def render_page_navigation(st, page: int) -> None:
    """Render bottom arrows; the final page's next arrow returns to page 1.

    Call once after the page content. The button callback only stores input
    values and changes the page number; it never starts or stops a job.
    """
    page = _validate_page(page)
    st.divider()
    back, counter, forward = st.columns([1, 2, 1])
    back.button(
        "←",
        key=f"book_navigation_back_{page}",
        type="secondary",
        help="Vorherige Seite: " + _PAGE_LABELS[max(1, page - 1)],
        disabled=page == 1,
        on_click=_navigate,
        args=(st, page, max(1, page - 1)),
        width="stretch",
    )
    counter.markdown(
        f'<div style="text-align: center; padding-top: 0.4rem;">Seite {page} von {_PAGE_COUNT}</div>',
        unsafe_allow_html=True,
    )
    forward.button(
        "→",
        key=f"book_navigation_next_{page}",
        type="secondary",
        help=("Zur ersten Seite: " if page == _PAGE_COUNT else "Nächste Seite: ")
             + _PAGE_LABELS[page % _PAGE_COUNT + 1],
        on_click=_navigate,
        args=(st, page, page % _PAGE_COUNT + 1),
        width="stretch",
    )
