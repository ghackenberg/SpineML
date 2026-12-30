"""Session-local book navigation and persistence for editable page inputs.

Only the input-key namespaces below are copied. Job state, action buttons and
dataframe selection events deliberately remain outside this navigation helper.
"""

from __future__ import annotations

from copy import deepcopy


_PAGE_KEY = "book_page"
_INPUTS_KEY = "_book_page_inputs"
_PAGE_COUNT = 4
_INPUT_PREFIXES = {
    1: ("optimization_input_", "optimization_extra_rounds_"),
    2: ("training_form_", "training_choice_"),
    3: ("comparison_controls_", "comparison_heuristics_", "comparison_models_"),
    4: ("visualization_input_",),
}
_INPUT_KEYS = {3: frozenset(("comparison_cpu_workers",))}


def _validate_page(page: int) -> int:
    if type(page) is not int or not 1 <= page <= _PAGE_COUNT:
        raise ValueError("Die Buchseite muss 1, 2, 3 oder 4 sein.")
    return page


def _is_page_input(page: int, key) -> bool:
    """The reserved namespaces contain editable widgets, never actions."""
    return isinstance(key, str) and (
        key.startswith(_INPUT_PREFIXES[page]) or key in _INPUT_KEYS.get(page, ())
    )


def current_book_page(st) -> int:
    """Return the active page (1..4), initializing invalid or absent state."""
    page = st.session_state.get(_PAGE_KEY)
    if type(page) is not int or not 1 <= page <= _PAGE_COUNT:
        page = 1
        st.session_state[_PAGE_KEY] = page
    return page


def restore_page_inputs(st, page: int) -> None:
    """Restore missing widget keys before rendering this page's inputs.

    Existing live values always win, including edits from the current rerun.
    Copies prevent mutable widget values from changing the saved snapshot.
    """
    page = _validate_page(page)
    saved_pages = st.session_state.get(_INPUTS_KEY, {})
    if not isinstance(saved_pages, dict):
        return
    saved_inputs = saved_pages.get(page, {})
    if not isinstance(saved_inputs, dict):
        return
    for key, value in saved_inputs.items():
        if _is_page_input(page, key) and key not in st.session_state:
            st.session_state[key] = deepcopy(value)


def _navigate(st, outgoing_page: int, target_page: int) -> None:
    """Snapshot before Streamlit cleans up the outgoing page's widgets."""
    if current_book_page(st) != outgoing_page:
        return
    saved_pages = st.session_state.get(_INPUTS_KEY, {})
    saved_pages = dict(saved_pages) if isinstance(saved_pages, dict) else {}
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
        help="Vorherige Seite",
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
        help="Zur ersten Seite" if page == _PAGE_COUNT else "Nächste Seite",
        on_click=_navigate,
        args=(st, page, page % _PAGE_COUNT + 1),
        width="stretch",
    )
