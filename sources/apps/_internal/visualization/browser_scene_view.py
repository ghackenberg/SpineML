"""Zeigt echte Simulationszustände als 3D-Szene direkt im Browser."""

from functools import lru_cache
import json
from pathlib import Path


ASSETS = Path(__file__).with_name("assets")

HTML = """
<div class="factory-view" data-scene-root>
  <div class="toolbar"><span class="scene-time">3D-Fabrik</span><button type="button" data-reset>Ansicht zurücksetzen</button></div>
  <div class="viewport"></div>
  <div class="help">Linke Maustaste: drehen · Rechte Maustaste: verschieben · Mausrad: zoomen · Über ein Objekt zeigen: Zustand</div>
  <div class="message" role="status">Die Fabrikansicht wird vorbereitet …</div>
  <div class="tooltip" role="status"></div>
</div>
"""

CSS = """
.factory-view { position:relative; width:100%; height:560px; overflow:hidden; border:1px solid #d6deea; border-radius:12px; background:#f4f6fb; color:#27364c; font:14px system-ui,sans-serif; box-sizing:border-box; }
.toolbar { height:42px; display:flex; align-items:center; justify-content:space-between; padding:0 12px; background:#fff; border-bottom:1px solid #e1e6ef; }
.scene-time { font-weight:600; }
button { font:inherit; border:1px solid #ccd5e2; border-radius:6px; background:white; padding:5px 10px; cursor:pointer; color:#27364c; }
button:hover { background:#edf2f9; }
.viewport { position:absolute; top:43px; bottom:34px; left:0; right:0; touch-action:none; }
canvas { display:block; width:100%; height:100%; outline:none; }
.help { position:absolute; bottom:0; left:0; right:0; padding:7px 12px; font-size:11px; background:#fff; border-top:1px solid #e1e6ef; }
.message { position:absolute; left:12px; right:12px; top:48%; text-align:center; pointer-events:none; padding:8px; background:#ffffffdf; border-radius:6px; }
.tooltip { display:none; position:absolute; z-index:2; max-width:320px; background:#152338ed; color:white; padding:8px 10px; border-radius:6px; white-space:pre-line; font-size:12px; pointer-events:none; }
"""


@lru_cache(maxsize=1)
def _component(st):
    # Three.js 0.188.0, unverändert aus dem offiziellen npm-Paket (MIT).
    # Quelle: https://registry.npmjs.org/three/-/three-0.188.0.tgz
    # Lokale Blob-Module benötigen weder CDN noch weitere Installationen.
    core = (ASSETS / "three.core.js").read_text(encoding="utf-8")
    module = (ASSETS / "three.module.js").read_text(encoding="utf-8")
    view = (ASSETS / "browser_scene.js").read_text(encoding="utf-8")
    source = "const THREE_CORE_SOURCE = " + json.dumps(core) + ";\n"
    source += "const THREE_MODULE_SOURCE = " + json.dumps(module) + ";\n" + view
    return st.components.v2.component("spineml_browser_scene", html=HTML, css=CSS, js=source)


def render_browser_scene(st, scene, *, key="factory_scene", height=560):
    """Aktualisiert die Szene, ohne bei jedem Snapshot die Kamera zurückzusetzen."""
    height = max(360, min(1000, int(height)))
    result = _component(st)(key=key, data={"scene": scene or {}, "height": height}, height=height, width="stretch")
    if scene and scene.get("hidden_objects", 0):
        st.caption(f"Die Ansicht zeigt höchstens 600 Objekte; {scene['hidden_objects']} weitere Objekte sind nur in der Darstellung ausgeblendet.")
    return result
