// Die beiden Three.js-Quelldateien werden vom Python-Wrapper lokal eingefügt.
function loadThree() {
  if (!globalThis.__spinemlThree188) {
    globalThis.__spinemlThree188 = (async () => {
      const coreUrl = URL.createObjectURL(new Blob([THREE_CORE_SOURCE], {type: "text/javascript"}));
      const source = THREE_MODULE_SOURCE.replaceAll("'./three.core.js'", JSON.stringify(coreUrl));
      const moduleUrl = URL.createObjectURL(new Blob([source], {type: "text/javascript"}));
      try { return await import(moduleUrl); }
      finally { URL.revokeObjectURL(moduleUrl); URL.revokeObjectURL(coreUrl); }
    })();
  }
  return globalThis.__spinemlThree188;
}

const COLORS = {rail: "#8796ac", store: "#619bc7", machine: "#bac7d6", robot: "#e8a34c", job: "#42a877"};
const finite3 = value => Array.isArray(value) && value.length === 3 && value.every(Number.isFinite);

function createViewer(THREE, host) {
  const viewport = host.querySelector(".viewport");
  const message = host.querySelector(".message");
  const tooltip = host.querySelector(".tooltip");
  const clock = host.querySelector(".scene-time");
  const reset = host.querySelector("[data-reset]");
  const renderer = new THREE.WebGLRenderer({antialias: true, alpha: false});
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setClearColor("#f4f6fb");
  viewport.appendChild(renderer.domElement);
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(42, 1, 0.01, 10000);
  camera.up.set(0, 0, 1);
  scene.add(new THREE.AmbientLight(0xffffff, 1.4));
  const light = new THREE.DirectionalLight(0xffffff, 2.4);
  light.position.set(12, -16, 25);
  scene.add(light);
  const boxes = new Map();
  const geometry = new THREE.BoxGeometry(1, 1, 1);
  const edges = new THREE.EdgesGeometry(geometry);
  const edgeMaterial = new THREE.LineBasicMaterial({color: "#42526a", transparent: true, opacity: 0.35});
  const ray = new THREE.Raycaster();
  const mouse = new THREE.Vector2();
  const target = new THREE.Vector3();
  let grid = null, bounds = null, theta = -Math.PI / 4, phi = 0.86, radius = 20, baseRadius = 20;
  let pointer = null, lastUpdate = 0, lastScene = "", frame = null, disposed = false;

  function fit() {
    if (!bounds) return;
    const min = bounds.min, max = bounds.max;
    target.set((min[0] + max[0]) / 2, (min[1] + max[1]) / 2, (min[2] + max[2]) / 2);
    baseRadius = Math.max(5, Math.hypot(max[0] - min[0], max[1] - min[1], max[2] - min[2]) * 1.35);
    radius = baseRadius; theta = -Math.PI / 4; phi = 0.86;
    camera.far = Math.max(1000, baseRadius * 30);
    camera.updateProjectionMatrix();
  }

  function resize() {
    const width = Math.max(1, viewport.clientWidth), height = Math.max(1, viewport.clientHeight);
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
  }
  const observer = new ResizeObserver(resize);
  observer.observe(viewport);
  reset.onclick = fit;

  function showDetails(event) {
    const rect = renderer.domElement.getBoundingClientRect();
    mouse.set((event.clientX - rect.left) / rect.width * 2 - 1, -(event.clientY - rect.top) / rect.height * 2 + 1);
    ray.setFromCamera(mouse, camera);
    const hit = ray.intersectObjects(Array.from(boxes.values(), entry => entry.mesh), false)[0];
    if (!hit) { tooltip.style.display = "none"; return; }
    const row = hit.object.userData.row;
    let text = row.label || row.id;
    if (row.state) text += "\n" + row.state;
    if (row.detail) text += "\n" + (typeof row.detail === "string" ? row.detail : JSON.stringify(row.detail));
    tooltip.textContent = text;
    tooltip.style.display = "block";
    tooltip.style.left = Math.max(8, Math.min(event.clientX - rect.left + 12, host.clientWidth - 330)) + "px";
    tooltip.style.top = Math.max(45, event.clientY - rect.top + 53) + "px";
  }

  function pointerDown(event) {
    pointer = {id: event.pointerId, x: event.clientX, y: event.clientY, pan: event.button === 2 || event.shiftKey};
    renderer.domElement.setPointerCapture(event.pointerId);
    tooltip.style.display = "none";
    event.preventDefault();
  }
  function pointerMove(event) {
    if (!pointer) { showDetails(event); return; }
    const dx = event.clientX - pointer.x, dy = event.clientY - pointer.y;
    pointer.x = event.clientX; pointer.y = event.clientY;
    if (pointer.pan) {
      const forward = camera.getWorldDirection(new THREE.Vector3());
      const right = forward.clone().cross(camera.up).normalize();
      const up = right.clone().cross(forward).normalize();
      target.addScaledVector(right, -dx * radius * 0.0015);
      target.addScaledVector(up, dy * radius * 0.0015);
    } else {
      theta -= dx * 0.006;
      phi = Math.max(0.06, Math.min(1.48, phi + dy * 0.006));
    }
  }
  function pointerUp(event) {
    if (pointer && pointer.id === event.pointerId) pointer = null;
  }
  function wheel(event) {
    radius = Math.max(baseRadius * 0.1, Math.min(baseRadius * 10, radius * Math.exp(event.deltaY * 0.001)));
    event.preventDefault();
  }
  const canvas = renderer.domElement;
  canvas.addEventListener("pointerdown", pointerDown);
  canvas.addEventListener("pointermove", pointerMove);
  canvas.addEventListener("pointerup", pointerUp);
  canvas.addEventListener("pointercancel", pointerUp);
  canvas.addEventListener("wheel", wheel, {passive: false});
  canvas.addEventListener("contextmenu", event => event.preventDefault());
  canvas.addEventListener("pointerleave", () => { tooltip.style.display = "none"; });

  function update(data) {
    host.style.height = (data.height || 560) + "px";
    const value = data.scene || {};
    const signature = JSON.stringify(value);
    if (signature === lastScene) return;
    lastScene = signature;
    const now = performance.now();
    const duration = lastUpdate ? Math.max(100, Math.min(900, now - lastUpdate)) : 0;
    lastUpdate = now;
    clock.textContent = value.preview === true ? "Fabrikvorschau · Noch nicht simuliert"
      : Number.isFinite(value.time) ? `3D-Fabrik · ${value.time.toFixed(2)} h` : "3D-Fabrik";
    if (!Array.isArray(value.objects) || !value.objects.length) {
      for (const entry of boxes.values()) { scene.remove(entry.mesh); entry.mesh.material.dispose(); }
      boxes.clear();
      if (grid) { scene.remove(grid); grid.geometry.dispose(); grid.material.dispose(); grid = null; }
      bounds = null;
      message.textContent = value.preview === true ? "Die Vorschau erscheint nach gültigen Layoutangaben."
        : "Die Fabrikansicht erscheint nach dem Start der Simulation.";
      message.style.display = "block";
      return;
    }
    if (value.bounds && finite3(value.bounds.min) && finite3(value.bounds.max)) {
      const first = bounds === null;
      const changed = first || JSON.stringify(bounds) !== JSON.stringify(value.bounds);
      bounds = value.bounds;
      if (changed) {
        if (first || value.preview === true) fit();
        if (grid) { scene.remove(grid); grid.geometry.dispose(); grid.material.dispose(); }
        const span = Math.max(bounds.max[0] - bounds.min[0], bounds.max[1] - bounds.min[1], 6) * 1.3;
        grid = new THREE.GridHelper(span, 20, 0xc5cfdc, 0xe2e8f0);
        grid.rotation.x = Math.PI / 2;
        grid.position.set((bounds.min[0] + bounds.max[0]) / 2, (bounds.min[1] + bounds.max[1]) / 2, -0.02);
        scene.add(grid);
      }
    }
    const present = new Set();
    for (const row of value.objects) {
      if (!row.id || row.position_known === false || !finite3(row.position) || !finite3(row.size)) continue;
      if (!row.size.every(size => size > 0)) continue;
      present.add(row.id);
      let entry = boxes.get(row.id);
      if (!entry) {
        const material = new THREE.MeshStandardMaterial({roughness: 0.72, metalness: 0.08});
        const mesh = new THREE.Mesh(geometry, material);
        mesh.add(new THREE.LineSegments(edges, edgeMaterial));
        mesh.position.fromArray(row.position);
        entry = {mesh, from: mesh.position.clone(), to: mesh.position.clone(), started: now, duration: 0};
        boxes.set(row.id, entry); scene.add(mesh);
      }
      const moving = row.kind === "robot" || row.kind === "job";
      entry.from.copy(entry.mesh.position); entry.to.fromArray(row.position);
      entry.started = now; entry.duration = moving ? duration : 0;
      entry.mesh.scale.fromArray(row.size);
      const color = typeof row.color === "string" && /^(#[0-9a-f]{3,8}|[a-z]+)$/i.test(row.color) ? row.color : COLORS[row.kind] || "#8c9aad";
      entry.mesh.material.color.set(color);
      entry.mesh.material.transparent = row.kind === "store";
      entry.mesh.material.opacity = row.kind === "store" ? 0.65 : 1;
      entry.mesh.userData.row = row;
    }
    for (const [id, entry] of boxes) {
      if (!present.has(id)) { scene.remove(entry.mesh); entry.mesh.material.dispose(); boxes.delete(id); }
    }
    message.style.display = boxes.size ? "none" : "block";
    resize();
  }

  function dispose() {
    if (disposed) return;
    disposed = true; cancelAnimationFrame(frame); observer.disconnect();
    for (const entry of boxes.values()) entry.mesh.material.dispose();
    boxes.clear(); geometry.dispose(); edges.dispose(); edgeMaterial.dispose();
    if (grid) { grid.geometry.dispose(); grid.material.dispose(); }
    renderer.dispose(); canvas.remove(); reset.onclick = null;
  }
  function draw(now) {
    if (!host.isConnected) { dispose(); return; }
    camera.position.set(target.x + radius * Math.cos(theta) * Math.sin(phi), target.y + radius * Math.sin(theta) * Math.sin(phi), target.z + radius * Math.cos(phi));
    camera.lookAt(target);
    for (const entry of boxes.values()) {
      const fraction = entry.duration ? Math.min(1, (now - entry.started) / entry.duration) : 1;
      entry.mesh.position.lerpVectors(entry.from, entry.to, fraction);
    }
    renderer.render(scene, camera);
    frame = requestAnimationFrame(draw);
  }
  resize(); frame = requestAnimationFrame(draw);
  return {update, dispose};
}

export default function(component) {
  const {parentElement, data} = component;
  const host = parentElement.querySelector("[data-scene-root]");
  let state = host.__spinemlScene;
  if (!state) {
    state = {pending: data || {}, viewer: null, removed: false};
    host.__spinemlScene = state;
    loadThree().then(THREE => {
      if (state.removed || !host.isConnected) return;
      try { state.viewer = createViewer(THREE, host); state.viewer.update(state.pending); }
      catch (error) { host.querySelector(".message").textContent = "3D ist hier nicht verfügbar: " + error.message; }
    }).catch(error => { host.querySelector(".message").textContent = "Die 3D-Bibliothek konnte nicht geladen werden: " + error.message; });
  }
  state.pending = data || {};
  if (state.viewer) state.viewer.update(state.pending);
  return () => {
    // Datenupdates benutzen denselben DOM-Knoten und behalten die Kamera.
    // Erst beim tatsächlichen Verlassen der Seite GPU-Ressourcen freigeben.
    setTimeout(() => {
      if (!host.isConnected) { state.removed = true; state.viewer?.dispose(); }
    }, 0);
  };
}
