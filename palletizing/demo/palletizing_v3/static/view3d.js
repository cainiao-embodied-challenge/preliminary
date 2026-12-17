import * as THREE from "./vendor3d/three-0.170.0/three.module.js";
import { OrbitControls } from "./vendor3d/three-0.170.0/controls/OrbitControls.js";
import { GLTFLoader } from "./vendor3d/three-0.170.0/loaders/GLTFLoader.js";

const vector = (value, length) => Array.isArray(value) && value.length === length && value.every(Number.isFinite);
const dimensions = (value) => vector(value, 3) && value.every((n) => n > 0);
const poseValid = (value) => vector(value?.position, 3) && vector(value?.quaternion, 4)
  && Math.hypot(...value.quaternion) > 1e-8;
const setPose = (target, value) => {
  target.position.fromArray(value.position);
  // SAPIEN supplies [w, x, y, z]; Three.js stores [x, y, z, w]. World remains Z-up.
  const [w, x, y, z] = value.quaternion;
  target.quaternion.set(x, y, z, w).normalize();
};
const applyColor = (material, color) => {
  if ((vector(color, 3) || vector(color, 4)) && color.every((n) => n >= 0 && n <= 1)) {
    material.color.setRGB(color[0], color[1], color[2], THREE.LinearSRGBColorSpace);
    if (color.length === 4) {
      material.opacity = color[3];
      material.transparent = color[3] < 1;
    }
  } else if (typeof color === "string" && /^#[0-9a-f]{6}$/i.test(color)) material.color.set(color);
  return material;
};
const materialFor = (color, fallback = 0xbda37c) => applyColor(
  new THREE.MeshStandardMaterial({color: fallback, roughness: 0.72, metalness: 0.08}), color);

function textLabel(value, color = "#ffffff") {
  const canvas = document.createElement("canvas");
  canvas.width = 256;
  canvas.height = 64;
  const context = canvas.getContext("2d");
  context.fillStyle = "#202629da";
  context.fillRect(0, 0, canvas.width, canvas.height);
  context.fillStyle = color;
  context.font = "600 28px sans-serif";
  context.textAlign = "center";
  context.textBaseline = "middle";
  context.fillText(String(value).slice(0, 36), 128, 32, 240);
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  const sprite = new THREE.Sprite(new THREE.SpriteMaterial({map: texture, depthWrite: false}));
  sprite.scale.set(.13, .0325, 1);
  return sprite;
}

function outline(geometry, color) {
  return new THREE.LineSegments(new THREE.EdgesGeometry(geometry), new THREE.LineBasicMaterial({color}));
}

function disposeTrees(roots, textures = true) {
  const geometries = new Set();
  const materials = new Set();
  const maps = new Set();
  const skeletons = new Set();
  for (const root of roots) root?.traverse((item) => {
    if (item.geometry) geometries.add(item.geometry);
    if (item.skeleton) skeletons.add(item.skeleton);
    for (const material of Array.isArray(item.material) ? item.material : [item.material]) {
      if (!material) continue;
      materials.add(material);
      if (textures) for (const value of Object.values(material)) if (value?.isTexture) maps.add(value);
    }
  });
  geometries.forEach((geometry) => geometry.dispose());
  materials.forEach((material) => material.dispose());
  skeletons.forEach((skeleton) => skeleton.dispose());
  const images = new Set();
  maps.forEach((texture) => {
    texture.dispose();
    if (texture.source?.data) images.add(texture.source.data);
  });
  images.forEach((image) => image.close?.());
}

function cloneVisual(source, color) {
  const result = source.clone(true);
  // Instances own geometry/material; embedded textures remain owned by the per-run asset cache.
  result.traverse((item) => {
    if (item.geometry) item.geometry = item.geometry.clone();
    if (item.material) item.material = Array.isArray(item.material)
      ? item.material.map((material) => applyColor(material.clone(), color)) : applyColor(item.material.clone(), color);
  });
  return result;
}

export function visualURL(value, page = window.location.href) {
  if (typeof value !== "string" || !value) throw new Error("网格缺少受控 URL");
  const base = new URL("./api/visual/", page);
  const url = new URL(value, page); // Keep the DSW proxy prefix, not the module/static directory.
  const key = url.pathname.slice(base.pathname.length);
  if (url.origin !== base.origin || !url.pathname.startsWith(base.pathname)
      || !/^[a-zA-Z0-9_-][a-zA-Z0-9_.-]*\.glb$/.test(key)
      || key.includes("..") || url.username || url.password || url.search || url.hash) {
    throw new Error("网格 URL 不在同源 visual 白名单路径");
  }
  return url.href;
}

function validateGLB(buffer) {
  if (buffer.byteLength < 20 || buffer.byteLength > 32 * 1024 * 1024) throw new Error("GLB 大小无效（上限 32 MiB）");
  const view = new DataView(buffer);
  if (view.getUint32(0, true) !== 0x46546c67 || view.getUint32(4, true) !== 2
      || view.getUint32(8, true) !== buffer.byteLength || view.getUint32(16, true) !== 0x4e4f534a) {
    throw new Error("只支持自包含 GLB 2.0 visual 网格");
  }
  const length = view.getUint32(12, true);
  if (length > buffer.byteLength - 20) throw new Error("GLB JSON 区段无效");
  const json = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 20, length)));
  if ([...(json.buffers ?? []), ...(json.images ?? [])].some((entry) => entry.uri != null)) {
    throw new Error("GLB 必须嵌入缓冲区和纹理，禁止外部资源");
  }
  if (json.skins?.length || json.animations?.length) throw new Error("visual 网格须为静态刚体，运动仅来自实际 link 位姿");
}

export class View3D {
  constructor({canvas, status, caption, reset, fit, auto, display = {}, viewpoints = {}, onSelect = () => {}}) {
    Object.assign(this, {canvas, status, caption, resetButton: reset, fitButton: fit, auto, display, viewpoints, onSelect});
    this.disposed = false;
    this.lost = false;
    this.generation = 0;
    this.runId = null;
    this.instance = null;
    this.tick = -1;
    this.assets = new Map();
    this.visuals = new Map();
    this.links = new Map();
    this.boxes = new Map();
    this.pallets = new Map();
    this.zones = new Map();
    this.selection = null;
    this.pickStart = null;
    this.raycaster = new THREE.Raycaster();
    this.errors = new Map();
    this.dirty = true;
    this.needsInitialFit = true;
    this.listeners = [];
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x3b3e40);
    this.world = new THREE.Group();
    this.scene.add(this.world);
    this.scene.add(new THREE.AmbientLight(0xffffff, 1.6));
    const light = new THREE.DirectionalLight(0xffffff, 2.7);
    light.position.set(2, -3, 5);
    this.scene.add(light);
    this.grid = new THREE.GridHelper(4, 40, 0x89949a, 0x676e73);
    this.grid.rotation.x = Math.PI / 2;
    this.grid.position.z = -.002;
    this.scene.add(this.grid);
    this.axes = new THREE.Group();
    const axisLines = new THREE.AxesHelper(.7);
    axisLines.setColors("#ff4c4c", "#38d86a", "#478dff");
    this.axes.add(axisLines);
    for (const [letter, axis, color] of [["X", 0, "#ff6666"], ["Y", 1, "#63e28a"], ["Z", 2, "#70a7ff"]]) {
      const label = textLabel(letter, color);
      label.position.setComponent(axis, .74);
      label.scale.set(.09, .025, 1);
      this.axes.add(label);
    }
    this.scene.add(this.axes);
    this.helpers = new THREE.Group();
    this.scene.add(this.helpers);
    this.camera = new THREE.PerspectiveCamera(45, 1, 0.005, 100);
    this.camera.up.set(0, 0, 1);
    this.camera.position.set(1.4, -1.8, 1.3);
    try {
      this.renderer = new THREE.WebGLRenderer({canvas, antialias: true, powerPreference: "low-power"});
      this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      this.renderer.outputColorSpace = THREE.SRGBColorSpace;
      this.controls = new OrbitControls(this.camera, canvas);
      this.controls.enableDamping = true;
      this.controls.screenSpacePanning = true;
      this.controls.minDistance = 0.02;
      this.controls.maxDistance = 50;
      this.controls.target.set(0, 0, 0.25);
      this.controls.update();
      this.controls.saveState();
      this.on(this.controls, "change", () => { this.dirty = true; });
      this.on(this.controls, "start", () => { auto.checked = false; this.needsInitialFit = false; });
      this.on(canvas, "pointerdown", (event) => {
        canvas.focus({preventScroll: true});
        this.pickStart = event.button === 0 && !event.shiftKey && !event.ctrlKey
          ? {id: event.pointerId, x: event.clientX, y: event.clientY, moved: false} : null;
        event.stopPropagation();
      });
      this.on(canvas, "pointermove", (event) => {
        if (this.pickStart && Math.hypot(event.clientX - this.pickStart.x, event.clientY - this.pickStart.y) > 5) this.pickStart.moved = true;
      });
      this.on(canvas, "pointerup", (event) => {
        if (this.pickStart?.id === event.pointerId && !this.pickStart.moved) this.pick(event.clientX, event.clientY);
        this.pickStart = null;
      });
      this.on(canvas, "pointercancel", () => { this.pickStart = null; });
      for (const type of ["pointermove", "pointerup", "pointercancel", "click", "dblclick"]) {
        this.on(canvas, type, (event) => event.stopPropagation());
      }
      this.on(canvas, "wheel", (event) => { event.preventDefault(); event.stopPropagation(); }, {passive: false});
      this.on(canvas, "contextmenu", (event) => { event.preventDefault(); event.stopPropagation(); });
      this.on(reset, "click", () => {
        auto.checked = false;
        this.controls.reset();
        this.fitCamera(true);
        this.dirty = true;
      });
      this.on(fit, "click", () => this.fitCamera());
      this.on(auto, "change", () => { if (auto.checked) this.fitCamera(); });
      for (const [name, input] of Object.entries(display)) this.on(input, "change", () => this.applyDisplay());
      for (const [name, button] of Object.entries(viewpoints)) this.on(button, "click", () => this.setView(name));
      this.applyDisplay();
      this.on(canvas, "webglcontextlost", (event) => {
        event.preventDefault();
        this.lost = true;
        this.message("WebGL 上下文丢失；相机和仿真控制不受影响。等待恢复或刷新页面。", "bad");
        this.setEnabled(false);
      });
      this.on(canvas, "webglcontextrestored", () => {
        this.lost = false;
        this.dirty = true;
        this.setEnabled(this.runId != null);
        this.showStatus();
      });
      this.observer = new ResizeObserver(() => this.resize());
      this.observer.observe(canvas.parentElement);
      this.resize();
      this.animate();
    } catch (error) {
      this.dispose();
      throw error;
    }
    this.setEnabled(false);
  }

  on(target, type, handler, options) {
    target.addEventListener(type, handler, options);
    this.listeners.push(() => target.removeEventListener(type, handler, options));
  }

  setEnabled(enabled) {
    this.resetButton.disabled = !enabled;
    this.fitButton.disabled = !enabled;
    this.auto.disabled = !enabled;
    for (const input of [...Object.values(this.display), ...Object.values(this.viewpoints)]) input.disabled = !enabled;
  }

  applyDisplay() {
    this.grid.visible = this.display.grid?.checked ?? true;
    this.axes.visible = this.display.axes?.checked ?? true;
    this.helpers.visible = this.display.zones?.checked ?? true;
    for (const entry of this.boxes.values()) this.styleBox(entry);
    this.dirty = true;
  }

  styleBox(entry) {
    const transparent = this.display.transparent?.checked ?? false;
    entry.mesh.material.opacity = transparent ? .50 : 1;
    entry.mesh.material.transparent = transparent;
    entry.mesh.material.depthWrite = !transparent;
    entry.mesh.material.color.set(transparent ? "#9fb8cb" : entry.value.color ?? "#bda37c");
    entry.label.visible = this.display.labels?.checked ?? true;
    entry.edge.material.color.set(this.selection?.kind === "box" && this.selection.id === String(entry.value.id) ? "#ffda75" : "#d0d9df");
  }

  setView(name) {
    this.auto.checked = false;
    this.needsInitialFit = false;
    const direction = {top: [0.001, -.001, 1], front: [1, 0, .015], side: [0, -1, .015]}[name];
    this.camera.position.copy(this.controls.target).add(new THREE.Vector3(...direction));
    this.fitCamera();
  }

  pick(x, y) {
    if (!this.runId || this.lost) return;
    const rect = this.canvas.getBoundingClientRect();
    this.world.updateMatrixWorld(true);
    this.camera.updateMatrixWorld(true);
    this.raycaster.setFromCamera(new THREE.Vector2((x - rect.left) / rect.width * 2 - 1, 1 - (y - rect.top) / rect.height * 2), this.camera);
    const targets = [...this.boxes.values(), ...this.pallets.values()].map((entry) => entry.mesh);
    const hits = this.raycaster.intersectObjects(targets, false);
    const hit = hits[0]?.object;
    this.selection = hit ? hit.userData.selection : null;
    this.refreshSelection();
  }

  refreshSelection() {
    let value = null;
    if (this.selection) {
      const map = this.selection.kind === "box" ? this.boxes : this.pallets;
      value = map.get(this.selection.id)?.value ?? null;
      if (!value) this.selection = null;
    }
    for (const entry of this.boxes.values()) this.styleBox(entry);
    for (const [id, entry] of this.pallets) entry.mesh.material.emissive.set(this.selection?.kind === "pallet" && this.selection.id === id ? "#574320" : "#000000");
    this.onSelect(value ? {...value, kind: this.selection.kind} : null);
    this.dirty = true;
  }

  syncZones(values) {
    const seen = new Set();
    for (const zone of values) {
      if (typeof zone.name !== "string" || !dimensions(zone.size) || !poseValid(zone)) continue;
      seen.add(zone.name);
      const signature = JSON.stringify([zone.size, zone.color]);
      let entry = this.zones.get(zone.name);
      if (entry?.signature !== signature) {
        if (entry) { entry.group.removeFromParent(); disposeTrees([entry.group]); }
        const group = new THREE.Group();
        const geometry = new THREE.BoxGeometry(...zone.size);
        const material = new THREE.MeshBasicMaterial({color: zone.color ?? "#88a4b7", transparent: true, opacity: .07, depthWrite: false});
        group.add(new THREE.Mesh(geometry, material), outline(geometry, "#9eafb8"));
        const label = textLabel({source: "源托", A: "目标托 A", B: "目标托 B", handoff: "下游交接", buffer: "缓冲位"}[zone.name] ?? zone.name);
        label.position.set(0, 0, zone.size[2]/2 + .035);
        group.add(label);
        this.helpers.add(group);
        entry = {group, signature};
        this.zones.set(zone.name, entry);
      }
      setPose(entry.group, zone);
    }
    for (const [id, entry] of this.zones) if (!seen.has(id)) {
      entry.group.removeFromParent(); disposeTrees([entry.group]); this.zones.delete(id);
    }
  }

  message(value, tone = "idle") {
    this.status.textContent = value;
    this.status.dataset.tone = tone;
    this.status.hidden = !value;
  }

  showStatus() {
    if (this.lost || this.disposed) return;
    this.caption.textContent = this.runId == null ? "等待场景" : `同步步 ${this.tick} · Z↑`;
    const loading = [...this.assets.values()].some((entry) => !entry.settled);
    if (this.errors.size) this.message(`3D 部分不可用：${[...this.errors.values()].join("；")}。不影响 RGB / 控制；可重置回合或刷新重试。`, "bad");
    else if (loading) this.message("正在加载同源真实 visual 网格…");
    else if (!this.world.children.length) this.message("等待实际场景对象；不生成替代机器人。");
    else this.message("");
  }

  resize() {
    if (this.disposed) return;
    const {width, height} = this.canvas.parentElement.getBoundingClientRect();
    if (width <= 0 || height <= 0) return;
    this.renderer.setSize(Math.round(width), Math.round(height), false);
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    if (this.auto.checked && this.runId != null) this.fitCamera();
    this.dirty = true;
  }

  animate() {
    if (this.disposed) return;
    this.animation = requestAnimationFrame(() => this.animate());
    if (this.lost || document.hidden) return;
    const changed = this.controls.update();
    if (!changed && !this.dirty) return;
    try {
      this.renderer.render(this.scene, this.camera);
      this.dirty = false;
    } catch {
      this.lost = true;
      this.setEnabled(false);
      this.message("WebGL 渲染失败；三路相机与控制仍可使用，请刷新重试。", "bad");
    }
  }

  fitCamera(resetDirection = false) {
    if (this.disposed || this.lost) return;
    this.world.updateMatrixWorld(true);
    const bounds = new THREE.Box3();
    this.world.traverse((item) => {
      if (!item.geometry) return;
      for (let parent = item; parent; parent = parent.parent) if (!parent.visible) return;
      if (!item.geometry.boundingBox) item.geometry.computeBoundingBox();
      bounds.union(item.geometry.boundingBox.clone().applyMatrix4(item.matrixWorld));
    });
    if (bounds.isEmpty()) return;
    const sphere = bounds.getBoundingSphere(new THREE.Sphere());
    const vertical = THREE.MathUtils.degToRad(this.camera.fov / 2);
    const horizontal = Math.atan(Math.tan(vertical) * this.camera.aspect);
    const radius = Math.max(sphere.radius, 0.05);
    const distance = radius / Math.sin(Math.min(vertical, horizontal)) * 1.18;
    const direction = resetDirection ? new THREE.Vector3(1.4, -1.8, 1.1).normalize()
      : this.camera.position.clone().sub(this.controls.target).normalize();
    if (direction.lengthSq() < 0.5) direction.set(1, -1, 1).normalize();
    this.controls.target.copy(sphere.center);
    this.camera.position.copy(sphere.center).addScaledVector(direction, distance);
    this.camera.near = Math.max(0.001, radius / 1000);
    this.camera.far = Math.max(100, distance + radius * 20);
    this.camera.updateProjectionMatrix();
    this.controls.minDistance = Math.max(0.005, radius * 0.02);
    this.controls.maxDistance = Math.max(50, distance * 10);
    this.controls.update();
    this.controls.saveState();
    this.needsInitialFit = [...this.assets.values()].some((entry) => !entry.settled);
    this.dirty = true;
  }

  clearRun() {
    this.generation += 1;
    for (const entry of this.assets.values()) entry.controller.abort();
    disposeTrees([...this.visuals.values()].map((entry) => entry.group), false);
    disposeTrees([...this.boxes.values(), ...this.pallets.values()].map((entry) => entry.mesh));
    // Dispose shared asset textures only after all visual instances have been removed.
    const templates = [...this.assets.values()].flatMap((entry) => entry.scenes ?? []);
    disposeTrees(templates);
    this.world.clear();
    disposeTrees([this.helpers]);
    this.helpers.clear();
    for (const map of [this.assets, this.visuals, this.links, this.boxes, this.pallets, this.zones, this.errors]) map.clear();
    this.selection = this.pickStart = null;
    this.onSelect(null);
    this.runId = null;
    this.tick = -1;
    this.needsInitialFit = true;
    this.dirty = true;
    this.setEnabled(false);
  }

  update(data, expectedRun, mode, instance) {
    if (this.disposed) return;
    if (this.runId !== expectedRun || this.instance !== instance) {
      this.clearRun();
      this.instance = instance;
    }
    if (!data || !expectedRun || data.run_id !== expectedRun) {
      if (this.runId != null) this.clearRun();
      this.caption.textContent = "等待场景";
      if (!this.lost) this.message(mode === "loading" ? "场景初始化中，等待实际位姿…"
        : data ? "忽略旧回合 3D 数据，等待本回合同步。" : "服务未提供 view3d（旧版兼容），相机与控制仍可用。");
      return;
    }
    if (!Number.isFinite(data.tick) || ![data.links, data.boxes, data.pallets, data.robot_manifest].every(Array.isArray)) {
      this.clearRun();
      if (!this.lost) this.message("3D 数据格式不完整：需要 tick、links、boxes、pallets 和 robot_manifest。", "bad");
      return;
    }
    if (data.tick < this.tick) return;
    this.runId = expectedRun;
    this.tick = data.tick;
    this.errors.delete("state");
    try {
      this.syncLinks(data.links, data.robot_manifest);
      this.syncSolids(this.boxes, data.boxes, "id", "箱件");
      this.syncSolids(this.pallets, data.pallets, "name", "托盘");
      this.syncZones(data.zones ?? []);
      this.refreshSelection();
      this.setEnabled(!this.lost);
      if (this.auto.checked || this.needsInitialFit) this.fitCamera(this.needsInitialFit);
      this.dirty = true;
      this.showStatus();
    } catch (error) {
      this.errors.set("state", error.message);
      this.showStatus();
    }
  }

  syncSolids(map, values, idField, kind) {
    const present = new Set();
    this.errors.delete(kind);
    for (const value of values) {
      const id = value?.[idField];
      if (id == null || !dimensions(value.size) || !poseValid(value)) {
        this.errors.set(kind, `${kind}尺寸或位姿无效`);
        continue;
      }
      const key = String(id);
      if (present.has(key)) { this.errors.set(kind, `${kind} ID 重复`); continue; }
      present.add(key);
      const signature = JSON.stringify([value.size, value.color]);
      let entry = map.get(key);
      if (entry && entry.signature !== signature) {
        this.world.remove(entry.mesh);
        disposeTrees([entry.mesh]);
        map.delete(key);
        entry = null;
      }
      if (!entry) {
        const mesh = new THREE.Mesh(new THREE.BoxGeometry(...value.size), materialFor(value.color));
        mesh.name = `${kind}:${key}`;
        entry = {mesh, signature};
        const box = kind === "箱件";
        mesh.userData.selection = {kind: box ? "box" : "pallet", id: key};
        if (box) {
          entry.edge = outline(mesh.geometry, "#d0d9df");
          entry.label = textLabel(key);
          entry.label.scale.set(.045, .01125, 1);
          entry.label.position.z = value.size[2]/2 + .009;
          mesh.add(entry.edge, entry.label);
        } else {
          entry.edge = outline(mesh.geometry, "#4a3524");
          mesh.add(entry.edge);
        }
        map.set(key, entry);
        this.world.add(mesh);
      }
      entry.value = value;
      if (kind === "箱件") this.styleBox(entry);
      setPose(entry.mesh, value);
    }
    // Active lists are authoritative: remove sealed/shipped boxes and retired pallet batches.
    for (const [key, entry] of map) if (!present.has(key)) {
      this.world.remove(entry.mesh);
      disposeTrees([entry.mesh]);
      map.delete(key);
    }
  }

  syncLinks(poses, manifest) {
    const actual = new Map(poses.filter((pose) => typeof pose?.name === "string" && poseValid(pose)).map((pose) => [pose.name, pose]));
    const present = new Set();
    const neededLinks = new Set();
    this.errors.delete("manifest");
    this.errors.delete("links");
    manifest.forEach((spec, index) => {
      const key = JSON.stringify([spec?.link, spec?.name, index]);
      if (typeof spec?.link !== "string" || !poseValid(spec) || !["mesh", "box", "cylinder"].includes(spec.type)) {
        this.errors.set("manifest", "robot_manifest 缺少有效 local 位姿、link 或几何类型");
        return;
      }
      if ((spec.type === "box" && !dimensions(spec.size)) || (spec.type === "cylinder"
          && !(Number.isFinite(spec.radius) && spec.radius > 0 && Number.isFinite(spec.length) && spec.length > 0))) {
        this.errors.set("manifest", "robot_manifest 几何尺寸无效");
        return;
      }
      present.add(key);
      neededLinks.add(spec.link);
      let link = this.links.get(spec.link);
      if (!link) {
        link = new THREE.Group();
        link.name = spec.link;
        this.links.set(spec.link, link);
        this.world.add(link);
      }
      link.visible = actual.has(spec.link);
      if (link.visible) setPose(link, actual.get(spec.link));
      else this.errors.set("links", "部分 visual 缺少实际世界 link 位姿，已隐藏而非伪造运动");
      const signature = JSON.stringify(spec);
      let entry = this.visuals.get(key);
      if (entry?.signature === signature) return;
      if (entry) {
        entry.group.removeFromParent();
        disposeTrees([entry.group], false);
      }
      this.errors.delete(key);
      const group = new THREE.Group();
      group.name = spec.name ?? key;
      setPose(group, spec);
      entry = {group, signature};
      this.visuals.set(key, entry);
      link.add(group);
      if (spec.type === "mesh") {
        const generation = this.generation;
        try {
          this.loadAsset(spec.url).then((source) => {
            if (this.disposed || this.generation !== generation || this.visuals.get(key) !== entry) return;
            group.add(cloneVisual(source, spec.color));
            if (this.auto.checked || this.needsInitialFit) this.fitCamera(this.needsInitialFit);
            this.dirty = true;
            this.showStatus();
          }).catch((error) => {
            if (this.generation === generation && this.visuals.get(key) === entry) {
              this.errors.set(key, `${group.name}：${error.message}`);
              this.showStatus();
            }
          });
        } catch (error) { this.errors.set(key, `${group.name}：${error.message}`); }
      } else {
        let geometry;
        if (spec.type === "box") geometry = new THREE.BoxGeometry(...spec.size);
        else {
          // Manifest primitives follow URDF's local Z axis, not SAPIEN's native cylinder X axis.
          geometry = new THREE.CylinderGeometry(spec.radius, spec.radius, spec.length, 32);
          geometry.rotateX(Math.PI / 2);
        }
        group.add(new THREE.Mesh(geometry, materialFor(spec.color, 0xc3c8cf)));
      }
    });
    for (const [key, entry] of this.visuals) if (!present.has(key)) {
      entry.group.removeFromParent();
      disposeTrees([entry.group], false);
      this.visuals.delete(key);
      this.errors.delete(key);
    }
    for (const [name, group] of this.links) if (!neededLinks.has(name)) {
      group.removeFromParent();
      this.links.delete(name);
    }
  }

  loadAsset(value) {
    const url = visualURL(value);
    const cached = this.assets.get(url);
    if (cached) return cached.promise;
    const controller = new AbortController();
    const generation = this.generation;
    const entry = {controller, settled: false, scenes: null};
    this.assets.set(url, entry);
    entry.promise = (async () => {
      const timer = setTimeout(() => controller.abort(), 15000);
      try {
        const response = await fetch(url, {signal: controller.signal, credentials: "same-origin", redirect: "error"});
        if (!response.ok) throw new Error(`网格 HTTP ${response.status}`);
        if (Number(response.headers.get("Content-Length")) > 32 * 1024 * 1024) throw new Error("网格超过 32 MiB");
        const buffer = await response.arrayBuffer();
        if (controller.signal.aborted || generation !== this.generation || this.disposed) throw new Error("资源所属回合已结束");
        validateGLB(buffer);
        const manager = new THREE.LoadingManager();
        let resourceFailed = false;
        manager.onError = () => { resourceFailed = true; };
        manager.setURLModifier((resource) => {
          if (resource.startsWith(`blob:${window.location.origin}/`)) return resource;
          throw new Error("禁止 GLB 访问外部资源");
        });
        const loader = new GLTFLoader(manager);
        // Use img/blob (already permitted by the strict CSP), not ImageBitmapLoader's fetch(blob).
        loader.register((parser) => {
          parser.textureLoader = new THREE.TextureLoader(manager);
          return {name: "LOCAL_CSP_EMBEDDED_TEXTURES"};
        });
        const gltf = await loader.parseAsync(buffer, new URL(".", url).href);
        if (resourceFailed) {
          disposeTrees(gltf.scenes);
          throw new Error("GLB 嵌入纹理加载失败");
        }
        if (controller.signal.aborted || generation !== this.generation || this.disposed) {
          disposeTrees(gltf.scenes);
          throw new Error("资源所属回合已结束");
        }
        entry.scenes = gltf.scenes;
        return gltf.scene;
      } catch (error) {
        if (error.name === "AbortError") throw new Error("网格加载取消或超时");
        throw error;
      } finally {
        clearTimeout(timer);
        entry.settled = true;
      }
    })();
    return entry.promise;
  }

  dispose({loseContext = false} = {}) {
    if (this.disposed) return;
    this.disposed = true;
    cancelAnimationFrame(this.animation);
    this.observer?.disconnect();
    this.listeners.splice(0).forEach((remove) => remove());
    this.controls?.dispose();
    this.clearRun();
    disposeTrees([this.axes, this.grid]);
    this.renderer?.dispose();
    if (loseContext) this.renderer?.forceContextLoss();
  }
}
