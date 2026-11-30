// -----------------------------------------------------------------------------
// RaveDancer3D: a real rigged 3D woman dancing centre stage, rendered as a
// neon outline (inverted hulls over a black occluding body) so she matches
// the 2D Rave Dancer aesthetic. She wears the Wub creature's own animated
// eyes and mouth as a live face billboard, gold star pasties, devil/angel
// props, and dances a procedural beat-driven groove (hips sway, body rolls,
// arm waves, shimmies, kick-steps cycled as moves) plus beat-pulse bounce.
// Procedural deltas compose on top of each model's own bind pose, so every
// rig dances without any mocap retarget step.
//
// Models (all open-licensed, see registry.json):
//   tanktop / reddress / casual / street / greendress ... CC0 by Quaternius
//   mannequin ........................................ CC-BY 3.0 by J-Toastie
//   dance source ..................................... three.js example asset
// If WebGL or a model fails, the caller falls back to the 2D RaveDancer.
// -----------------------------------------------------------------------------

import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";

/** Per-frame audio analysis driving the dancer. */
export interface RaveDancerEnv {
  drums: number;
  bass: number;
  vocals: number;
  other: number;
  mix: number;
  bpm: number;
  section: string;
}

export interface Dancer3DModelDef {
  id: string;
  label: string;
  file: string;
  license: string;
  credit?: string;
  rig?: string;
  altClips?: string[];
}

interface Dancer3DRegistry {
  // Legacy mocap fields (unused by the procedural groove, kept optional so
  // older registry files still parse).
  sambaSource?: string;
  sambaClip?: string;
  models: Dancer3DModelDef[];
}

const FALLBACK_MODELS: Dancer3DModelDef[] = [
  { id: "tanktop", label: "TANK TOP", file: "models/dancers/tanktop.glb", license: "CC0 by Quaternius" },
  { id: "reddress", label: "RED DRESS", file: "models/dancers/reddress.glb", license: "CC0 by Quaternius" },
  { id: "casual", label: "CASUAL", file: "models/dancers/casual.glb", license: "CC0 by Quaternius" },
  { id: "street", label: "STREET", file: "models/dancers/street.glb", license: "CC0 by Quaternius" },
  { id: "greendress", label: "GREEN DRESS", file: "models/dancers/greendress.glb", license: "CC0 by Quaternius", altClips: ["Kick_Left", "Kick_Right", "Wave"] },
  { id: "mannequin", label: "MANNEQUIN", file: "models/dancers/mannequin.glb", license: "CC-BY 3.0 by J-Toastie", credit: "Animated Character Base by J-Toastie, CC-BY 3.0", rig: "mixamo" },
];

const normBone = (s: string): string =>
  s.toLowerCase().replace(/[^a-z]/g, "").replace(/^(mixamorig|characterarmature|humanarmature|armature)/, "");

// Canonical slots we need from any humanoid rig.
const SLOTS = [
  "hips", "spine", "chest", "neck", "head",
  "shoulderL", "upperarmL", "lowerarmL", "handL",
  "shoulderR", "upperarmR", "lowerarmR", "handR",
  "upperlegL", "lowerlegL", "footL",
  "upperlegR", "lowerlegR", "footR",
] as const;

function matchSlot(bones: THREE.Bone[], slot: string): THREE.Bone | null {
  const side = slot.endsWith("L") ? "l" : slot.endsWith("R") ? "r" : "";
  const core = slot.replace(/[LR]$/, "").toLowerCase();
  const cands: Array<{ bone: THREE.Bone; score: number }> = [];
  for (const b of bones) {
    const n = normBone(b.name);
    if (side === "l" && !(n.includes("left") || n.endsWith("l"))) continue;
    if (side === "r" && !(n.includes("right") || n.endsWith("r"))) continue;
    let score = -1;
    if (core === "hips" && (n.includes("hip") || n.includes("pelvis"))) score = 10;
    else if (core === "spine" && (n === "spine" || n === "abdomen")) score = 10;
    else if (core === "chest" && (n === "chest" || n === "torso" || n === "upperchest" || n === "spine1" || n === "spine2")) score = 9;
    else if (core === "neck" && n.includes("neck")) score = 10;
    else if (core === "head" && n === "head") score = 10;
    else if (core === "shoulder" && (n.includes("shoulder") || n.includes("clavicle"))) score = 9;
    else if (core === "upperarm" && (n.includes("upperarm") || ((n === "arm" || n.endsWith("arm")) && !n.includes("fore")))) score = 10;
    else if (core === "lowerarm" && (n.includes("lowerarm") || n.includes("forearm") || n.includes("elbow"))) score = 10;
    else if (core === "hand" && (n.includes("hand") || n.includes("palm") || n.includes("wrist"))) score = 8;
    else if (core === "upperleg" && (n.includes("upperleg") || n.includes("upleg") || n.includes("thigh"))) score = 10;
    else if (core === "lowerleg" && (n.includes("lowerleg") || n === "leg" || (n.endsWith("leg") && !n.includes("upleg")) || n.includes("shin") || n.includes("calf") || n.includes("knee"))) score = 10;
    else if (core === "foot" && (n.includes("foot") || n.includes("ankle"))) score = 10;
    if (score >= 0) cands.push({ bone: b, score });
  }
  cands.sort((a, b) => b.score - a.score);
  return cands.length > 0 ? cands[0].bone : null;
}

const _grooveEuler = new THREE.Euler();
const _grooveQuat = new THREE.Quaternion();

function allBones(root: THREE.Object3D): THREE.Bone[] {
  const out: THREE.Bone[] = [];
  root.traverse((o: THREE.Object3D) => {
    if ((o as THREE.Bone).isBone) out.push(o as THREE.Bone);
  });
  return out;
}

// Outline hulls bake a normal-offset copy of each mesh's geometry once at
// load (CPU-side, in geometry units). The inflated clone skips the mesh's
// own transform untouched, so the rim is uniform and pose-correct no matter
// how the rig is authored (centimeter rigs, origin-based meshes, ...).
// (Object-space scaling was tried: it zooms the skinned offsets instead of
// inflating the surface, throwing displaced shells across the scene.)
function inflatedGeo(
  geo: THREE.BufferGeometry,
  mesh: THREE.Object3D,
  worldAmount: number
): THREE.BufferGeometry | null {
  const p = geo.attributes.position as THREE.BufferAttribute | undefined;
  const n = geo.attributes.normal as THREE.BufferAttribute | undefined;
  if (!p || !n || p.count !== n.count) return null;
  const ws = new THREE.Vector3();
  mesh.getWorldScale(ws);
  const s = Math.max(Math.abs(ws.x), Math.abs(ws.y), Math.abs(ws.z), 1e-6);
  const amount = worldAmount / s;
  const g = geo.clone();
  const gp = g.attributes.position as THREE.BufferAttribute;
  const gn = g.attributes.normal as THREE.BufferAttribute;
  // Weld-averaged normals: low-poly parts often carry split vertices with
  // diverging normals at seams and hard edges; displacing along those raw
  // normals tears the shell into spikes. Averaging by position first keeps
  // the inflated shell smooth.
  const keyOf = (i: number): string =>
    gp.getX(i).toFixed(4) + "," + gp.getY(i).toFixed(4) + "," + gp.getZ(i).toFixed(4);
  const acc = new Map<string, [number, number, number, number]>();
  for (let i = 0; i < gp.count; i++) {
    const k = keyOf(i);
    let a = acc.get(k);
    if (!a) { a = [0, 0, 0, 0]; acc.set(k, a); }
    a[0] += gn.getX(i); a[1] += gn.getY(i); a[2] += gn.getZ(i); a[3] += 1;
  }
  const nx = new THREE.Vector3();
  for (let i = 0; i < gp.count; i++) {
    const a = acc.get(keyOf(i))!;
    nx.set(a[0] / a[3], a[1] / a[3], a[2] / a[3]);
    if (nx.lengthSq() < 1e-12) nx.set(gn.getX(i), gn.getY(i), gn.getZ(i));
    nx.normalize();
    gp.setXYZ(
      i,
      gp.getX(i) + nx.x * amount,
      gp.getY(i) + nx.y * amount,
      gp.getZ(i) + nx.z * amount
    );
  }
  gp.needsUpdate = true;
  g.computeBoundingSphere();
  g.computeBoundingBox();
  return g;
}

function starShape(outer: number, inner: number): THREE.Shape {  const shape = new THREE.Shape();
  for (let k = 0; k < 10; k++) {
    const a = (k / 10) * Math.PI * 2 - Math.PI / 2;
    const r = k % 2 === 0 ? outer : inner;
    const x = Math.cos(a) * r;
    const y = Math.sin(a) * r;
    if (k === 0) shape.moveTo(x, y);
    else shape.lineTo(x, y);
  }
  shape.closePath();
  return shape;
}

interface GltfBundle {
  scene: THREE.Group;
  clips: THREE.AnimationClip[];
}

export class RaveDancer3D {
  public variant: "devil" | "angel" = "devil";

  private canvas: HTMLCanvasElement | null = null;
  private renderer: THREE.WebGLRenderer | null = null;
  private scene: THREE.Scene | null = null;
  private camera: THREE.PerspectiveCamera | null = null;

  private faceCanvas: HTMLCanvasElement | null = null;
  private faceTexture: THREE.CanvasTexture | null = null;

  private registry: Dancer3DRegistry | null = null;
  private loader = new GLTFLoader();
  private bundleCache = new Map<string, GltfBundle>();

  private model: THREE.Group | null = null;
  private modelId = "";
  private loadToken = 0;
  // Bind-pose snapshot: the groove applies relative offsets, never absolute
  // mocap quaternions, so it cannot fold a rig it was not authored for.
  private bindPose = new Map<string, { p: THREE.Vector3; q: THREE.Quaternion }>();
  private bones = new Map<string, THREE.Bone>();
  private modelHeight = 1.7;
  private baseY = 0;
  private ready = false;
  private visible = true;

  private time = 0;
  private beatPulse = 0;
  private lastKick = 0;
  private glow = 0;
  // Breast jiggle: underdamped vertical springs pumped by each kick.
  private jiggle = 0;
  private jiggleV = 0;
  private pastyJ = 0;
  private pastyV = 0;

  private propGroup: THREE.Group | null = null;
  private facePlane: THREE.Mesh | null = null;
  private tailSegs: THREE.Object3D[] = [];
  private wingL: THREE.Object3D | null = null;
  private wingR: THREE.Object3D | null = null;
  private halo: THREE.Mesh | null = null;
  private rimColor = new THREE.Color("#ff4a18");

  private camRight = new THREE.Vector3(1, 0, 0);
  private camUp = new THREE.Vector3(0, 1, 0);
  private camFwd = new THREE.Vector3(0, 0, -1);
  private tmpPos = new THREE.Vector3();

  public attach(canvas: HTMLCanvasElement | null): boolean {
    this.canvas = canvas;
    if (!canvas) return false;
    try {
      this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
    } catch {
      this.renderer = null;
      return false;
    }
    this.renderer.setClearColor(0x000000, 0);
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(32, 1, 0.05, 60);
    this.camera.position.set(0, 1.0, 3.2);
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x220033, 0.9));
    const key = new THREE.DirectionalLight(0xffffff, 1.6);
    key.position.set(2, 3, 4);
    this.scene.add(key);
    const rim = new THREE.DirectionalLight(0xff66cc, 0.8);
    rim.position.set(-3, 2, -2);
    this.scene.add(rim);
    this.resize();
    return true;
  }

  public attachFace(canvas: HTMLCanvasElement | null): void {
    this.faceCanvas = canvas;
    if (this.faceTexture) {
      this.faceTexture.dispose();
      this.faceTexture = null;
    }
  }

  public setVisible(on: boolean): void {
    this.visible = on;
    if (this.canvas) this.canvas.style.display = on ? "block" : "none";
  }

  public isReady(): boolean {
    return this.ready && this.model !== null;
  }

  public getModelId(): string {
    return this.modelId;
  }

  public async getModels(): Promise<Dancer3DModelDef[]> {
    if (this.registry) return this.registry.models;
    const base = import.meta.env.BASE_URL;
    try {
      const res = await fetch(`${base}models/dancers/registry.json`);
      if (res.ok) {
        const reg = (await res.json()) as Dancer3DRegistry;
        if (reg && Array.isArray(reg.models) && reg.models.length > 0) {
          this.registry = reg;
          return reg.models;
        }
      }
    } catch {
      // Fall through to the embedded fallback list.
    }
    this.registry = { models: FALLBACK_MODELS };
    return FALLBACK_MODELS;
  }

  private resolveUrl(path: string): string {
    if (/^https?:\/\//.test(path)) return path;
    return `${import.meta.env.BASE_URL}${path}`;
  }

  private loadBundle(url: string): Promise<GltfBundle> {
    const hit = this.bundleCache.get(url);
    if (hit) return Promise.resolve(hit);
    return new Promise((resolve, reject) => {
      this.loader.load(
        url,
        (gltf: any) => {
          const bundle = { scene: gltf.scene, clips: gltf.animations || [] };
          this.bundleCache.set(url, bundle);
          resolve(bundle);
        },
        undefined,
        (err: any) => reject(err)
      );
    });
  }

  private findSkinned(root: THREE.Object3D): THREE.SkinnedMesh | null {
    let found: THREE.SkinnedMesh | null = null;
    root.traverse((o: THREE.Object3D) => {
      if (!found && (o as THREE.SkinnedMesh).isSkinnedMesh) found = o as THREE.SkinnedMesh;
    });
    return found;
  }

  public async selectModel(id: string): Promise<boolean> {
    if (!this.renderer || !this.scene || !this.camera || !this.canvas) return false;
    const models = await this.getModels();
    const def = models.find((m) => m.id === id) || models[0];
    if (!def) return false;
    if (this.model && this.scene) {
      this.model.traverse((o: THREE.Object3D) => {
        const mesh = o as THREE.SkinnedMesh;
        if (mesh.isSkinnedMesh && mesh.geometry) mesh.geometry.dispose();
      });
      const oldHullGeos = this.model.userData.hullGeos as THREE.BufferGeometry[] | undefined;
      if (oldHullGeos) for (const g of oldHullGeos) g.dispose();
      this.scene.remove(this.model);
      this.model = null;
    }
    this.bindPose.clear();
    // Remove the previous model's props from the scene (stars, bikini,
    // tail, face...). Dropping the reference without removing leaks a full
    // extra set of clothes into the scene on every model switch.
    if (this.propGroup) {
      if (this.propGroup.parent) this.propGroup.parent.remove(this.propGroup);
      this.propGroup.traverse((o: THREE.Object3D) => {
        const mesh = o as THREE.Mesh;
        if (mesh.isMesh) {
          if (mesh.geometry) mesh.geometry.dispose();
          const mat = mesh.material as THREE.Material | THREE.Material[] | undefined;
          if (Array.isArray(mat)) mat.forEach((m) => m.dispose());
          else if (mat) mat.dispose();
        }
      });
      this.propGroup = null;
    }
    this.facePlane = null;
    this.faceTexture = null;
    this.tailSegs = [];
    this.wingL = null;
    this.wingR = null;
    this.halo = null;
    this.ready = false;
    // Ignore stale resolutions if the user picked another model meanwhile.
    const token = ++this.loadToken;
    try {
      const { scene: group } = await this.loadBundle(this.resolveUrl(def.file));
      if (token !== this.loadToken) return false;
      this.model = group;
      this.modelId = def.id;
      this.scene.add(group);
      const skinned = this.findSkinned(group);
      if (!skinned || !skinned.skeleton) return false;

      // Black occluding body + neon inverted-hull outlines.
      this.rimColor.set(this.variant === "angel" ? "#9fe9ff" : "#ff4a18");
      const meshes: THREE.SkinnedMesh[] = [];
      group.traverse((o: THREE.Object3D) => {
        if ((o as THREE.SkinnedMesh).isSkinnedMesh) meshes.push(o as THREE.SkinnedMesh);
      });
      for (const mesh of meshes) {
        // Visible black: occludes the lightshow behind her AND writes depth
        // for the hulls. (colorWrite:false turns out to skip the draw on some
        // drivers, which starves the hulls of their depth reference.)
        mesh.material = new THREE.MeshBasicMaterial({ color: "#000000" });
        mesh.frustumCulled = false;
        mesh.renderOrder = 1;
        const parent = mesh.parent || group;
        for (const pass of [
          // Bold neon core: opaque, uniform normal-offset shell.
          { rim: 0.06, opacity: 1.0, additive: false },
          // Hot outer halo: additive so it blooms over bright scenes.
          { rim: 0.15, opacity: 0.7, additive: true },
        ]) {
          const hullGeo = inflatedGeo(mesh.geometry, mesh, pass.rim);
          if (!hullGeo) continue;
          const hullGeos = (group.userData.hullGeos as THREE.BufferGeometry[] | undefined) || [];
          group.userData.hullGeos = hullGeos;
          hullGeos.push(hullGeo);
          const hull = new THREE.SkinnedMesh(hullGeo, new THREE.MeshBasicMaterial({
            color: this.rimColor.clone(),
            side: THREE.BackSide,
            transparent: pass.additive,
            opacity: pass.opacity,
            blending: pass.additive ? THREE.AdditiveBlending : THREE.NormalBlending,
            depthWrite: !pass.additive,
          }));
          hull.skeleton = mesh.skeleton;
          hull.bindMode = mesh.bindMode;
          hull.bindMatrix.copy(mesh.bindMatrix);
          hull.bindMatrixInverse.copy(mesh.bindMatrixInverse);
          // Same local transform as the source mesh: the baked-in normal
          // offset is the whole rim, so no pivot math is needed (or wanted).
          hull.position.copy(mesh.position);
          hull.quaternion.copy(mesh.quaternion);
          hull.scale.copy(mesh.scale);
          hull.frustumCulled = false;
          hull.renderOrder = 2;
          parent.add(hull);
        }
      }

      this.bones = this.findBones(group);
      // Frame the camera on the BODY (before hulls inflate the bounds).
      const bbox = new THREE.Box3();
      for (const mesh of meshes) {
        mesh.updateWorldMatrix(true, false);
        mesh.geometry.computeBoundingBox();
        bbox.expandByObject(mesh);
      }
      const center = bbox.getCenter(new THREE.Vector3());
      const size = bbox.getSize(new THREE.Vector3());
      this.modelHeight = Math.max(0.5, size.y);
      this.baseY = -bbox.min.y;
      group.position.y = this.baseY;
      const dist = Math.max(1.6, size.length() * 1.9);
      this.camera.position.set(center.x, center.y + size.y * 0.06, center.z + dist);
      this.camera.lookAt(center.x, center.y, center.z);
      this.camera.updateProjectionMatrix();

      // Groove: snapshot every slotted bone's bind transform. The per-frame
      // update composes small relative offsets on top, so the dance can
      // never fold a rig the way absolute mocap quaternions did.
      for (const [slot, b] of this.bones) {
        this.bindPose.set(slot, { p: b.position.clone(), q: b.quaternion.clone() });
      }

      this.buildProps(group);
      this.ready = true;
      return true;
    } catch {
      this.model = null;
      this.ready = false;
      return false;
    }
  }

  private findBones(root: THREE.Object3D): Map<string, THREE.Bone> {
    const bones = allBones(root);
    const out = new Map<string, THREE.Bone>();
    for (const slot of SLOTS) {
      const b = matchSlot(bones, slot);
      if (b) out.set(slot, b);
    }
    return out;
  }

  private buildProps(group: THREE.Group): void {
    const props = new THREE.Group();
    props.renderOrder = 5;
    if (group.parent) group.parent.add(props);
    else this.scene?.add(props);
    this.propGroup = props;

    const h = this.modelHeight;
    const gold = new THREE.MeshBasicMaterial({ color: "#ffd76a", side: THREE.DoubleSide, transparent: true, opacity: 0.95 });
    for (const sd of [-1, 1]) {
      const star = new THREE.Mesh(new THREE.ShapeGeometry(starShape(0.030 * h, 0.014 * h)), gold);
      star.name = `pastie${sd < 0 ? "L" : "R"}`;
      props.add(star);
    }

    if (this.variant === "devil") {
      this.tailSegs = [];
      const tailRoot = new THREE.Group();
      tailRoot.name = "tailRoot";
      props.add(tailRoot);
      let parent: THREE.Object3D = tailRoot;
      const tailMat = new THREE.MeshBasicMaterial({ color: "#ff5a24" });
      for (let i = 0; i < 5; i++) {
        const seg = new THREE.Group();
        const cone = new THREE.Mesh(new THREE.ConeGeometry(0.018 * h * (1 - i * 0.14), 0.075 * h, 7), tailMat);
        cone.rotation.x = Math.PI;
        cone.position.y = -0.037 * h;
        seg.add(cone);
        seg.position.y = i === 0 ? 0 : -0.07 * h;
        parent.add(seg);
        parent = seg;
        this.tailSegs.push(seg);
      }
      const tip = new THREE.Mesh(new THREE.OctahedronGeometry(0.030 * h), new THREE.MeshBasicMaterial({ color: "#ff2a12" }));
      tip.scale.y = 1.5;
      tip.position.y = -0.09 * h;
      parent.add(tip);
    } else {
      const wingMat = new THREE.MeshBasicMaterial({ color: "#bfefff", side: THREE.DoubleSide, transparent: true, opacity: 0.9 });
      const mkWing = (sd: number): THREE.Group => {
        const wing = new THREE.Group();
        const shape = new THREE.Shape();
        shape.moveTo(0, 0);
        shape.quadraticCurveTo(sd * 0.16 * h, 0.20 * h, sd * 0.30 * h, 0.34 * h);
        shape.quadraticCurveTo(sd * 0.26 * h, 0.18 * h, sd * 0.27 * h, 0.10 * h);
        shape.quadraticCurveTo(sd * 0.20 * h, 0.12 * h, sd * 0.21 * h, 0.02 * h);
        shape.quadraticCurveTo(sd * 0.13 * h, 0.04 * h, 0, 0);
        wing.add(new THREE.Mesh(new THREE.ShapeGeometry(shape, 6), wingMat));
        return wing;
      };
      this.wingL = mkWing(-1);
      this.wingR = mkWing(1);
      props.add(this.wingL);
      props.add(this.wingR);
      this.halo = new THREE.Mesh(
        new THREE.TorusGeometry(0.055 * h, 0.008 * h, 8, 40),
        new THREE.MeshBasicMaterial({ color: "#dff4ff", transparent: true, opacity: 0.95 })
      );
      this.halo.rotation.x = Math.PI / 2.2;
      props.add(this.halo);
    }

    if (this.faceCanvas) {
      this.faceTexture = new THREE.CanvasTexture(this.faceCanvas);
      this.faceTexture.colorSpace = THREE.SRGBColorSpace;
      const faceMat = new THREE.MeshBasicMaterial({ map: this.faceTexture, transparent: true, depthTest: true });
      this.facePlane = new THREE.Mesh(new THREE.PlaneGeometry(0.30 * h, 0.24 * h), faceMat);
      this.facePlane.renderOrder = 4;
      props.add(this.facePlane);
    }
  }

  private boneWorld(slot: string, out: THREE.Vector3): boolean {
    const b = this.bones.get(slot);
    if (!b) return false;
    b.getWorldPosition(out);
    return true;
  }

  /** Set a bone to bind-quaternion composed with small XYZ offsets. */
  private poseBone(slot: string, ex: number, ey: number, ez: number): void {
    const b = this.bones.get(slot);
    const bind = this.bindPose.get(slot);
    if (!b || !bind) return;
    _grooveEuler.set(ex, ey, ez);
    _grooveQuat.setFromEuler(_grooveEuler);
    b.quaternion.copy(bind.q).multiply(_grooveQuat);
  }

  /**
   * Beat-driven groove. One move per 8 beats, cycled across 8 moves; DROP
   * sections raise amplitude. All angles are small relative offsets, so any
   * humanoid rig stays sane no matter its rest pose.
   */
  private applyGroove(env: RaveDancerEnv, bpm: number): void {
    const t = this.time;
    const beatHz = bpm / 60;
    const w = Math.PI * 2 * beatHz;
    const snap = 1 + this.beatPulse * 1.1;
    const energy = (0.35 + 0.65 * Math.min(1, env.mix)) * (env.section === "DROP" ? 1.3 : 1.0);
    const A = energy * snap;
    const half = w * t * 0.5;
    const sw = Math.sin(half);
    const swQ = Math.sin(half + Math.PI / 2);
    const move = Math.floor((t * beatHz) / 8) % 8;

    // Torso groove: hips lead, spine/chest counter-sway with phase lag.
    // Sexy bias: big hip rolls, booty-bounce on the off-beat, deep body rolls.
    const sexy = env.section === "DROP" ? 1.35 : 1.0;
    const hipCircle = move === 5 ? 2.0 : 1.0;
    const twerk = move === 7 || env.section === "DROP" ? 0.13 * A * Math.sin(2 * w * t) : 0;
    this.poseBone("hips", 0.08 * A * Math.sin(w * t) + twerk, 0.20 * A * sw * hipCircle * sexy, 0.15 * A * swQ * hipCircle * sexy);
    const roll = move === 6 ? 2.2 : 1.2;
    this.poseBone("spine", roll * 0.07 * A * Math.sin(w * t + 0.6), -0.12 * A * sw * sexy, -0.09 * A * swQ * sexy);
    this.poseBone("chest", roll * 0.08 * A * Math.sin(w * t + 1.2), -0.10 * A * Math.sin(half + 0.6) * sexy, 0.07 * A * sw * sexy);
    this.poseBone("neck", 0.06 * A * Math.sin(w * t * 2), (0.09 + (move === 2 || move === 3 ? 0.12 : 0)) * A * Math.sin(half * 0.5 + 1), 0);
    this.poseBone("head", 0.06 * A * Math.sin(w * t * 2 + 0.4), (0.06 + (move === 2 || move === 3 ? 0.10 : 0)) * A * Math.sin(half * 0.5), 0);

    // Arms. Bind is a T-pose, so a negative-L / positive-R Z offset lowers
    // the arms toward the body; moves pick height + wave style.
    let base = 0.6;
    let waveAmp = 0.28;
    let waveHz = 1.0;
    let up = 0;
    if (move === 1) { base = 1.5; waveAmp = 0.35; }          // arms up
    else if (move === 2 || move === 3) { base = 0.7; waveAmp = 0.5; waveHz = 2.0; } // big single waves
    else if (move === 4) { base = 0.9; waveAmp = 0.12; waveHz = 4.0; } // shimmy
    else if (move === 5) { base = 0.15; waveAmp = 0.2; }     // low groove
    else if (move === 7) { base = 1.1; waveAmp = 0.4; waveHz = 2.0; } // step-touch snap
    if (move === 2) up = 1; else if (move === 3) up = -1;
    const wv = Math.sin(w * t * waveHz);
    const wvQ = Math.sin(w * t * waveHz + Math.PI / 2);
    // Left arm: wave leads; right arm: mirrored (or resting on moves 2/3).
    const lWave = (move === 3 ? 0.25 : 1) * waveAmp * (move === 2 ? wvQ : wv);
    const rWave = (move === 2 ? 0.25 : 1) * waveAmp * (move === 2 ? wv : wvQ);
    this.poseBone("shoulderL", 0, 0, -0.1 * A * wv);
    this.poseBone("shoulderR", 0, 0, 0.1 * A * wv);
    this.poseBone("upperarmL", 0.1 * A * up * wv, 0, -base * A - lWave * A);
    this.poseBone("upperarmR", -0.1 * A * up * wv, 0, base * A + rWave * A);
    this.poseBone("lowerarmL", -0.35 * A - 0.25 * A * Math.max(0, wv), 0, 0);
    this.poseBone("lowerarmR", -0.35 * A - 0.25 * A * Math.max(0, wvQ), 0, 0);
    this.poseBone("handL", -0.1 * A * wv, 0, 0);
    this.poseBone("handR", -0.1 * A * wvQ, 0, 0);

    // Legs: deep knee bends, hip pops, step-touch struts.
    const stepL = move === 7 ? Math.max(0, Math.sin(half)) : 0.5 + 0.5 * Math.sin(half);
    const stepR = move === 7 ? Math.max(0, -Math.sin(half)) : 0.5 + 0.5 * Math.sin(half + Math.PI);
    this.poseBone("upperlegL", -0.22 * A * stepL * sexy, 0, 0.03 * A * sw);
    this.poseBone("upperlegR", -0.22 * A * stepR * sexy, 0, -0.03 * A * sw);
    this.poseBone("lowerlegL", 0.30 * A * stepL, 0, 0);
    this.poseBone("lowerlegR", 0.30 * A * stepR, 0, 0);
    this.poseBone("footL", 0.08 * A * stepL, 0, 0);
    this.poseBone("footR", 0.08 * A * stepR, 0, 0);
  }

  /**
   * Bounce a bone vertically off its bind position (chest jiggle). dyWorld is
   * in world units; rigs authored in centimeters carry ~100x ancestor scale,
   * so the offset is converted into the bone's local units.
   */
  private bounceBone(slot: string, dyWorld: number): void {
    const b = this.bones.get(slot);
    const bind = this.bindPose.get(slot);
    if (!b || !bind) return;
    b.position.copy(bind.p);
    const ws = new THREE.Vector3();
    b.getWorldScale(ws);
    const s = ws.y !== 0 ? Math.abs(ws.y) : 1;
    b.position.y += dyWorld / s;
  }

  public update(env: RaveDancerEnv, dt: number): void {
    if (!this.renderer || !this.scene || !this.camera || !this.model || !this.propGroup) return;
    const step = Math.min(0.08, Math.max(0.001, dt));
    this.time += step;
    const bpm = Math.min(200, Math.max(60, env.bpm || 126));

    const kick = env.drums;
    const rising = kick > 0.28 && kick > this.lastKick + 0.05;
    this.lastKick = this.lastKick * 0.82 + kick * 0.18;
    if (rising) this.beatPulse = 1;
    this.beatPulse = Math.max(0, this.beatPulse - step * 4.2);
    const glowTarget = 0.25 + 0.75 * env.mix;
    this.glow += (glowTarget - this.glow) * Math.min(1, step * 6);

    // Breast jiggle: each kick pumps two underdamped vertical springs —
    // a slow heavy one on the chest bone, a quicker one on the pasties.
    if (rising) {
      this.jiggleV += 2.6;
      this.pastyV += 3.4;
    }
    this.jiggleV += (-140 * this.jiggle - 9 * this.jiggleV) * step;
    this.jiggle += this.jiggleV * step;
    this.pastyV += (-180 * this.pastyJ - 7 * this.pastyV) * step;
    this.pastyJ += this.pastyV * step;
    this.jiggle = Math.max(-0.3, Math.min(0.3, this.jiggle));
    this.pastyJ = Math.max(-0.3, Math.min(0.3, this.pastyJ));

    // Procedural groove: relative offsets on the bind pose (never folds).
    this.applyGroove(env, bpm);

    const h = this.modelHeight;
    // Chest lags the bounce on its spring so the bust jiggles.
    this.bounceBone("chest", this.jiggle * 0.05 * h);
    const bounce = Math.sin(this.time * (bpm / 60) * Math.PI * 2) * 0.035 * h * (0.4 + 0.6 * env.drums);
    this.model.position.y = this.baseY + bounce + this.beatPulse * 0.02 * h;
    this.model.position.x = Math.sin(this.time * (bpm / 60) * Math.PI) * 0.03 * h;
    this.model.rotation.y = Math.sin(this.time * 0.5) * 0.12;

    if (!this.camera || !this.propGroup) return;
    this.camRight.set(1, 0, 0).applyQuaternion(this.camera.quaternion);
    this.camUp.set(0, 1, 0).applyQuaternion(this.camera.quaternion);
    this.camera.getWorldDirection(this.tmpPos);
    const fwdX = this.tmpPos.x;
    const fwdY = this.tmpPos.y;
    const fwdZ = this.tmpPos.z;
    const fwd = new THREE.Vector3(fwdX, fwdY, fwdZ);
    const camRight = this.camRight;
    const camUp = this.camUp;
    const place = (obj: THREE.Object3D | null, bone: string, rx: number, uy: number, fw: number) => {
      if (!obj) return;
      if (!this.boneWorld(bone, this.tmpPos)) { obj.visible = false; return; }
      obj.visible = true;
      obj.position.copy(this.tmpPos)
        .addScaledVector(camRight, rx * h)
        .addScaledVector(camUp, uy * h)
        // NOTE: fwd points from the camera into the scene, so a positive fw
        // offset must go AGAINST fwd to sit between the bone and the viewer.
        .addScaledVector(fwd, -fw * h);
      if (this.camera) obj.quaternion.copy(this.camera.quaternion);
    };

    if (this.facePlane && this.faceTexture && this.boneWorld("head", this.tmpPos)) {
      const headPos = this.tmpPos.clone();
      this.tmpPos.copy(this.camera.position).sub(headPos).normalize();
      this.facePlane.position.copy(headPos).addScaledVector(this.tmpPos, 0.10 * h);
      this.facePlane.quaternion.copy(this.camera.quaternion);
      this.faceTexture.needsUpdate = true;
    }

    const chest = this.bones.get("chest") ? "chest" : "spine";
    const hips = this.bones.get("hips") ? "hips" : "spine";
    for (const child of this.propGroup.children) {
      if (child.name === "pastieL") place(child, chest, -0.058, 0.10, 0.10);
      else if (child.name === "pastieR") place(child, chest, 0.058, 0.10, 0.10);
      // Pasties ride the jiggle spring with extra lag so the bust bounces.
      if (child.name === "pastieL" || child.name === "pastieR") {
        child.position.y += this.pastyJ * 0.04 * h;
      }
    }
    if (this.variant === "devil") {
      const tailRoot = this.propGroup.getObjectByName("tailRoot");
      if (tailRoot && this.boneWorld(hips, this.tmpPos)) {
        // Behind the body, away from the viewer (fwd points into the scene).
        tailRoot.position.copy(this.tmpPos).addScaledVector(fwd, 0.06 * h);
        if (this.camera) tailRoot.quaternion.copy(this.camera.quaternion);
      }
      const sway = Math.sin(this.time * 5.2) * 0.25 + this.beatPulse * 0.5;
      this.tailSegs.forEach((seg, i) => {
        seg.rotation.x = 0.35 + Math.sin(this.time * 5.2 - i * 0.85) * 0.22;
        seg.rotation.z = sway * (0.4 + i * 0.18);
      });
    } else {
      if (this.boneWorld(chest, this.tmpPos)) {
        const flap = Math.sin(this.time * 2.4) * 0.22 + this.beatPulse * 0.25;
        if (this.wingL) {
          this.wingL.position.copy(this.tmpPos).addScaledVector(camRight, -0.10 * h).addScaledVector(camUp, 0.05 * h);
          if (this.camera) {
            this.wingL.quaternion.copy(this.camera.quaternion);
            this.wingL.rotateZ(flap);
          }
        }
        if (this.wingR) {
          this.wingR.position.copy(this.tmpPos).addScaledVector(camRight, 0.10 * h).addScaledVector(camUp, 0.05 * h);
          if (this.camera) {
            this.wingR.quaternion.copy(this.camera.quaternion);
            this.wingR.rotateZ(-flap);
          }
        }
      }
      if (this.halo && this.boneWorld("head", this.tmpPos) && this.camera) {
        this.halo.position.copy(this.tmpPos).addScaledVector(camUp, 0.16 * h);
        this.halo.quaternion.copy(this.camera.quaternion);
        this.halo.rotateX(Math.PI / 2.2);
      }
    }
  }

  public draw(): void {
    if (!this.visible || !this.renderer || !this.scene || !this.camera || !this.canvas) return;
    this.resize();
    this.renderer.render(this.scene, this.camera);
  }

  private resize(): void {
    if (!this.renderer || !this.canvas || !this.camera) return;
    const rect = this.canvas.getBoundingClientRect();
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = Math.max(160, Math.round((rect.width || 640) * dpr));
    const h = Math.max(120, Math.round((rect.height || 400) * dpr));
    const cur = new THREE.Vector2();
    this.renderer.getSize(cur);
    if (cur.x !== w || cur.y !== h) {
      this.renderer.setSize(w, h, false);
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
    }
  }
}
