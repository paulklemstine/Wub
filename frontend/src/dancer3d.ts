// -----------------------------------------------------------------------------
// RaveDancer3D: a real rigged 3D woman dancing centre stage, rendered as a
// neon outline (fresnel-gated inverted hulls over a black occluding body)
// with an audio-reactive rainbow ramp, so she matches the 2D Rave Dancer
// aesthetic. Her face is all light: rainbow eye orbs firing kick-pumped
// god-ray cones, plus a big 3D wub-bear mouth gadget (live lips + cavity
// opening with the voice, vowel-shaped) head-locked to the skull and
// shooting its own voice-driven beam. All head mounts ride the head bone,
// so everything stays glued through spins. She dances a library of real
// picked per 8-beat move, with a procedural beat-driven groove underneath
// as the blend base plus beat-pulse bounce.
// Procedural deltas compose on top of each model's own bind pose, so every
// rig stays sane no matter its rest pose.
//
// Models (all open-licensed, see registry.json):
//   mannequin ........................... CC-BY 3.0 by J-Toastie (male base)
//   clover .............................. CC-BY 4.0 by Brett Post (girl)
//   fbsomega_hiphop ..................... CC-BY 3.0 by fbsomega (woman, 19/19
//   mixamo, T-pose, baked hip-hop clip; 17 segmented meshes share 1 skeleton)
//   rocketbox_female .................... delisted per user (GLB kept on disk;
//   MeshoptDecoder wired for future compressed models)
//   mannequin_woman ..................... delisted: arms/legs hold funny (GLB kept on disk)
//   michelle ............................ delisted: red-freeze on select, cause unknown (GLB kept on disk)
//   ponytail / bgirl .................... delisted (didn't read well on stage;
//   GLBs kept on disk)
//   tanktop / reddress / casual / street / greendress ... CC0 by Quaternius
//   (delisted: A-pose rigs never retargeted cleanly; GLBs kept on disk)
//   kaykit_female_rogue / kaykit_female_mage ... delisted (stylized look
//   rejected on stage; GLBs kept on disk)
//   dance source ........................ Mixamo (Adobe), in-app use
// If WebGL or a model fails, the caller falls back to the 2D RaveDancer.
// -----------------------------------------------------------------------------

import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { MeshoptDecoder } from "three/addons/libs/meshopt_decoder.module.js";
import { MocapDriver } from "./mocap";
import { VERSION_INFO } from "./version";

/** Per-frame audio analysis driving the dancer. */
export interface RaveDancerEnv {
  drums: number;
  bass: number;
  vocals: number;
  other: number;
  mix: number;
  bpm: number;
  section: string;
  vowel?: string;
}

export interface Dancer3DModelDef {
  id: string;
  label: string;
  file: string;
  license: string;
  credit?: string;
  rig?: string;
  altClips?: string[];
  /** Static yaw (degrees) applied under the procedural sway so a rig
   * authored facing away from +Z can face the camera. */
  turnY?: number;
}

interface DancerClipDef {
  id: string;
  file: string;
  source?: string;
  moves?: number[];
}

type TailSegKind = "cone" | "tube" | "ball" | "bolt";

interface TailStyleDef {
  id: string;
  label: string;
  /** Segments in the chain. */
  segs: number;
  /** Segment length as a fraction of model height. */
  segLen: number;
  /** Base radius as a fraction of model height. */
  radius: number;
  kind: TailSegKind;
  /** Cycled per segment (rings, bands). */
  colors: number[];
  tip: "spade" | "tuft" | "ball" | "none";
  tipColor: number;
  /** Sway frequency, amplitude, and base curl. */
  freq: number;
  amp: number;
  curl: number;
  /** Back-spikes along each segment (dragon). */
  spikes?: boolean;
}

interface Dancer3DRegistry {
  // Legacy mocap fields (unused by the procedural groove, kept optional so
  // older registry files still parse).
  sambaSource?: string;
  sambaClip?: string;
  models: Dancer3DModelDef[];
  clips?: DancerClipDef[];
}

const FALLBACK_MODELS: Dancer3DModelDef[] = [
  { id: "mannequin", label: "MANNEQUIN", file: "models/dancers/mannequin.glb", license: "CC-BY 3.0 by J-Toastie", credit: "Animated Character Base by J-Toastie, CC-BY 3.0", rig: "mixamo" },
  { id: "clover", label: "CLOVER", file: "models/dancers/clover.glb", license: "CC-BY 4.0 by Brett Post", credit: "Stylized Low Poly Character by Brett Post, CC-BY 4.0", rig: "mixamo" },
];

// Library of real Mixamo dances, played through relative-motion
// retargeting. Each groove move picks a clip; the procedural groove keeps
// running underneath as the blend base and the no-mocap fallback. The live
// move→clip map comes from registry.json so new dances only need a GLB plus
// a registry entry; these constants are the offline fallback.
const MOCAP_CLIPS = [
  { id: "twerk", file: "models/dancers/mx_twerk.glb" },
  { id: "belly", file: "models/dancers/mx_belly.glb" },
  { id: "salsa", file: "models/dancers/mx_salsa.glb" },
  { id: "samba", file: "models/dancers/mx_samba.glb" },
  { id: "sexywalk", file: "models/dancers/mx_sexywalk.glb" },
];
const MOCAP_BY_MOVE = ["salsa", "samba", "sexywalk", "twerk", "salsa", "belly", "samba", "twerk"];

// Meme-tail casting: procedural segment chains driven by the same sway
// rig, so each style dances with the beat. All sizes are fractions of
// model height, like the rest of the prop system.
const TAIL_STYLES: TailStyleDef[] = [
  { id: "devil", label: "DEVIL", segs: 5, segLen: 0.085, radius: 0.018, kind: "cone", colors: [0xff5a24], tip: "spade", tipColor: 0xff2a12, freq: 5.2, amp: 0.25, curl: 0.35 },
  { id: "cat", label: "CAT", segs: 5, segLen: 0.075, radius: 0.011, kind: "tube", colors: [0x2e2e3a], tip: "tuft", tipColor: 0x2e2e3a, freq: 3.4, amp: 0.30, curl: 1.20 },
  { id: "fox", label: "FOX", segs: 6, segLen: 0.07, radius: 0.030, kind: "ball", colors: [0xe8762b], tip: "ball", tipColor: 0xf5efe2, freq: 2.2, amp: 0.32, curl: 0.55 },
  { id: "pika", label: "PIKACHU", segs: 4, segLen: 0.075, radius: 0.020, kind: "bolt", colors: [0xffd923], tip: "none", tipColor: 0xffd923, freq: 6.5, amp: 0.35, curl: 1.35 },
  { id: "bunny", label: "BUNNY", segs: 2, segLen: 0.05, radius: 0.028, kind: "ball", colors: [0xf2f2f5], tip: "none", tipColor: 0xf2f2f5, freq: 4.5, amp: 0.25, curl: 0.15 },
  { id: "dragon", label: "DRAGON", segs: 5, segLen: 0.085, radius: 0.020, kind: "cone", colors: [0x3fa34d], tip: "spade", tipColor: 0x1d6a2a, freq: 3.0, amp: 0.28, curl: 0.50, spikes: true },
  { id: "raccoon", label: "RACCOON", segs: 6, segLen: 0.075, radius: 0.016, kind: "tube", colors: [0x9aa0a8, 0x3a3f45], tip: "tuft", tipColor: 0x3a3f45, freq: 3.6, amp: 0.30, curl: 0.75 },
  { id: "monkey", label: "MONKEY", segs: 7, segLen: 0.08, radius: 0.009, kind: "tube", colors: [0x7a5230], tip: "none", tipColor: 0x7a5230, freq: 2.0, amp: 0.30, curl: 0.95 },
];

const normBone = (s: string): string =>
  s.toLowerCase().replace(/[^a-z0-9]/g, "").replace(/^(mixamorig|characterarmature|humanarmature|armature|biped|bip\d*)/, "").replace(/^([lr])(upperarm|forearm|lowerarm|arm|hand|finger|thigh|calf|shin|leg|foot|toe|clavicle|shoulder)/, (_m: string, sd: string, rest: string) => (sd === "l" ? "left" : "right") + rest);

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
    if (n.includes("left") && n.includes("right")) continue;
    // A bare trailing L/R only counts when no explicit side word is present
    // ("mixamorigLeftShoulder" ends in R but is NOT a right-side bone).
    if (side === "l" && n.includes("right")) continue;
    if (side === "r" && n.includes("left")) continue;
    if (side === "l" && !n.includes("left") && !n.endsWith("l")) continue;
    if (side === "r" && !n.includes("right") && !n.endsWith("r")) continue;
    let score = -1;
    if (core === "hips" && (n.includes("hip") || n.includes("pelvis"))) score = 10;
    else if (core === "spine" && (n.endsWith("spine") || n.endsWith("spine1") || n === "abdomen")) score = n === "spine" ? 11 : 10;
    else if (core === "chest" && (n.endsWith("chest") || n.endsWith("torso") || n.endsWith("upperchest") || n.endsWith("spine2"))) score = 9;
    else if (core === "neck" && n.includes("neck")) score = 10;
    else if (core === "head" && n.endsWith("head")) score = 10;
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
/** Beam local +Y: god-ray cones are authored apex-at-origin extending +Y. */
const _beamUp = new THREE.Vector3(0, 1, 0);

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

interface GltfBundle {
  scene: THREE.Group;
  clips: THREE.AnimationClip[];
}

export class RaveDancer3D {
  public variant: "devil" | "angel" = "devil";
  /** Meme-tail style id (see TAIL_STYLES). Rebuilt on demand, no reload. */
  public tailStyle = "devil";
  /** Tail visibility toggle. */
  public showTail = true;

  private canvas: HTMLCanvasElement | null = null;
  private renderer: THREE.WebGLRenderer | null = null;
  private scene: THREE.Scene | null = null;
  private camera: THREE.PerspectiveCamera | null = null;

  private faceCanvas: HTMLCanvasElement | null = null;
  private faceTexture: THREE.CanvasTexture | null = null;
  // Where the creature's face is painted inside its canvas (normalised
  // coords + draw scale). The plane counter-shifts by the drift each frame
  // so the eyes/mouth stay glued to the head bone instead of sliding around.
  private faceAnchor: { x: number; y: number; scale: number } | null = null;
  // Head-local anatomical frame captured at bind: face-forward and up in
  // the head bone's own space, so the billboard rides the exact face side
  // no matter how the head turns (verified: toes point +Z at bind).
  private faceFwdL = new THREE.Vector3(0, 0, 1);
  private faceUpL = new THREE.Vector3(0, 1, 0);
  // Head-local +X (the model's own left side), captured with the frame
  // above: the rainbow eye orbs ride the skull through any head turn.
  private faceSideL = new THREE.Vector3(1, 0, 0);
  // Rainbow eye orbs (mix/beat driven). World-space meshes in the prop
  // group, re-anchored to the head bone every frame like the face billboard.
  private eyeL: THREE.Mesh | null = null;
  private eyeR: THREE.Mesh | null = null;
  private eyeMat: THREE.ShaderMaterial | null = null;
  /** 3D wub-bear mouth gadget: the live bear mouth (lips + voice-opened
   * cavity, tongue, teeth, vowel-shaped) painted on a canvas plane, rigidly
   * head-locked (orientation derives from the head bone each frame) so it
   * rides the skull in 3D. Lip stroke hue-locks to the silhouette rim. */
  private mouthCanvas: HTMLCanvasElement | null = null;
  private mouthTex: THREE.CanvasTexture | null = null;
  private mouthPlane: THREE.Mesh | null = null;
  private mouthGroup: THREE.Group | null = null;
  private mouthBaseQ = new THREE.Quaternion();
  private eyeUniforms = {
    uTime: { value: 0 },
    uDrive: { value: 0.5 },
    uHue: { value: 0 },
    uR: { value: 1 },
  };
  private vocSmooth = 0;
  /** Skin-tight neon bikini (hull-shader bands at chest + hips) with
   * eye-orb nipple covers, plus eye-orb palm lights. Bands ride their bones'
   * orientation; orbs sit on the skin surface. All propGroup children. */
  private bikiniTop: THREE.Mesh | null = null;
  private bikiniBottom: THREE.Mesh | null = null;
  private nippleL: THREE.Mesh | null = null;
  private nippleR: THREE.Mesh | null = null;
  private palmL: THREE.Mesh | null = null;
  private palmR: THREE.Mesh | null = null;
  /** God-ray beams: additive cones rooted at the eye orbs (beat-driven)
   * and the mouth gadget (voice-driven), aimed along the head-forward axis
   * every frame so they stay glued through head turns. */
  private eyeBeamL: THREE.Mesh | null = null;
  private eyeBeamR: THREE.Mesh | null = null;
  private mouthBeam: THREE.Mesh | null = null;
  private beamEyeMat: THREE.ShaderMaterial | null = null;
  private beamMouthMat: THREE.ShaderMaterial | null = null;
  private beamEyeUniforms = {
    uTime: { value: 0 },
    uDrive: { value: 0.3 },
    uHue: { value: 0.0 },
    uLen: { value: 1 },
  };
  private beamMouthUniforms = {
    uTime: { value: 0 },
    uDrive: { value: 0.3 },
    uHue: { value: 0.45 },
    uLen: { value: 1 },
  };
  private faceMat: THREE.MeshBasicMaterial | null = null;
  // Kill-switch for the face billboard (depth-layering under review):
  // creation and per-frame updates honour it; attach/setter plumbing stays
  // live so restoring is a one-line flip.
  private showFace = false;

  private registry: Dancer3DRegistry | null = null;
  private loader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder);
  private bundleCache = new Map<string, GltfBundle>();

  private model: THREE.Group | null = null;
  private modelId = "";
  /** Per-model base yaw (radians) from registry turnY; the per-frame sway
   * composes on top so a backwards-authored rig stays facing the camera. */
  private baseTurnY = 0;
  private loadToken = 0;
  // Bind-pose snapshot: the groove applies relative offsets, never absolute
  // mocap quaternions, so it cannot fold a rig it was not authored for.
  private bindPose = new Map<string, { p: THREE.Vector3; q: THREE.Quaternion }>();
  private bones = new Map<string, THREE.Bone>();
  private dbgOverlay: HTMLElement | null = null;

  /** Lazily built shared hull shader. BackSide inflated shells expose their
   * far interior to the camera; the fresnel gate keeps only the grazing
   * silhouette band, so clothing-crease ridges and part seams stay
   * invisible while the outline lives as an audio-reactive rainbow. */
  private hullMaterial(): THREE.ShaderMaterial {
    if (this.hullMat) return this.hullMat;
    const m = new THREE.ShaderMaterial({
      uniforms: this.hullUniforms,
      vertexShader: /* glsl */ `
        #include <skinning_pars_vertex>
        varying vec3 vN;
        varying vec3 vV;
        varying float vH;
        uniform float uHeight;
        void main() {
          #include <beginnormal_vertex>
          #include <skinbase_vertex>
          #include <skinnormal_vertex>
          #include <begin_vertex>
          #include <skinning_vertex>
          vec4 wp = modelMatrix * vec4(transformed, 1.0);
          vN = normalize(mat3(modelMatrix) * objectNormal);
          vV = cameraPosition - wp.xyz;
          vH = clamp(transformed.y / max(uHeight, 1e-3), 0.0, 1.0);
          gl_Position = projectionMatrix * viewMatrix * wp;
        }
      `,
      fragmentShader: /* glsl */ `
        varying vec3 vN;
        varying vec3 vV;
        varying float vH;
        uniform float uTime;
        uniform float uEnergy;
        uniform float uBeat;
        uniform float uHue;
        vec3 hsv2rgb(vec3 c) {
          vec4 K = vec4(1.0, 2.0 / 3.0, 1.0 / 3.0, 3.0);
          vec3 p = abs(fract(c.xxx + K.xyz) * 6.0 - K.www);
          return c.z * mix(K.xxx, clamp(p - K.xxx, 0.0, 1.0), c.y);
        }
        void main() {
          float fr = pow(1.0 - abs(dot(normalize(vN), normalize(vV))), 2.0);
          float gate = smoothstep(0.03, 0.45, fr);
          if (gate < 0.004) discard;
          float bands = 0.06 * sin(vH * 26.0 - uTime * 2.8 + uEnergy * 5.0);
          float hue = fract(uHue + uTime * 0.035 + vH * 0.5 + bands);
          float val = 0.45 + 0.55 * clamp(uBeat * 1.2 + uEnergy * 0.35, 0.0, 1.0);
          vec3 col = hsv2rgb(vec3(hue, 1.0, val));
          gl_FragColor = vec4(col * gate, gate);
        }
      `,
      side: THREE.BackSide,
      transparent: true,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    // The selectModel failure path disposes group materials; never free
    // the shared shader there (it outlives any single model).
    m.userData.sharedHull = true;
    this.hullMat = m;
    return m;
  }

  /** Blinding eye-light shader: one rainbow color at a time, morphing
   * hypnotically slow, driven to white-hot intensity by the audio drive.
   * Spheres need no skinning (plain object-space shader, no chunk imports). */
  private orbMaterial(uniforms: { uTime: { value: number }; uDrive: { value: number }; uHue: { value: number }; uR: { value: number } }): THREE.ShaderMaterial {
    return new THREE.ShaderMaterial({
      uniforms,
      vertexShader: /* glsl */ `
        varying vec3 vP;
        varying vec3 vNv;
        void main() {
          vP = position;
          vNv = normalize(normalMatrix * normal);
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
      `,
      fragmentShader: /* glsl */ `
        varying vec3 vP;
        varying vec3 vNv;
        uniform float uTime;
        uniform float uDrive;
        uniform float uHue;
        uniform float uR;
        vec3 hsv2rgb(vec3 c) {
          vec4 K = vec4(1.0, 2.0 / 3.0, 1.0 / 3.0, 3.0);
          vec3 p = abs(fract(c.xxx + K.xyz) * 6.0 - K.www);
          return c.z * mix(K.xxx, clamp(p - K.xxx, 0.0, 1.0), c.y);
        }
        void main() {
          vec3 q = vP / max(uR, 1e-6);
          // Faint slow texture so the surface is not perfectly flat; the
          // read is one blinding color morphing hypnotically through the
          // rainbow, not a busy pattern.
          float grain = 0.92 + 0.08 * sin(q.y * 20.0 + uTime * 1.5);
          float hue = fract(uHue + uTime * 0.022 + grain * 0.02);
          float val = (2.4 + 2.2 * clamp(uDrive, 0.0, 1.5)) * grain;
          vec3 col = hsv2rgb(vec3(hue, 0.92, 1.0)) * val;
          float rim = pow(1.0 - abs(normalize(vNv).z), 1.5);
          col += rim * 0.5 * vec3(0.7, 0.9, 1.0);
          gl_FragColor = vec4(col, 1.0);
        }
      `,
    });
  }

  /** God-ray beam shader: additive cone, hot at the eye, dissolving down
   * its length with rotating angular bands — lasers-in-mist. No skinning
   * (plain object-space shader like the orbs). */
  private beamMaterial(uniforms: { uTime: { value: number }; uDrive: { value: number }; uHue: { value: number }; uLen: { value: number } }): THREE.ShaderMaterial {
    return new THREE.ShaderMaterial({
      uniforms,
      vertexShader: /* glsl */ `
        varying vec3 vP;
        varying float vAng;
        void main() {
          vP = position;
          vAng = atan(position.x, position.z);
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
      `,
      fragmentShader: /* glsl */ `
        varying vec3 vP;
        varying float vAng;
        uniform float uTime;
        uniform float uDrive;
        uniform float uHue;
        uniform float uLen;
        vec3 hsv2rgb(vec3 c) {
          vec4 K = vec4(1.0, 2.0 / 3.0, 1.0 / 3.0, 3.0);
          vec3 p = abs(fract(c.xxx + K.xyz) * 6.0 - K.www);
          return c.z * mix(K.xxx, clamp(p - K.xxx, 0.0, 1.0), c.y);
        }
        void main() {
          float ax = clamp(vP.y / max(uLen, 1e-4), 0.0, 1.0);
          float fade = pow(1.0 - ax, 1.7);
          float bands = 0.5 + 0.5 * sin(vAng * 6.0 - uTime * 4.0 + ax * 10.0);
          float flick = 0.85 + 0.15 * sin(uTime * 23.0 + ax * 18.0);
          float a = fade * (0.35 + 0.65 * bands) * flick * clamp(uDrive, 0.0, 1.5);
          if (a < 0.004) discard;
          float hue = fract(uHue + uTime * 0.06 + ax * 0.45 + bands * 0.1);
          vec3 col = hsv2rgb(vec3(hue, 1.0, 0.65 + 0.35 * clamp(uDrive, 0.0, 1.0)));
          gl_FragColor = vec4(col * a, a);
        }
      `,
      side: THREE.DoubleSide,
      transparent: true,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
  }

  /** Wub-bear stage mouth, painted live each frame: big rounded lips with a
   * rainbow stroke hue-locked to the silhouette rim, inner cavity opening
   * with the voice, tongue + teeth, vowel-shaped (OO tall-narrow, AH/EE
   * wide). 256px canvas, redrawn only while the dancer is on stage. */
  private drawMouth(vowel: string, voice: number, rimHue: number): void {
    const cv = this.mouthCanvas;
    if (!cv) return;
    const g = cv.getContext("2d");
    if (!g) return;
    const v = (vowel || "").toUpperCase();
    let wMul = 1;
    let hMul = 1;
    if (v.includes("OO") || v.includes("UU")) { wMul = 0.62; hMul = 1.25; }
    else if (v === "O" || v.includes("OH") || v.includes("AU")) { wMul = 0.8; hMul = 1.1; }
    else if (v.includes("EE") || v.includes("II")) { wMul = 1.3; hMul = 0.6; }
    else if (v.includes("AH") || v.includes("AA")) { wMul = 1.2; hMul = 0.95; }
    const cx = 128;
    const cy = 132;
    const open = Math.max(0, Math.min(1, voice));
    // Half-width mouth: narrow the drawn lips, leave heights alone.
    const lipW = 52 * wMul;
    const lipH = 62 * hMul + 44 * open;
    g.clearRect(0, 0, 256, 256);
    // Lips: filled in the silhouette rim's own rainbow hue so the mouth
    // reads as cut from the same light as the outline.
    const hueDeg = Math.round(((rimHue % 1) + 1) % 1 * 360);
    const lipGrad = g.createLinearGradient(cx, cy - lipH, cx, cy + lipH);
    lipGrad.addColorStop(0.0, `hsl(${hueDeg}, 100%, 72%)`);
    lipGrad.addColorStop(0.45, `hsl(${hueDeg}, 100%, 55%)`);
    lipGrad.addColorStop(1.0, `hsl(${hueDeg}, 95%, 32%)`);
    g.fillStyle = lipGrad;
    g.beginPath();
    g.ellipse(cx, cy, lipW, lipH, 0, 0, Math.PI * 2);
    g.fill();
    g.strokeStyle = `hsl(${hueDeg}, 100%, 82%)`;
    g.lineWidth = 7;
    g.shadowColor = `hsl(${hueDeg}, 100%, 60%)`;
    g.shadowBlur = 16;
    g.stroke();
    g.shadowBlur = 0;
    // Inner cavity: opens with the voice.
    const cavH = Math.max(3, (10 + 92 * open) * hMul);
    const cavW = lipW * 0.68;
    g.fillStyle = "#0a0208";
    g.beginPath();
    g.ellipse(cx, cy + 6, cavW, cavH, 0, 0, Math.PI * 2);
    g.fill();
    if (open > 0.12) {
      // Tongue.
      g.fillStyle = "#e2497a";
      g.beginPath();
      g.ellipse(cx, cy + 6 + cavH * 0.45, cavW * 0.52, cavH * 0.42, 0, 0, Math.PI * 2);
      g.fill();
      // Teeth bar.
      g.fillStyle = "#f4f1e8";
      const teethH = Math.min(16, 5 + 22 * open);
      g.fillRect(cx - cavW * 0.62, cy + 6 - cavH - 2, cavW * 1.24, teethH);
    }
  }

  /** On-screen diagnostics (?dbg=1): stage-by-stage selectModel progress in
   * a fixed DOM overlay, so a frozen/red canvas still leaves evidence. */
  private dbg(msg: string): void {
    try {
      if (typeof location === "undefined" || !new URLSearchParams(location.search).has("dbg")) return;
      if (!this.dbgOverlay && typeof document !== "undefined") {
        const el = document.createElement("div");
        el.id = "dancer-dbg";
        el.style.cssText = "position:fixed;left:8px;top:8px;z-index:99999;background:rgba(0,0,0,.88);color:#0f0;font:11px/1.4 monospace;white-space:pre;max-width:92vw;max-height:44vh;overflow:auto;padding:8px;border:1px solid #0f0;pointer-events:none;";
        document.body.appendChild(el);
        this.dbgOverlay = el;
      }
      if (this.dbgOverlay) this.dbgOverlay.textContent += msg + "\n";
    } catch {
      // Diagnostics must never break the app.
    }
  }
  // Real mocap clips (Mixamo dances) played through relative-motion
  // retargeting; the procedural groove keeps running underneath as the
  // blend base and the no-mocap fallback.
  private mocap: MocapDriver | null = null;
  private mocapLoad: Promise<boolean> | null = null;
  private mocapClip: string | null = null;
  private mocapWeight = 0;
  // Move index (0-7) -> list of library clip ids, built from registry.json
  // so the repertoire grows with data, not code. Each revisit of a move
  // advances to the next clip in its list (round-robin), so a deep library
  // keeps the routine fresh instead of replaying one take per move.
  private clipForMove: string[][] = MOCAP_BY_MOVE.map((id) => [id]);
  private moveVisits: number[] = new Array(8).fill(0);
  private lastMove = -1;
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

  private propGroup: THREE.Group | null = null;
  private facePlane: THREE.Mesh | null = null;
  private tailSegs: THREE.Object3D[] = [];
  private wingL: THREE.Object3D | null = null;
  private wingR: THREE.Object3D | null = null;
  private halo: THREE.Mesh | null = null;
  /** Shared neon-rim shader uniforms: fresnel-gated silhouette (interior
   * crease ridges never draw) with an audio-reactive rainbow ramp. One
   * material serves every hull, so a frame costs a single uniform update. */
  private hullMat: THREE.ShaderMaterial | null = null;
  private hullUniforms = {
    uTime: { value: 0 },
    uEnergy: { value: 0.5 },
    uBeat: { value: 0 },
    uHue: { value: 0 },
    uHeight: { value: 2 },
  };
  // Kill-switch for the hair (removed for now): build + sim honour it,
  // all verlet code stays intact so restoring is a one-line flip.
  private showHair = false;
  // Long flowing golden hair: verlet rope strands simulated in world space.
  private hairPos: THREE.Vector3[][] = [];
  private hairPrev: THREE.Vector3[][] = [];
  private hairDir: THREE.Vector3[] = [];
  private hairSegLen = 0;
  private hairRootR = 0;
  private hairLines: THREE.LineSegments | null = null;
  private hairSparks: THREE.Points | null = null;

  private camRight = new THREE.Vector3(1, 0, 0);
  private camUp = new THREE.Vector3(0, 1, 0);
  private camFwd = new THREE.Vector3(0, 0, -1);
  private tmpPos = new THREE.Vector3();
  private tmpQ = new THREE.Quaternion();
  private tmpA = new THREE.Vector3();
  private tmpB = new THREE.Vector3();
  private tmpC = new THREE.Vector3();

  public attach(canvas: HTMLCanvasElement | null): boolean {
    this.canvas = canvas;
    if (!canvas) return false;
    try {
      this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
      const gl = this.renderer.getContext();
      const dbgExt = gl.getExtension("WEBGL_debug_renderer_info");
      const gpu = dbgExt ? String(gl.getParameter(dbgExt.UNMASKED_RENDERER_WEBGL) || "masked") : "masked";
      this.dbg(`gpu=${gpu} floatVT=${gl.getParameter(gl.MAX_VERTEX_TEXTURE_IMAGE_UNITS)} maxVUniforms=${gl.getParameter(gl.MAX_VERTEX_UNIFORM_VECTORS)}`);
    } catch (e) {
      this.dbg("renderer failed: " + (e instanceof Error ? e.message : String(e)));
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

  /** Per-frame face location inside the face canvas (same anchor the 2D duo uses). */
  public setFaceAnchor(anchor: { x: number; y: number; scale: number } | null): void {
    this.faceAnchor = anchor;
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
      // Cache-bust: the cast changes most deploys and Pages/CDN edge caches
      // are sticky; without this the dropdown can show a stale lineup.
      const res = await fetch(`${base}models/dancers/registry.json?v=${VERSION_INFO.build}`);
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

  /** Occlusion A/B for depth reports (?depth=off): disable depth testing
   * on the opaque dancer mats so far draws over near, reproducing the
   * reported symptom on demand. Default off; never affects normal loads. */
  private applyDepthDebug(): void {
    try {
      const q = typeof location !== "undefined" ? new URLSearchParams(location.search).get("depth") : null;
      if (q !== "off" || !this.model) return;
      this.model.traverse((o: THREE.Object3D) => {
        const mesh = o as THREE.Mesh;
        const mm = mesh.material as THREE.MeshBasicMaterial | undefined;
        if ((mesh as unknown as { isMesh?: boolean }).isMesh && mm && !mm.transparent) {
          mm.depthFunc = THREE.AlwaysDepth;
        }
      });
    } catch {
      // Debug-only path; never break model loads.
    }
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
      // Teardown must be idempotent against the bundle cache: re-selecting
      // a model returns the SAME scene object, so leftover hull shells would
      // stack up coplanar and z-fight (shimmering far/near outline). Collect
      // hulls first — removing during traverse would skip siblings.
      const doomed: THREE.Object3D[] = [];
      this.model.traverse((o: THREE.Object3D) => {
        const mesh = o as THREE.SkinnedMesh;
        if (mesh.isSkinnedMesh) {
          if (mesh.geometry) mesh.geometry.dispose();
          const m = mesh.material as THREE.Material | THREE.Material[] | undefined;
          if (Array.isArray(m)) m.forEach((x) => x.dispose());
          else if (m && typeof m.dispose === "function") m.dispose();
        }
        if (o.userData.isHull) doomed.push(o);
      });
      for (const d of doomed) {
        if (d.parent) d.parent.remove(d);
      }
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
        const g = (o as THREE.Mesh).geometry as THREE.BufferGeometry | undefined;
        if (g && typeof g.dispose === "function") g.dispose();
        const mat = (o as THREE.Mesh).material as THREE.Material | THREE.Material[] | undefined;
        if (Array.isArray(mat)) mat.forEach((m) => m.dispose());
        else if (mat && typeof mat.dispose === "function") mat.dispose();
      });
      this.propGroup = null;
    }
    this.facePlane = null;
    this.faceTexture = null;
    this.faceMat = null;
    this.eyeL = null;
    this.eyeR = null;
    this.eyeMat = null;
    this.bikiniTop = null;
    this.bikiniBottom = null;
    this.nippleL = null;
    this.nippleR = null;
    this.palmL = null;
    this.palmR = null;
    if (this.mouthTex) {
      this.mouthTex.dispose();
      this.mouthTex = null;
    }
    this.mouthCanvas = null;
    this.mouthPlane = null;
    this.mouthGroup = null;
    this.eyeBeamL = null;
    this.eyeBeamR = null;
    this.mouthBeam = null;
    this.beamEyeMat = null;
    this.beamMouthMat = null;
    this.tailSegs = [];
    this.wingL = null;
    this.wingR = null;
    this.halo = null;
    this.ready = false;
    // Ignore stale resolutions if the user picked another model meanwhile.
    const token = ++this.loadToken;
    const prevModelId = this.modelId;
    let addedGroup: THREE.Group | null = null;
    try {
      const { scene: group } = await this.loadBundle(this.resolveUrl(def.file));
      if (token !== this.loadToken) return false;
      this.dbg(`loaded ${def.id}; meshes=${(() => { let n = 0; group.traverse((o) => { if ((o as THREE.SkinnedMesh).isSkinnedMesh) n++; }); return n; })()}`);
      // Purge stale hulls from a cached group (see the overlap race
      // above): a superseded select may have injected hulls into this
      // shared scene. Collect-then-remove so the traverse never skips.
      {
        const stale: THREE.Object3D[] = [];
        group.traverse((o: THREE.Object3D) => {
          if (o.userData.isHull) stale.push(o);
        });
        for (const d of stale) {
          if (d.parent) d.parent.remove(d);
          const dg = (d as THREE.Mesh).geometry as THREE.BufferGeometry | undefined;
          if (dg && typeof dg.dispose === "function") dg.dispose();
          const dm = (d as THREE.Mesh).material as THREE.Material | undefined;
          if (dm && typeof dm.dispose === "function") dm.dispose();
        }
        delete group.userData.hullGeos;
      }
      this.model = group;
      this.modelId = def.id;
      // Most vendored rigs face the stage natively (verified: Quaternius
      // toes point +Z, Mixamo faces +Z), but a rig authored facing away
      // carries a static turnY (degrees) in the registry; it composes under
      // the procedural sway in update() instead of fighting it. (A global pi
      // turn was tried per facing reports; it put the limbs toward the
      // camera with the torso away, confirming the unturned pose is front
      // for the native rigs.)
      this.baseTurnY = ((def.turnY ?? 0) * Math.PI) / 180;
      group.rotation.y = this.baseTurnY;
      // The skinned check MUST precede scene.add: staging a skeleton-less
      // group leaves the camera inside it (fullscreen hull-color fill).
      const skinned = this.findSkinned(group);
      if (!skinned || !skinned.skeleton) {
        this.dbg(`NO SKINNED MESH id=${def.id}`);
        this.model = null;
        this.modelId = prevModelId;
        return false;
      }
      this.dbg(`skinned ok joints=${skinned.skeleton.bones.length}`);
      this.scene.add(group);
      addedGroup = group;

      // Black occluding body + neon inverted-hull outlines (one shared
      // audio-reactive rainbow shader for every hull).
      const meshes: THREE.SkinnedMesh[] = [];
      group.traverse((o: THREE.Object3D) => {
        if ((o as THREE.SkinnedMesh).isSkinnedMesh) meshes.push(o as THREE.SkinnedMesh);
      });
      // Debug A/B (?outline=0): render the raw textured rig with no
      // outline machinery, to isolate outline-vs-rig issues. Default
      // (param absent) keeps the black occluder + neon hull look.
      const rawMesh = typeof location !== "undefined"
        && new URLSearchParams(location.search).get("outline") === "0";
      this.bones = this.findBones(group);
      // Measure the BODY first (before hulls inflate the bounds): height
      // drives the neon rim weight and the camera fit below.
      const bbox = new THREE.Box3();
      for (const mesh of meshes) {
        mesh.updateWorldMatrix(true, false);
        mesh.geometry.computeBoundingBox();
        bbox.expandByObject(mesh);
      }
      const size = bbox.getSize(new THREE.Vector3());
      this.modelHeight = Math.max(0.5, size.y);
      this.baseY = -bbox.min.y;
      group.position.y = this.baseY;
      // Re-measure AFTER grounding the group: the camera must frame where
      // the body actually stands, not the pre-shift bind bounds. Rigs whose
      // origin sits below their feet (ponytail min.y=-772) otherwise ride
      // high and clip out of frame.
      group.updateMatrixWorld(true);
      bbox.makeEmpty();
      for (const mesh of meshes) {
        mesh.updateWorldMatrix(true, false);
        bbox.expandByObject(mesh);
      }
      const grounded = bbox.getCenter(new THREE.Vector3());
      const groundedSize = bbox.getSize(new THREE.Vector3());
      // Neon rim in model units: 0.06u reads right on a ~2.6u rig but is
      // subpixel on centimeter exports (0.06u on a 1162u rig), leaving them
      // as flat black silhouettes. Scale it with the rig.
      const rimWorld = 0.06 * (this.modelHeight / 2.6);
      for (const mesh of meshes) {
        mesh.frustumCulled = false;
        mesh.renderOrder = 1;
        if (rawMesh) continue;
        // Visible black: occludes the lightshow behind her AND writes depth
        // for the hulls. (colorWrite:false turns out to skip the draw on some
        // drivers, which starves the hulls of their depth reference.)
        mesh.material = new THREE.MeshBasicMaterial({ color: "#000000" });
        const parent = mesh.parent || group;
        // A single opaque neon shell: one crisp line around the silhouette.
        // (An extra additive halo pass was tried — it reads as a second,
        // offset outline, so it stays out.)
        const hullGeo = inflatedGeo(mesh.geometry, mesh, rimWorld);
        if (hullGeo) {
          const hullGeos = (group.userData.hullGeos as THREE.BufferGeometry[] | undefined) || [];
          group.userData.hullGeos = hullGeos;
          hullGeos.push(hullGeo);
          const hull = new THREE.SkinnedMesh(hullGeo, this.hullMaterial());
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
          hull.userData.isHull = true;
          parent.add(hull);
        }
      }

      const dist = Math.max(1.6, groundedSize.length() * 1.9);
      this.camera.position.set(grounded.x, grounded.y + groundedSize.y * 0.06, grounded.z + dist);
      this.camera.lookAt(grounded.x, grounded.y, grounded.z);
      // Fit the depth planes to the framed model. Authoring units vary
      // wildly (mannequin ~2.6u vs centimeter exports ~1162u tall): at a
      // fixed far=60 the big rigs sit ~2000u out, fully clipped — a blank
      // screen with no errors. Meter rigs keep ~the old planes.
      this.camera.near = Math.max(0.01, dist / 100);
      this.camera.far = dist * 10;
      this.camera.updateProjectionMatrix();
      this.dbg(`framed H=${this.modelHeight.toFixed(1)} dist=${dist.toFixed(1)} near=${this.camera.near.toFixed(2)} far=${this.camera.far.toFixed(0)}`);

      // Groove: snapshot every slotted bone's bind transform. The per-frame
      // update composes small relative offsets on top, so the dance can
      // never fold a rig the way absolute mocap quaternions did.
      for (const [slot, b] of this.bones) {
        this.bindPose.set(slot, { p: b.position.clone(), q: b.quaternion.clone() });
      }

      // Mocap: load the shared clip pack once, then bind THIS model's bones
      // to the source rig. Failures fall back to pure procedural silently.
      // The token re-check closes an overlap race: without it a stale,
      // superseded selectModel keeps running past the shared mocap await
      // and injects a second hull layer into the cached bundle (coplanar
      // neon shells z-fight per-pixel, which reads as inverted occlusion).
      let mocapOk = false;
      try {
        mocapOk = await this.ensureMocap();
      } catch {
        this.mocap = null;
      }
      if (token !== this.loadToken) return false;
      if (mocapOk) this.bindMocap();

      this.buildProps(group);
      this.applyDepthDebug();
      this.dbg(`props ok tail=${this.tailStyle} showTail=${this.showTail}`);
      this.ready = true;
      this.dbg(`READY ${def.id}`);
      return true;
    } catch (e) {
      this.dbg(`FAIL ${def.id}: ${(e instanceof Error ? e.stack || e.message : String(e)).slice(0, 300)}`);
      console.warn("selectModel failed, stage reverted:", def.id, e);
      // Never leave a half-built model on stage: a group added to the scene
      // before the failure (camera never reframed to it) fills the viewport
      // with hull color and reads as a frozen red screen. Pull it out so the
      // stage falls back to the lightshow instead.
      try {
        if (addedGroup) {
          if (this.scene) this.scene.remove(addedGroup);
          addedGroup.traverse((o: THREE.Object3D) => {
            const g = (o as THREE.Mesh).geometry as THREE.BufferGeometry | undefined;
            if (g && typeof g.dispose === "function") g.dispose();
            const mat = (o as THREE.Mesh).material as THREE.Material | THREE.Material[] | undefined;
            // Never free the shared rainbow-rim shader: it outlives any
            // single model and is reused on the next successful select.
            const kill = (m: THREE.Material): void => {
              if (m.userData.sharedHull || typeof m.dispose !== "function") return;
              m.dispose();
            };
            if (Array.isArray(mat)) mat.forEach(kill);
            else if (mat) kill(mat);
          });
          if (this.model === addedGroup) this.model = null;
        }
      } catch {
        // Best effort; the warn below still fires.
      }
      this.modelId = prevModelId;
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

  /** Load the shared mocap pack once (cached across model switches). */
  private ensureMocap(): Promise<boolean> {
    if (this.mocap) return Promise.resolve(true);
    if (!this.mocapLoad) {
      this.mocapLoad = (async (): Promise<boolean> => {
        try {
          // Prefer the registry library; fall back to the embedded list.
          const regClips = this.registry?.clips;
          const files = (regClips && regClips.length > 0 ? regClips : MOCAP_CLIPS)
            .map((c) => ({ id: c.id, url: this.resolveUrl(c.file) }));
          if (regClips && regClips.length > 0) this.buildMoveMap(regClips);
          const moc = new MocapDriver();
          const ids = await moc.init(this.loader, files);
          if (ids.length === 0) return false;
          this.mocap = moc;
          return true;
        } catch {
          return false;
        }
      })();
    }
    return this.mocapLoad;
  }

  /** Derive the 8-move program from the registry clip library. */
  private buildMoveMap(clips: DancerClipDef[]): void {
    const map: string[][] = Array.from({ length: 8 }, () => [] as string[]);
    for (const c of clips) {
      for (const m of c.moves || []) {
        if (Number.isInteger(m) && m >= 0 && m < 8 && !map[m].includes(c.id)) map[m].push(c.id);
      }
    }
    // Any move the library doesn't cover keeps the fallback choreography.
    for (let i = 0; i < 8; i++) {
      if (map[i].length === 0) map[i] = [MOCAP_BY_MOVE[i]];
    }
    this.clipForMove = map;
  }

  /** Map the current model's bones onto the mocap rig (per model). */
  private bindMocap(): void {
    if (!this.mocap || !this.mocap.sourceNodes || this.bones.size === 0) return;
    const defs: { slot: string; target: THREE.Bone; source: THREE.Object3D }[] = [];
    for (const slot of SLOTS) {
      const tb = this.bones.get(slot as string);
      const sb = matchSlot(this.mocap.sourceNodes as unknown as THREE.Bone[], slot as string);
      if (tb && sb) defs.push({ slot: slot as string, target: tb, source: sb });
    }
    // Rest calibration BEFORE the binds are snapshotted: swing A-pose arm
    // chains toward the source rest so relative-motion deltas land where
    // the choreography points them (no-op when already aligned, e.g.
    // native Mixamo rigs). Groove + mocap then share one bind.
    this.calibrateRestPose(defs);
    for (const [slot, b] of this.bones) {
      this.bindPose.set(slot, { p: b.position.clone(), q: b.quaternion.clone() });
    }
    if (!this.mocap.bindModel(defs)) this.mocap = null;
    else this.mocapClip = null;
  }

  /**
   * Rest-pose calibration: Quaternius arms hang down (A-pose) while Mixamo
   * rests stick out, so raw deltas systematically under-raise the arms
   * (verified: same take, mannequin overhead vs tanktop at sides; measured
   * tanktop arm binds 97-178deg off source, mannequin 3-21deg). Set each
   * arm bone's bind world orientation to the source's bind world
   * orientation (parent-relative recompute), so the same relative deltas
   * land where the choreography points. Unconditional: top-down order plus
   * a matrix-world refresh after every bone makes it self-stabilizing, so
   * no dead band or sanity cap is needed (the old 12-80deg gate skipped
   * exactly the bones that needed it). Legs/torso/head are left alone
   * (verified near-identical: 0-12deg).
   */
  private calibrateRestPose(defs: { slot: string; target: THREE.Bone; source: THREE.Object3D }[]): void {
    if (!this.mocap || !this.model) return;
    // Opt-out for A/B harnesses: ?cal=off (or ?nocal=1) skips calibration.
    try {
      const q = typeof location !== "undefined" ? new URLSearchParams(location.search) : null;
      if (q && (q.get("cal") === "off" || q.get("nocal") === "1")) return;
    } catch { /* no URL (harness worker): calibrate normally */ }
    const bySlot = new Map(defs.map((d) => [d.slot, d]));
    // Arm chain, parent first (a fixed shoulder also fixes what hangs off it).
    const slots = ["shoulderL", "upperarmL", "lowerarmL", "handL", "shoulderR", "upperarmR", "lowerarmR", "handR"];
    for (const slot of slots) {
      const tb = this.bones.get(slot);
      const sd = bySlot.get(slot);
      if (!tb || !sd || !sd.source) continue;
      const wantW = this.mocap.bindQuatOf(sd.source);
      if (!wantW) continue;
      tb.updateWorldMatrix(true, false);
      const curW = tb.getWorldQuaternion(new THREE.Quaternion());
      const ang = curW.angleTo(wantW);
      if (!isFinite(ang)) continue;
      if (ang < 1e-6) continue;
      const parent = tb.parent;
      const parentW = parent ? parent.getWorldQuaternion(new THREE.Quaternion()) : new THREE.Quaternion();
      tb.quaternion.copy(parentW.clone().invert().multiply(wantW));
      this.model.updateMatrixWorld(true);
    }
  }

  private static tailStyleById(id: string): TailStyleDef {
    return TAIL_STYLES.find((t) => t.id === id) || TAIL_STYLES[0];
  }

  public getTailStyles(): Array<{ id: string; label: string }> {
    return TAIL_STYLES.map((t) => ({ id: t.id, label: t.label }));
  }

  public setTailVisible(v: boolean): void {
    this.showTail = v;
    const root = this.propGroup?.getObjectByName("tailRoot");
    if (root) root.visible = v;
  }

  public setTailStyle(id: string): void {
    if (!TAIL_STYLES.some((t) => t.id === id)) return;
    if (id === this.tailStyle && this.propGroup?.getObjectByName("tailRoot")) return;
    this.tailStyle = id;
    if (this.propGroup && this.model) this.buildTail(this.propGroup, this.modelHeight);
  }

  /** (Re)build the tail chain for the current style. Old tail is disposed. */
  private buildTail(props: THREE.Group, h: number): void {
    const old = props.getObjectByName("tailRoot");
    if (old) {
      old.traverse((o: THREE.Object3D) => {
        const g = (o as THREE.Mesh).geometry as THREE.BufferGeometry | undefined;
        if (g && typeof g.dispose === "function") g.dispose();
        const mat = (o as THREE.Mesh).material as THREE.Material | THREE.Material[] | undefined;
        if (Array.isArray(mat)) mat.forEach((m) => m.dispose());
        else if (mat && typeof mat.dispose === "function") mat.dispose();
      });
      props.remove(old);
    }
    const st = RaveDancer3D.tailStyleById(this.tailStyle);
    this.tailSegs = [];
    const tailRoot = new THREE.Group();
    tailRoot.name = "tailRoot";
    tailRoot.visible = this.showTail;
    props.add(tailRoot);
    let parent: THREE.Object3D = tailRoot;
    const mats = st.colors.map((c) => new THREE.MeshBasicMaterial({ color: c }));
    const last = Math.max(1, st.segs - 1);
    for (let i = 0; i < st.segs; i++) {
      const seg = new THREE.Group();
      const mat = mats[i % mats.length];
      const r = st.radius * h * (st.kind === "ball" ? 0.75 + 0.55 * (i / last) : 1 - i * 0.1);
      let mesh: THREE.Mesh;
      if (st.kind === "cone") {
        mesh = new THREE.Mesh(new THREE.ConeGeometry(r, st.segLen * h, 7), mat);
        mesh.rotation.x = Math.PI;
      } else if (st.kind === "ball") {
        mesh = new THREE.Mesh(new THREE.SphereGeometry(r, 9, 7), mat);
      } else if (st.kind === "bolt") {
        mesh = new THREE.Mesh(new THREE.BoxGeometry(r * 1.6, st.segLen * h, r * 0.7), mat);
        mesh.rotation.z = (i % 2 === 0 ? 1 : -1) * 0.5;
      } else {
        mesh = new THREE.Mesh(new THREE.CylinderGeometry(r, r * 0.85, st.segLen * h, 7), mat);
      }
      mesh.position.y = -st.segLen * h * 0.5;
      seg.add(mesh);
      if (st.spikes) {
        const spike = new THREE.Mesh(new THREE.ConeGeometry(r * 0.45, r * 1.7, 5), mat);
        spike.position.y = -st.segLen * h * 0.3;
        seg.add(spike);
      }
      seg.position.y = i === 0 ? 0 : -st.segLen * h;
      parent.add(seg);
      parent = seg;
      this.tailSegs.push(seg);
    }
    const tipMat = new THREE.MeshBasicMaterial({ color: st.tipColor });
    let tip: THREE.Mesh | null = null;
    if (st.tip === "spade") {
      tip = new THREE.Mesh(new THREE.OctahedronGeometry(0.030 * h), tipMat);
      tip.scale.y = 1.5;
    } else if (st.tip === "tuft") {
      tip = new THREE.Mesh(new THREE.ConeGeometry(0.016 * h, 0.05 * h, 6), tipMat);
      tip.rotation.x = Math.PI;
    } else if (st.tip === "ball") {
      tip = new THREE.Mesh(new THREE.SphereGeometry(0.035 * h, 9, 7), tipMat);
    }
    if (tip) {
      tip.position.y = -st.segLen * h * 1.15;
      parent.add(tip);
    }
  }

  private buildProps(group: THREE.Group): void {
    const props = new THREE.Group();
    props.renderOrder = 5;
    if (group.parent) group.parent.add(props);
    else this.scene?.add(props);
    this.propGroup = props;

    const h = this.modelHeight;

    if (this.variant === "devil") {
      this.buildTail(props, h);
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

    // Head-local anatomical frame at bind (model unposed, facing +Z):
    // face-forward/up expressed in the head bone's own space, so mounts
    // ride the exact skull side through any head turn.
    const headBone = this.bones.get("head");
    if (headBone) {
      headBone.getWorldQuaternion(this.tmpQ).invert();
      this.faceFwdL.set(0, 0, 1).applyQuaternion(this.tmpQ);
      this.faceUpL.set(0, 1, 0).applyQuaternion(this.tmpQ);
      this.faceSideL.set(1, 0, 0).applyQuaternion(this.tmpQ);
    }

    // Rainbow light orbs (eyes) + 3D wub-bear mouth gadget. Always on
    // (independent of the billboard kill-switch); sized off body height so
    // any rig wears them in scale.
    if (headBone) {
      this.eyeUniforms.uR.value = 0.027 * h;
      this.eyeMat = this.orbMaterial(this.eyeUniforms);
      const eyeGeo = new THREE.SphereGeometry(0.027 * h, 24, 18);
      this.eyeL = new THREE.Mesh(eyeGeo, this.eyeMat);
      this.eyeR = new THREE.Mesh(eyeGeo, this.eyeMat);
      props.add(this.eyeL);
      props.add(this.eyeR);
      // Mouth gadget: the wub-bear mouth painted live on a canvas plane
      // (lips + voice-opened cavity, tongue + teeth, vowel-shaped), rigidly
      // head-locked via the base orientation below. Plane stays big and
      // readable; the lip stroke hue-locks to the silhouette rim per frame.
      this.mouthCanvas = document.createElement("canvas");
      this.mouthCanvas.width = 256;
      this.mouthCanvas.height = 256;
      this.mouthTex = new THREE.CanvasTexture(this.mouthCanvas);
      this.mouthTex.colorSpace = THREE.SRGBColorSpace;
      const mouthMat = new THREE.MeshBasicMaterial({ map: this.mouthTex, transparent: true, depthTest: true });
      this.mouthPlane = new THREE.Mesh(new THREE.PlaneGeometry(0.15 * h, 0.15 * h), mouthMat);
      this.mouthPlane.renderOrder = 4;
      this.mouthGroup = new THREE.Group();
      this.mouthGroup.add(this.mouthPlane);
      this.mouthGroup.visible = false;
      const mBasis = new THREE.Matrix4().makeBasis(
        this.faceSideL.clone(),
        this.faceUpL.clone(),
        this.faceFwdL.clone()
      );
      this.mouthBaseQ.setFromRotationMatrix(mBasis);
      props.add(this.mouthGroup);
      // Skin-tight neon bikini: hull-shader bands (same light as the
      // silhouette) riding the chest and hips bones, plus eye-orb nipple
      // covers and palm lights sharing the eye material.
      const rimMat = this.hullMaterial();
      const topBand = new THREE.TorusGeometry(0.13 * h, 0.016 * h, 10, 40);
      topBand.rotateX(Math.PI / 2);
      this.bikiniTop = new THREE.Mesh(topBand, rimMat);
      const botBand = new THREE.TorusGeometry(0.12 * h, 0.016 * h, 10, 40);
      botBand.rotateX(Math.PI / 2);
      this.bikiniBottom = new THREE.Mesh(botBand, rimMat);
      props.add(this.bikiniTop);
      props.add(this.bikiniBottom);
      const orbGeo = new THREE.SphereGeometry(0.020 * h, 16, 12);
      const palmGeo = new THREE.SphereGeometry(0.018 * h, 16, 12);
      this.nippleL = new THREE.Mesh(orbGeo, this.eyeMat);
      this.nippleR = new THREE.Mesh(orbGeo, this.eyeMat);
      this.palmL = new THREE.Mesh(palmGeo, this.eyeMat);
      this.palmR = new THREE.Mesh(palmGeo, this.eyeMat);
      props.add(this.nippleL);
      props.add(this.nippleR);
      props.add(this.palmL);
      props.add(this.palmR);
      this.dbg("bikini + nipple/palm lights ok");
      // God-ray cones: apex at the emitter, beam extending local +Y.
      // Eye beams are slim lasers; the mouth beam runs wider and shorter.
      const eyeLen = 1.0 * h;
      const eyeBeamGeo = new THREE.ConeGeometry(0.10 * h, eyeLen, 24, 8, true);
      eyeBeamGeo.rotateX(Math.PI);
      eyeBeamGeo.translate(0, eyeLen / 2, 0);
      this.beamEyeUniforms.uLen.value = eyeLen;
      this.beamEyeMat = this.beamMaterial(this.beamEyeUniforms);
      this.eyeBeamL = new THREE.Mesh(eyeBeamGeo, this.beamEyeMat);
      this.eyeBeamR = new THREE.Mesh(eyeBeamGeo, this.beamEyeMat);
      const mouthLen = 0.8 * h;
      const mouthGeo = new THREE.ConeGeometry(0.12 * h, mouthLen, 24, 8, true);
      mouthGeo.rotateX(Math.PI);
      mouthGeo.translate(0, mouthLen / 2, 0);
      this.beamMouthUniforms.uLen.value = mouthLen;
      this.beamMouthMat = this.beamMaterial(this.beamMouthUniforms);
      this.mouthBeam = new THREE.Mesh(mouthGeo, this.beamMouthMat);
      for (const beam of [this.eyeBeamL, this.eyeBeamR, this.mouthBeam]) {
        beam.frustumCulled = false;
        beam.renderOrder = 3;
        props.add(beam);
      }
      this.dbg("orbs ok eyeL eyeR + mouth gadget + beams eyeL eyeR mouth");
    }

    if (this.showFace && this.faceCanvas) {
      this.faceTexture = new THREE.CanvasTexture(this.faceCanvas);
      this.faceTexture.colorSpace = THREE.SRGBColorSpace;
      const faceMat = new THREE.MeshBasicMaterial({ map: this.faceTexture, transparent: true, depthTest: true });
      this.faceMat = faceMat;
      this.facePlane = new THREE.Mesh(new THREE.PlaneGeometry(0.30 * h, 0.24 * h), faceMat);
      this.facePlane.renderOrder = 4;
      props.add(this.facePlane);
    }

    if (this.showHair) this.buildHair(h);
  }

  /**
   * Long flowing golden hair: verlet rope strands rooted around the skull,
   * simulated in world space with gravity, dance wind, kick gusts and an
   * electric ripple. Rendered as additive gold lines plus sparkle points,
   * so it reads as light.
   */
  private buildHair(h: number): void {
    const head = this.bones.get("head");
    if (!head || !this.propGroup || !this.camera) return;
    const COUNT = 44;
    const SEGS = 11;
    this.hairSegLen = 0.06 * h;
    this.hairRootR = 0.085 * h;
    // Roots ring the skull in HEAD-LOCAL space, biased to head-back so
    // the mass stays behind the skull and the front strands frame the face
    // through any head turn (directions ride the head bone each frame).
    const right = new THREE.Vector3(1, 0, 0).applyQuaternion(this.camera.quaternion);
    const up = new THREE.Vector3(0, 1, 0).applyQuaternion(this.camera.quaternion);
    const back = new THREE.Vector3();
    this.camera.getWorldDirection(back);
    const headPos = new THREE.Vector3();
    head.getWorldPosition(headPos);
    head.getWorldQuaternion(this.tmpQ).invert();
    const down = new THREE.Vector3(0, -1, 0);
    this.hairPos = [];
    this.hairPrev = [];
    this.hairDir = [];
    for (let i = 0; i < COUNT; i++) {
      const a = (i / COUNT) * Math.PI * 2 + (i % 2) * 0.13;
      const dir = new THREE.Vector3()
        .addScaledVector(right, Math.cos(a))
        .addScaledVector(up, Math.sin(a) * 0.9 + 0.55)
        .addScaledVector(back, 0.55);
      // Keep strands out of the face: kill most of the toward-camera
      // lean so the hair falls beside the face instead of across the eyes.
      // (At build she faces the camera, so this equals head-local front.)
      const fwdAmt = -dir.dot(back);
      if (fwdAmt > 0.15) dir.addScaledVector(back, fwdAmt * 0.85);
      dir.normalize();
      // Store head-local: rotated back to world by the live head quat.
      dir.applyQuaternion(this.tmpQ);
      this.hairDir.push(dir);
      const root = headPos.clone().addScaledVector(dir, this.hairRootR);
      const pts: THREE.Vector3[] = [];
      const prv: THREE.Vector3[] = [];
      for (let j = 0; j < SEGS; j++) {
        const p = root.clone()
          .addScaledVector(down, this.hairSegLen * j)
          .addScaledVector(dir, this.hairSegLen * 0.15 * j);
        pts.push(p);
        prv.push(p.clone());
      }
      this.hairPos.push(pts);
      this.hairPrev.push(prv);
    }
    const segPairs = COUNT * (SEGS - 1);
    const linePos = new Float32Array(segPairs * 2 * 3);
    const lineCol = new Float32Array(segPairs * 2 * 3);
    const cRoot = new THREE.Color("#ffd76a");
    const cTip = new THREE.Color("#ff6a1a");
    const c = new THREE.Color();
    let v = 0;
    for (let i = 0; i < COUNT; i++) {
      // Slight per-strand hue jitter.
      const jitter = ((i * 0.37) % 1) * 0.08;
      for (let j = 0; j < SEGS - 1; j++) {
        for (const t of [j / (SEGS - 1), (j + 1) / (SEGS - 1)]) {
          c.copy(cRoot).lerp(cTip, t);
          c.offsetHSL(jitter * 0.3 - 0.04, 0, 0);
          lineCol[v * 3] = c.r; lineCol[v * 3 + 1] = c.g; lineCol[v * 3 + 2] = c.b;
          v += 1;
        }
      }
    }
    const lineGeo = new THREE.BufferGeometry();
    lineGeo.setAttribute("position", new THREE.BufferAttribute(linePos, 3));
    lineGeo.setAttribute("color", new THREE.BufferAttribute(lineCol, 3));
    const lineMat = new THREE.LineBasicMaterial({
      vertexColors: true, transparent: true, opacity: 0.75,
      blending: THREE.AdditiveBlending, depthWrite: false,
    });
    this.hairLines = new THREE.LineSegments(lineGeo, lineMat);
    this.hairLines.frustumCulled = false;
    this.hairLines.renderOrder = 3;
    this.propGroup.add(this.hairLines);
    // Sparkle points riding the strands.
    const ptCount = COUNT * SEGS;
    const ptPos = new Float32Array(ptCount * 3);
    const ptGeo = new THREE.BufferGeometry();
    ptGeo.setAttribute("position", new THREE.BufferAttribute(ptPos, 3));
    const ptMat = new THREE.PointsMaterial({
      color: "#ffe9b0", size: 0.014 * h, sizeAttenuation: true,
      transparent: true, opacity: 0.7, blending: THREE.AdditiveBlending, depthWrite: false,
    });
    this.hairSparks = new THREE.Points(ptGeo, ptMat);
    this.hairSparks.frustumCulled = false;
    this.hairSparks.renderOrder = 3;
    this.propGroup.add(this.hairSparks);
    this.writeHairBuffers();
  }

  private writeHairBuffers(): void {
    const lines = this.hairLines;
    const sparks = this.hairSparks;
    if (!lines && !sparks) return;
    let v = 0;
    let s = 0;
    for (let i = 0; i < this.hairPos.length; i++) {
      const pts = this.hairPos[i];
      for (let j = 0; j < pts.length; j++) {
        const p = pts[j];
        if (sparks) {
          const a = (sparks.geometry.getAttribute("position") as THREE.BufferAttribute);
          a.setXYZ(s++, p.x, p.y, p.z);
        }
        if (lines && j < pts.length - 1) {
          const q = pts[j + 1];
          const a = (lines.geometry.getAttribute("position") as THREE.BufferAttribute);
          a.setXYZ(v++, p.x, p.y, p.z);
          a.setXYZ(v++, q.x, q.y, q.z);
        }
      }
    }
    if (lines) (lines.geometry.getAttribute("position") as THREE.BufferAttribute).needsUpdate = true;
    if (sparks) (sparks.geometry.getAttribute("position") as THREE.BufferAttribute).needsUpdate = true;
  }

  /** Simulate the hair ropes and rewrite their buffers. */
  private updateHair(env: RaveDancerEnv, dt: number, h: number): void {
    if (!this.showHair) return;
    if (!this.hairLines || !this.boneWorld("head", this.tmpPos)) return;
    const headBone = this.bones.get("head");
    if (!headBone) return;
    headBone.getWorldQuaternion(this.tmpQ);
    const step = Math.min(0.05, Math.max(0.001, dt));
    const t = this.time;
    const headW = this.tmpPos.clone();
    // Torso capsule (hips <-> chest) keeps strands out of the body.
    const hipsW = new THREE.Vector3();
    const chestW = new THREE.Vector3();
    this.boneWorld("hips", hipsW);
    const chestBone = this.bones.get("chest");
    if (chestBone) chestBone.getWorldPosition(chestW);
    else chestW.copy(hipsW);
    const capR = 0.13 * h;
    const headR = 0.105 * h;
    const damp = 0.94;
    const grav = -3.6 * h;
    // Dance wind + kick gust + electric ripple.
    const wx = Math.sin(t * 1.1) * 0.4 * h + Math.sin(t * 7.7) * 0.1 * h * env.vocals;
    const wy = (0.25 + 0.25 * Math.sin(t * 0.7)) * h + this.beatPulse * 0.6 * h;
    const wz = Math.cos(t * 0.9) * 0.4 * h;
    const ripple = (0.25 * env.vocals + this.beatPulse * 0.8) * 0.05 * h;
    const wind = new THREE.Vector3(wx, wy, wz);
    const push = new THREE.Vector3();
    const seg = new THREE.Vector3();
    for (let i = 0; i < this.hairPos.length; i++) {
      const pts = this.hairPos[i];
      const prv = this.hairPrev[i];
      // Head-local root direction rotated to world: the mass rides the
      // back of the skull through any head turn.
      this.tmpB.copy(this.hairDir[i]).applyQuaternion(this.tmpQ);
      const root = headW.clone().addScaledVector(this.tmpB, this.hairRootR);
      pts[0].copy(root);
      prv[0].copy(root);
      for (let j = 1; j < pts.length; j++) {
        const p = pts[j];
        const q = prv[j];
        push.copy(p).sub(q).multiplyScalar(damp);
        q.copy(p);
        p.add(push);
        p.x += (wind.x + Math.sin(t * 13 + i * 1.7 + j * 0.9) * ripple) * step * step;
        p.y += (grav + wind.y + Math.cos(t * 11 + i + j) * ripple * 0.6) * step * step;
        p.z += (wind.z + Math.cos(t * 12 + i * 1.3 + j * 1.1) * ripple) * step * step;
      }
      for (let it = 0; it < 3; it++) {
        pts[0].copy(root);
        for (let j = 0; j < pts.length - 1; j++) {
          const a = pts[j];
          const b = pts[j + 1];
          seg.copy(b).sub(a);
          const d = seg.length() || 1e-6;
          const diff = (d - this.hairSegLen) / d;
          if (j === 0) b.addScaledVector(seg, -diff);
          else {
            a.addScaledVector(seg, diff * 0.5);
            b.addScaledVector(seg, -diff * 0.5);
          }
        }
        // Collide: head sphere, then torso capsule.
        for (let j = 1; j < pts.length; j++) {
          const p = pts[j];
          push.copy(p).sub(headW);
          const hd = push.length();
          if (hd < headR && hd > 1e-6) p.copy(headW).addScaledVector(push, headR / hd);
          // Closest point on hips->chest segment.
          const abx = chestW.x - hipsW.x, aby = chestW.y - hipsW.y, abz = chestW.z - hipsW.z;
          const tt = Math.max(0, Math.min(1, ((p.x - hipsW.x) * abx + (p.y - hipsW.y) * aby + (p.z - hipsW.z) * abz) / (abx * abx + aby * aby + abz * abz + 1e-9)));
          const cx = hipsW.x + abx * tt, cyy = hipsW.y + aby * tt, cz = hipsW.z + abz * tt;
          push.set(p.x - cx, p.y - cyy, p.z - cz);
          const cd = push.length();
          if (cd < capR && cd > 1e-6) p.set(cx + (push.x / cd) * capR, cyy + (push.y / cd) * capR, cz + (push.z / cd) * capR);
        }
      }
    }
    this.writeHairBuffers();
    // Electric shimmer: brightness breathes with the mix, flashes on kicks.
    const lineMat = this.hairLines.material as THREE.LineBasicMaterial;
    lineMat.opacity = Math.min(1, 0.55 + 0.35 * env.mix + this.beatPulse * 0.3);
    if (this.hairSparks) {
      const ptMat = this.hairSparks.material as THREE.PointsMaterial;
      ptMat.opacity = Math.min(1, 0.6 + 0.3 * env.mix + this.beatPulse * 0.35);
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
   *
   * The dance is body-led: hips, torso rolls and booty do the talking while
   * the arms hold slow poses (low groove, overhead, behind the head) instead
   * of flailing. Move parameters ease toward their targets so there is no
   * snapping when the move changes.
   */
  // [armBase, waveAmp, waveHz, elbowBend, upBias, hipCircle, roll, arch,
  //  sync, snake, legStyle, dipY] — indices match the reader below.
  // sync = 1 → both arms rise together; 0 → alternating. legStyle picks the
  // lower-body vocabulary: 0 steps, 1 lunge-R, 3 crouch, 6 wide stance.
  // Each move is a full-body pose; param targets melt toward the NEXT move
  // during the last 2 beats so the routine chains without snapping.
  private static readonly GROOVE_MOVES: number[][] = [
    [0.70, 0.25, 0.50, 0.35, 1, 1.2, 1.3, -0.02, 0, 0, 0, 0.00],   // sway
    [1.05, 0.30, 0.60, 0.22, 0, 1.6, 1.8, -0.06, 1, 0, 6, -0.01],  // wine, arms overhead
    [1.15, 0.25, 0.50, 0.35, 0, 1.2, 2.6, -0.08, 1, 1, 0, 0.00],  // overhead V wave, snake arms
    [0.30, 0.20, 1.00, 0.25, 0, 1.8, 1.4, -0.25, 0, 0, 3, -0.05],  // booty pop, deep crouch
    [1.30, 0.35, 0.75, 0.50, 1, 1.3, 1.5, -0.04, 0, 0, 0, 0.00],   // hair flip, one arm high
    [0.20, 0.18, 0.40, 0.25, -1, 2.2, 1.8, -0.10, 0, 0, 0, -0.01], // slow grind
    [0.80, 0.20, 0.50, 0.50, 0, 1.2, 1.5, -0.05, 1, 0, 1, -0.02],  // side lunge
    [1.00, 0.30, 0.60, 0.40, 0, 1.3, 2.0, 0.06, 1, 0, 3, -0.045],  // dip pose, arched back
  ];
  private grooveM = { base: 0.45, wave: 0.18, hz: 0.5, bend: 0.35, up: 1, hipC: 1.2, roll: 1.3, arch: -0.02, sync: 0, snake: 0, dip: 0 };
  private legStyle = 0;
  private legAmt = 1;
  private shiftXAmt = 0;

  private applyGroove(env: RaveDancerEnv, bpm: number, step: number, move: number): void {
    const t = this.time;
    const beatHz = bpm / 60;
    const w = Math.PI * 2 * beatHz;
    const snap = 1 + this.beatPulse * 1.1;
    const energy = (0.42 + 0.58 * Math.min(1, env.mix)) * (env.section === "DROP" ? 1.3 : 1.0);
    const A = energy * snap;
    // Arms ride pure energy with no kick-snap: snapping reads as twitching.
    const Aarms = energy;
    const half = w * t * 0.5;
    const sw = Math.sin(half);
    const swQ = Math.sin(half + Math.PI / 2);
    const moveFloat = (t * beatHz) / 8;
    const next = (move + 1) % 8;
    // Anticipation: during the last 2 beats of each 8-beat move, blend the
    // targets toward the NEXT move so the routine chains into itself.
    const frac = moveFloat - Math.floor(moveFloat);
    let u = (frac - 0.75) / 0.25;
    u = u <= 0 ? 0 : u >= 1 ? 1 : u * u * (3 - 2 * u);
    // Ease all move parameters toward the blended targets. The ease is
    // deliberately slow (full melt over ~2 bars) so moves roll into each
    // other with no snapping — one continuous phrase.
    const rowA = RaveDancer3D.GROOVE_MOVES[move];
    const rowB = RaveDancer3D.GROOVE_MOVES[next];
    const g = this.grooveM;
    const k = Math.min(1, step * 1.6);
    const keys: Array<[keyof typeof g, number]> = [
      ["base", 0], ["wave", 1], ["hz", 2], ["bend", 3], ["up", 4],
      ["hipC", 5], ["roll", 6], ["arch", 7], ["sync", 8], ["snake", 9], ["dip", 11],
    ];
    for (const [key, idx] of keys) {
      const target = rowA[idx] + (rowB[idx] - rowA[idx]) * u;
      g[key] += (target - g[key]) * k;
    }
    // Leg style switches discretely at the blend midpoint; the amount dips
    // so the legs sweep through neutral instead of snapping.
    const styleTgt = u < 0.5 ? rowA[10] : rowB[10];
    if (styleTgt !== this.legStyle) {
      this.legStyle = styleTgt;
      this.legAmt = Math.min(this.legAmt, 0.25);
    }
    this.legAmt += (1 - this.legAmt) * Math.min(1, step * 2.5);
    const shiftTgt = this.legStyle === 1 ? 0.05 : 0;
    this.shiftXAmt += (shiftTgt - this.shiftXAmt) * Math.min(1, step * 2);

    // Torso groove: hips lead, spine/chest counter-sway with phase lag.
    // Sexy bias: big hip rolls, booty-bounce on the off-beat, deep body rolls.
    const sexy = env.section === "DROP" ? 1.35 : 1.0;
    const twerk = move === 3 || move === 7 || env.section === "DROP" ? 0.13 * A * Math.sin(2 * w * t) : 0;
    this.poseBone("hips", 0.08 * A * Math.sin(w * t) + twerk + g.arch * 0.5 * A, 0.20 * A * sw * g.hipC * sexy, 0.15 * A * swQ * g.hipC * sexy);
    this.poseBone("spine", g.roll * 0.07 * A * Math.sin(w * t + 0.6) + g.arch * A, -0.12 * A * sw * sexy, -0.09 * A * swQ * sexy);
    this.poseBone("chest", g.roll * 0.08 * A * Math.sin(w * t + 1.2) + g.arch * A, -0.10 * A * Math.sin(half + 0.6) * sexy, 0.07 * A * sw * sexy);
    this.poseBone("neck", 0.05 * Aarms * Math.sin(w * t), (0.09 + (move === 2 || move === 3 ? 0.12 : 0)) * Aarms * Math.sin(half * 0.5 + 1), 0);
    this.poseBone("head", 0.05 * Aarms * Math.sin(w * t + 0.4), (0.06 + (move === 2 || move === 3 ? 0.10 : 0)) * Aarms * Math.sin(half * 0.5), 0);

    // Arms. Bind is a T-pose, so a negative-L / positive-R Z offset brings
    // the arms toward the body; each move holds a slow open pose instead of
    // flailing (hands low and apart, overhead, or folded behind the head).
    const base = g.base;
    const waveAmp = g.wave;
    const waveHz = g.hz;
    const up = g.up;
    const wv = Math.sin(w * t * waveHz);
    const wvQ = Math.sin(w * t * waveHz + Math.PI / 2);
    // Snake arms: the wave ripples shoulder -> elbow -> wrist so the arms
    // pour instead of pumping.
    const wvE = Math.sin(w * t * waveHz - 0.7 * g.snake);
    const wvW = Math.sin(w * t * waveHz - 1.4 * g.snake);
    const wvQE = Math.sin(w * t * waveHz + Math.PI / 2 - 0.7 * g.snake);
    // Left arm: wave leads; right arm: mirrored on synced moves, resting
    // or alternating on freestyle moves.
    const synced = g.sync > 0.5;
    const resting = move === 3 || move === 5 ? 0.25 : 1;
    const lWave = waveAmp * (up > 0.5 ? wvQ : wv);
    const rWave = resting * waveAmp * (up > 0.5 ? wv : synced ? wv : wvQ);
    this.poseBone("shoulderL", 0, 0, -0.08 * Aarms * wv);
    this.poseBone("shoulderR", 0, 0, 0.08 * Aarms * wv);
    this.poseBone("upperarmL", 0.08 * Aarms * up * wv, 0, -base * Aarms - lWave * Aarms);
    this.poseBone("upperarmR", -0.08 * Aarms * up * wv, 0, base * Aarms + rWave * Aarms);
    this.poseBone("lowerarmL", -g.bend * Aarms - 0.2 * Aarms * Math.max(0, wvE), 0, 0);
    this.poseBone("lowerarmR", -g.bend * Aarms - 0.2 * Aarms * Math.max(0, wvQE), 0, 0);
    this.poseBone("handL", -0.08 * Aarms * wvE, 0, 0);
    this.poseBone("handR", -0.08 * Aarms * wvQE, 0, 0);

    // Legs: vocabulary blended through neutral so nothing snaps.
    // 0 = groove steps, 1 = side lunge, 3 = crouch, 6 = wide stance.
    const a = this.legAmt;
    const st = this.legStyle;
    const stepL = 0.5 + 0.5 * Math.sin(w * t);
    const stepR = 0.5 + 0.5 * Math.sin(w * t + Math.PI);
    // Groove-step base (fades out as styled moves take over).
    let ullEx = -0.28 * A * stepL * sexy, ulrEx = -0.28 * A * stepR * sexy;
    let ullEz = 0.03 * A * sw, ulrEz = -0.03 * A * sw;
    let lll = 0.38 * A * stepL, llr = 0.38 * A * stepR;
    let fl = 0.08 * A * stepL, fr = 0.08 * A * stepR;
    if (st === 1) {
      // Side lunge right: right leg forward bent, left leg straight back.
      ullEx = ullEx * (1 - a) + (-0.95 * 1.15 * A) * a;
      ulrEx = ulrEx * (1 - a) + (0.35 * 1.15 * A) * a;
      ullEz = 0.02 * 1.15 * A * sw;
      ulrEz = -0.02 * 1.15 * A * sw;
      lll = lll * (1 - a) + (0.95 * 1.15 * A) * a;
      llr = llr * (1 - a) + (0.10 * 1.15 * A) * a;
      fl = fl * (1 - a) + (0.10 * 1.15 * A) * a;
      fr = fr * (1 - a) + (0.05 * 1.15 * A) * a;
      this.poseBone("hips", 0.08 * A * Math.sin(w * t) + twerk + g.arch * 0.5 * A, (0.20 * g.hipC * sexy + 0.12) * A * sw, (0.15 * g.hipC * sexy - 0.06) * A * swQ);
      this.poseBone("chest", g.roll * 0.08 * A * Math.sin(w * t + 1.2) + g.arch * A, (-0.10 * sexy - 0.10) * A * Math.sin(half + 0.6), 0.07 * A * sw * sexy);
    } else if (st === 3) {
      // Deep crouch: both knees bent, torso folds over the thighs.
      ullEx = ullEx * (1 - a) + (-0.45 * 1.15 * A) * a;
      ulrEx = ulrEx * (1 - a) + (-0.45 * 1.15 * A) * a;
      ullEz = 0; ulrEz = 0;
      lll = lll * (1 - a) + (0.85 * 1.15 * A) * a;
      llr = llr * (1 - a) + (0.85 * 1.15 * A) * a;
      fl = fl * (1 - a) + (0.05 * 1.15 * A) * a;
      fr = fr * (1 - a) + (0.05 * 1.15 * A) * a;
    } else if (st === 6) {
      // Wide stance: thighs splay out, knees track over toes.
      ullEz = 0.03 * A * sw * (1 - a) + 0.22 * 1.15 * A * a;
      ulrEz = -0.03 * A * sw * (1 - a) - 0.22 * 1.15 * A * a;
      lll = lll * (1 - a) + 0.20 * 1.15 * A * a;
      llr = llr * (1 - a) + 0.20 * 1.15 * A * a;
      ullEx = ullEx * (1 - a) + (-0.12 * 1.15 * A) * a;
      ulrEx = ulrEx * (1 - a) + (-0.12 * 1.15 * A) * a;
    }
    this.poseBone("upperlegL", ullEx, 0, ullEz);
    this.poseBone("upperlegR", ulrEx, 0, ulrEz);
    this.poseBone("lowerlegL", lll, 0, 0);
    this.poseBone("lowerlegR", llr, 0, 0);
    this.poseBone("footL", fl, 0, 0);
    this.poseBone("footR", fr, 0, 0);
  }

  /**
   * Blend the dance library over the procedural pose. Move changes crossfade
   * inside the driver (no weight snap, no pop); the library eases in once at
   * startup and the procedural groove runs underneath the whole time, so
   * failures degrade to choreography, never to a frozen rig.
   */
  private applyMocap(step: number, move: number): void {
    if (!this.mocap) return;
    const m = ((move % 8) + 8) % 8;
    // First frame of each move visit steps the rotation forward, so moves
    // with several clips play a different take every time they come around.
    if (m !== this.lastMove) {
      this.lastMove = m;
      this.moveVisits[m]++;
    }
    const list = this.clipForMove[m] || [];
    const wantId = list.length > 0 ? list[(this.moveVisits[m] - 1) % list.length] : null;
    if (wantId !== this.mocapClip) {
      this.mocapClip = wantId;
      if (wantId) this.mocap.play(wantId);
    }
    const hasClip = !!wantId && this.mocap.currentId !== null;
    const targetW = hasClip ? 1 : 0;
    // Ease in once; move changes ride the driver's internal crossfade, so
    // the layer weight stays pinned at 1 instead of dipping to procedural.
    this.mocapWeight += (targetW - this.mocapWeight) * Math.min(1, step * 1.5);
    if (this.mocapWeight <= 0.001) return;
    if (!this.mocap.update(step)) {
      this.mocapClip = null;
      return;
    }
    const w = this.mocapWeight;
    this.bones.forEach((b, slot) => {
      const qm = this.mocap!.quatFor(slot as string);
      if (qm) b.quaternion.slerp(qm, w);
    });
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
    // Drive the shared rainbow-rim shader: hue base per variant, cycling
    // rainbow over time and body height, brightness pumped by the kick.
    if (this.hullMat) {
      this.hullUniforms.uTime.value = this.time;
      this.hullUniforms.uEnergy.value = this.glow;
      this.hullUniforms.uBeat.value = this.beatPulse;
      this.hullUniforms.uHue.value = this.variant === "angel" ? 0.52 : 0.0;
      this.hullUniforms.uHeight.value = Math.max(0.5, this.modelHeight);
    }

    // Breast jiggle: each kick pumps an underdamped vertical spring on the
    // chest bone so the bust bounces a beat behind the body.
    if (rising) this.jiggleV += 2.6;
    this.jiggleV += (-140 * this.jiggle - 9 * this.jiggleV) * step;
    this.jiggle += this.jiggleV * step;
    this.jiggle = Math.max(-0.3, Math.min(0.3, this.jiggle));

    // Procedural groove: relative offsets on the bind pose (never folds).
    // The library of real Mixamo dances plays on top where available,
    // blended in smoothly at its own tempo; procedural stays as the blend
    // base and the no-library fallback.
    const beatHz = bpm / 60;
    const move = Math.floor(((this.time * beatHz) / 8) % 8);
    this.applyGroove(env, bpm, step, move);

    const h = this.modelHeight;
    this.updateHair(env, step, h);
    // Chest lags the bounce on its spring so the bust jiggles.
    this.bounceBone("chest", this.jiggle * 0.05 * h);
    const bounce = Math.sin(this.time * (bpm / 60) * Math.PI * 2) * 0.05 * h * (0.4 + 0.6 * env.drums);
    this.model.position.y = this.baseY + bounce + this.beatPulse * 0.02 * h + this.grooveM.dip * h;
    // When the library leads (weight ~1), its steps own the stage: damp the
    // procedural sideways drift and turn so they stop fighting the mocap.
    const libLead = 1 - 0.6 * this.mocapWeight;
    this.model.position.x = (Math.sin(this.time * (bpm / 60) * Math.PI) * 0.03 * h + this.shiftXAmt * h) * libLead;
    this.model.rotation.y = this.baseTurnY + Math.sin(this.time * 0.5) * 0.12 * libLead;
    this.applyMocap(step, move);

    if (!this.camera || !this.propGroup) return;
    this.camRight.set(1, 0, 0).applyQuaternion(this.camera.quaternion);
    this.camUp.set(0, 1, 0).applyQuaternion(this.camera.quaternion);
    this.camera.getWorldDirection(this.tmpPos);
    const fwd = new THREE.Vector3(this.tmpPos.x, this.tmpPos.y, this.tmpPos.z);
    const camRight = this.camRight;
    const camUp = this.camUp;

    if (this.showFace && this.facePlane && this.faceTexture && this.faceMat && this.boneWorld("head", this.tmpPos) && this.camera) {
      const headBone = this.bones.get("head");
      if (headBone) {
        const headPos = this.tmpPos.clone();
        headBone.getWorldQuaternion(this.tmpQ);
        // Head-local anatomical axes rotated to world: the mount rides the
        // exact face side through any head turn or body spin.
        const fwdNow = this.tmpA.copy(this.faceFwdL).applyQuaternion(this.tmpQ);
        const upNow = this.tmpB.copy(this.faceUpL).applyQuaternion(this.tmpQ);
        this.tmpPos.copy(this.camera.position).sub(headPos).normalize();
        const facing = fwdNow.dot(this.tmpPos);
        // Eye-level anchor: a touch above the head joint, pushed off the
        // face surface along the face normal (clears the skull everywhere).
        const planeW = 0.30 * h;
        const planeH = 0.24 * h;
        this.facePlane.position.copy(headPos)
          .addScaledVector(upNow, 0.02 * h)
          .addScaledVector(fwdNow, 0.13 * h);
        // The face drifts around its canvas; counter-shift the plane so the
        // painted eyes/mouth stay glued to the anchor point.
        const fa = this.faceAnchor;
        if (fa) {
          this.facePlane.position
            .addScaledVector(camRight, -(fa.x - 0.5) * planeW)
            .addScaledVector(camUp, (fa.y - 0.5) * planeH);
        }
        this.facePlane.quaternion.copy(this.camera.quaternion);
        this.faceTexture.needsUpdate = true;
        // Facing fade: the billboard melts out as the head turns away so
        // the face can never paste itself over the back of the skull.
        const a = Math.max(0, Math.min(1, (facing - 0.02) / 0.12));
        this.faceMat.opacity = a;
        this.facePlane.visible = a > 0.01;
      }
    }

    // Rainbow light orbs: glued to the skull through any head turn via the
    // head-local frame, pushed just off the face surface. Eyes ride the
    // kick; the mouth opens and brightens with the voice stem.
    this.vocSmooth += ((env.vocals || 0) - this.vocSmooth) * Math.min(1, step * 8);
    const headBone = this.bones.get("head");
    if (headBone && (this.eyeL || this.mouthGroup) && this.boneWorld("head", this.tmpPos)) {
      const headPos = this.tmpPos.clone();
      headBone.getWorldQuaternion(this.tmpQ);
      const fwdW = this.tmpA.copy(this.faceFwdL).applyQuaternion(this.tmpQ);
      const upW = this.tmpB.copy(this.faceUpL).applyQuaternion(this.tmpQ);
      const sideW = this.tmpC.copy(this.faceSideL).applyQuaternion(this.tmpQ);
      if (this.eyeL && this.eyeR && this.eyeMat) {
        const eS = 1 + 0.30 * this.beatPulse;
        // Face-surface fit (hiphop bind scan: eye-band surface z≈+0.40 at
        // head+0.35, half-width ≈0.45): centers ride just off the skin with
        // the back hemisphere embedded so nothing floats or sinks.
        this.eyeL.position.copy(headPos)
          .addScaledVector(upW, 0.116 * h)
          .addScaledVector(sideW, 0.055 * h)
          .addScaledVector(fwdW, 0.085 * h);
        this.eyeR.position.copy(headPos)
          .addScaledVector(upW, 0.116 * h)
          .addScaledVector(sideW, -0.055 * h)
          .addScaledVector(fwdW, 0.085 * h);
        this.eyeL.scale.setScalar(eS);
        this.eyeR.scale.setScalar(eS);
        this.eyeUniforms.uTime.value = this.time;
        this.eyeUniforms.uDrive.value = 0.35 + this.beatPulse;
      }
      if (this.mouthGroup) {
        // Seat the lips on the mask surface (mask maxZ +0.386 at lip height,
        // so +0.075h clears it); the group orientation is the head
        // orientation composed with the base frame, so the mouth rides the
        // skull rigidly in 3D through turns.
        this.mouthGroup.position.copy(headPos)
          .addScaledVector(upW, 0.018 * h)
          .addScaledVector(fwdW, 0.075 * h);
        this.mouthGroup.quaternion.copy(this.tmpQ).multiply(this.mouthBaseQ);
        const v = (env.vowel ?? "").toUpperCase();
        let wMul = 1;
        if (v.includes("OO") || v.includes("UU")) wMul = 0.72;
        else if (v === "O" || v.includes("OH") || v.includes("AU")) wMul = 0.9;
        else if (v.includes("EE") || v.includes("II")) wMul = 1.3;
        else if (v.includes("AH") || v.includes("AA")) wMul = 1.18;
        // Rim-matched lip stroke: the silhouette's hue at the mouth's height.
        const vHm = Math.max(0, Math.min(1, (headPos.y + 0.018 * h) / Math.max(0.5, this.modelHeight)));
        const rimHue = (this.hullUniforms.uHue.value + this.time * 0.035 + vHm * 0.5) % 1;
        const open = Math.max(0, Math.min(1.5, this.vocSmooth * 1.4));
        if (this.mouthPlane) {
          this.mouthPlane.scale.set(wMul, 0.55 + 0.75 * Math.min(1, open), 1);
          this.drawMouth(v, open, rimHue);
          if (this.mouthTex) this.mouthTex.needsUpdate = true;
        }
        // Facing gate: hide when the skull turns away so the mouth never
        // pastes over the back of the head (same rule as the old billboard).
        if (this.camera) {
          const facingM = fwdW.dot(this.tmpC.copy(this.camera.position).sub(headPos).normalize());
          this.mouthGroup.visible = facingM > 0.05;
        }
      }
      // God-rays: root each beam at its emitter orb, aim along head-forward,
      // width-pulsed by its own audio stem (kick for eyes, voice for mouth).
      if (this.beamEyeMat) {
        this.beamEyeUniforms.uTime.value = this.time;
        this.beamEyeUniforms.uDrive.value = 0.25 + this.beatPulse * 1.3;
      }
      if (this.beamMouthMat) {
        this.beamMouthUniforms.uTime.value = this.time;
        this.beamMouthUniforms.uDrive.value = 0.2 + this.vocSmooth * 1.6;
      }
      const aimBeam = (beam: THREE.Mesh | null, from: THREE.Vector3, widthPulse: number): void => {
        if (!beam) return;
        beam.position.copy(from).addScaledVector(fwdW, 0.02 * h);
        beam.quaternion.setFromUnitVectors(_beamUp, fwdW);
        beam.scale.set(1 + widthPulse, 1, 1 + widthPulse);
      };
      if (this.eyeL && this.eyeR) {
        aimBeam(this.eyeBeamL, this.eyeL.position, 0.3 * this.beatPulse);
        aimBeam(this.eyeBeamR, this.eyeR.position, 0.3 * this.beatPulse);
      }
      if (this.mouthGroup && this.mouthGroup.visible) {
        aimBeam(this.mouthBeam, this.mouthGroup.position, 0.8 * this.vocSmooth);
      }

      // Skin-tight neon bikini + nipple/palm lights. Bands ride the chest
      // and hips quats and fit the live shoulder/hip spread; orbs sit on the
      // skin using a torso anatomical frame (spine up, shoulder-line side)
      // so head turns never drag them. Runs every frame: widths track the
      // dancing body, orbs pulse with the kick.
      {
        const chestB = this.bones.get("chest");
        const hipsB = this.bones.get("hips");
        if (chestB && hipsB && (this.bikiniTop || this.nippleL)) {
          const chestP = chestB.getWorldPosition(new THREE.Vector3());
          const chestQ = chestB.getWorldQuaternion(new THREE.Quaternion());
          const hipsP = hipsB.getWorldPosition(new THREE.Vector3());
          const hipsQ = hipsB.getWorldQuaternion(new THREE.Quaternion());
          const shL = this.bones.get("shoulderL");
          const shR = this.bones.get("shoulderR");
          const luL = this.bones.get("upperlegL");
          const luR = this.bones.get("upperlegR");
          let halfTop = 0.05 * h;
          let halfBot = 0.05 * h;
          if (shL && shR) {
            halfTop = Math.max(0.03 * h, shL.getWorldPosition(new THREE.Vector3()).distanceTo(shR.getWorldPosition(new THREE.Vector3())) / 2);
          }
          if (luL && luR) {
            halfBot = Math.max(0.03 * h, luL.getWorldPosition(new THREE.Vector3()).distanceTo(luR.getWorldPosition(new THREE.Vector3())) / 2);
          }
          const neckB = this.bones.get("neck");
          const upT = neckB
            ? neckB.getWorldPosition(new THREE.Vector3()).sub(hipsP).normalize()
            : new THREE.Vector3(0, 1, 0);
          const sideT = shL && shR
            ? shL.getWorldPosition(new THREE.Vector3()).sub(shR.getWorldPosition(new THREE.Vector3())).normalize()
            : new THREE.Vector3(1, 0, 0);
          const fwdT = new THREE.Vector3().crossVectors(sideT, upT).normalize();
          if (this.bikiniTop) {
            this.bikiniTop.position.copy(chestP);
            this.bikiniTop.quaternion.copy(chestQ);
            const s = Math.max(0.5, Math.min(2, (halfTop * 1.15 + 0.008 * h) / (0.13 * h)));
            this.bikiniTop.scale.set(s, 1, s);
          }
          if (this.bikiniBottom) {
            this.bikiniBottom.position.copy(hipsP).addScaledVector(upT, 0.01 * h);
            this.bikiniBottom.quaternion.copy(hipsQ);
            const s = Math.max(0.5, Math.min(2, (halfBot * 1.15 + 0.008 * h) / (0.12 * h)));
            this.bikiniBottom.scale.set(s, 1, s);
          }
          const eyePulse = 1 + 0.3 * this.beatPulse;
          if (this.nippleL) {
            this.nippleL.position.copy(chestP)
              .addScaledVector(upT, 0.02 * h)
              .addScaledVector(sideT, halfTop * 0.45)
              .addScaledVector(fwdT, halfTop * 0.6 + 0.005 * h);
            this.nippleL.scale.setScalar(eyePulse);
          }
          if (this.nippleR) {
            this.nippleR.position.copy(chestP)
              .addScaledVector(upT, 0.02 * h)
              .addScaledVector(sideT, -halfTop * 0.45)
              .addScaledVector(fwdT, halfTop * 0.6 + 0.005 * h);
            this.nippleR.scale.setScalar(eyePulse);
          }
          const handL = this.bones.get("handL");
          const handR = this.bones.get("handR");
          if (handL && this.palmL) {
            this.palmL.position.copy(handL.getWorldPosition(new THREE.Vector3())).addScaledVector(fwdT, 0.012 * h);
            this.palmL.scale.setScalar(1 + 0.2 * this.beatPulse);
          }
          if (handR && this.palmR) {
            this.palmR.position.copy(handR.getWorldPosition(new THREE.Vector3())).addScaledVector(fwdT, 0.012 * h);
            this.palmR.scale.setScalar(1 + 0.2 * this.beatPulse);
          }
        }
      }
    }

    const chest = this.bones.get("chest") ? "chest" : "spine";
    const hips = this.bones.get("hips") ? "hips" : "spine";
    if (this.variant === "devil") {
      const tailRoot = this.propGroup.getObjectByName("tailRoot");
      if (tailRoot && this.boneWorld(hips, this.tmpPos)) {
        // Behind the body, away from the viewer (fwd points into the scene).
        tailRoot.position.copy(this.tmpPos).addScaledVector(fwd, 0.06 * h);
        if (this.camera) tailRoot.quaternion.copy(this.camera.quaternion);
      }
      const st = RaveDancer3D.tailStyleById(this.tailStyle);
      const last = Math.max(1, Math.max(0, this.tailSegs.length - 1));
      const sway = Math.sin(this.time * st.freq) * st.amp + this.beatPulse * 0.5;
      this.tailSegs.forEach((seg, i) => {
        // Style curl lives on Z (screen-sideways) so each tail's shape reads
        // in silhouette; X only breathes depth. (Curl on X pitched tails
        // straight back behind the occluder — invisible from the front.)
        seg.rotation.x = 0.35 + Math.sin(this.time * st.freq - i * 0.85) * 0.18;
        seg.rotation.z = st.curl * (0.25 + (0.75 * i) / last) + sway * (0.4 + i * 0.18);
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
