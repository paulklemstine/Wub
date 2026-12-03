import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";

/**
 * MocapDriver: plays a library of real Mixamo dance clips on ANY humanoid
 * rig that shares the same joint layout, using relative-motion retargeting.
 *
 * Instead of three's retargetClip (which copies absolute world orientations
 * and folds mismatched rigs ~90 degrees), every frame we measure each source
 * bone's rotation DELTA from its own bind pose and compose that delta onto
 * the target's bind orientation:
 *
 *   targetLocal = parentNow^-1 * (bindTgt * bindSrc^-1 * srcNow)
 *
 * At clip time zero the delta is identity, so the target provably starts at
 * its own bind pose; error grows only with motion magnitude, never as a
 * constant fold. Position tracks are ignored on purpose (in-place dancing;
 * the caller keeps its own root bounce).
 *
 * Move changes crossfade INSIDE the source rig (two mixer actions with
 * complementary weights), so the blended source pose — and therefore the
 * retargeted target — never pops. Every take runs continuously, so each
 * visit samples a new section of the full dance instead of restarting.
 */
export interface MocapSlotDef {
  slot: string;
  target: THREE.Bone;
  source: THREE.Object3D;
}

interface SlotRuntime {
  def: MocapSlotDef;
  tgtBind: THREE.Quaternion;
  srcBind: THREE.Quaternion;
  /** Immediate parent (bone or group); static bind world below. */
  parentObj: THREE.Object3D | null;
  parentBind: THREE.Quaternion;
  depth: number;
  wantWorld: THREE.Quaternion;
  local: THREE.Quaternion;
}

export class MocapDriver {
  private mixer: THREE.AnimationMixer | null = null;
  private actions = new Map<string, THREE.AnimationAction>();
  private sourceRoot: THREE.Object3D | null = null;
  private slots: SlotRuntime[] = [];
  private bySlot = new Map<string, SlotRuntime>();
  /** Source bind-pose world orientations (captured at load, before any
   * mixer motion), for rest-pose calibration lookups. */
  private srcBindQuat = new Map<THREE.Object3D, THREE.Quaternion>();
  private current: string | null = null;
  private fade: { old: THREE.AnimationAction; t: number; dur: number } | null = null;
  private tmpA = new THREE.Quaternion();
  private tmpB = new THREE.Quaternion();
  // -- Pose-matched segues: sample takes without disturbing playback. --
  private takeClips = new Map<string, THREE.AnimationClip>();
  private takeTracks = new Map<string, Array<{ node: THREE.Object3D; prop: "quaternion" | "position" | "scale"; times: ArrayLike<number>; values: ArrayLike<number> }>>();
  private nodeByName = new Map<string, THREE.Object3D>();
  private slotTarget = new Map<string, THREE.Bone>();
  private slotSource = new Map<string, THREE.Object3D>();
  private srcHeight = 1.7;
  private takeEnergyRaw = new Map<string, number>();
  private energyNorm: { min: number; max: number } | null = null;
  private lastTake: string | null = null;

  /** Load one rig scene + every clip file onto a single mixer. Returns clip ids. */
  async init(loader: GLTFLoader, files: { id: string; url: string }[]): Promise<string[]> {
    const clips: THREE.AnimationClip[] = [];
    for (const f of files) {
      try {
        // eslint-disable-next-line no-await-in-loop
        const gltf: any = await loader.loadAsync(f.url);
        if (!this.sourceRoot && gltf.scene) this.sourceRoot = gltf.scene as THREE.Object3D;
        const anims = (gltf.animations || []) as THREE.AnimationClip[];
        for (const c of anims) {
          c.name = `${f.id}:${c.name}`;
          clips.push(c);
        }
      } catch {
        // Missing/corrupt clip file: that dance is simply unavailable.
      }
    }
    if (!this.sourceRoot || clips.length === 0) return [];
    this.sourceRoot.updateMatrixWorld(true);
    // Freeze the source bind pose (world orientations) before the mixer ever
    // moves anything; the target rig calibrates against these.
    this.srcBindQuat.clear();
    this.sourceRoot.traverse((o) => {
      this.srcBindQuat.set(o, o.getWorldQuaternion(new THREE.Quaternion()));
    });
    this.mixer = new THREE.AnimationMixer(this.sourceRoot);
    const ids: string[] = [];
    for (const c of clips) {
      // clipAction() creates the action on first call for a given clip.
      // Every library dance runs continuously from load at weight 0; move
      // changes only ride the weights, so each visit samples a new section
      // of the full take instead of restarting the same intro seconds.
      const act = this.mixer.clipAction(c);
      act.setLoop(THREE.LoopRepeat, Infinity);
      act.play();
      act.setEffectiveWeight(0);
      this.actions.set(c.name, act);
      this.takeClips.set(c.name, c);
      ids.push(c.name);
    }
    // Source height for scale-free pose features (hips world Y at rest).
    this.srcHeight = 1.7;
    try {
      const h = this.findSourceNode(["hips", "pelvis"]);
      if (h) {
        h.updateWorldMatrix(true, false);
        const y = new THREE.Vector3().setFromMatrixPosition(h.matrixWorld).y;
        if (isFinite(y) && y > 0.2) this.srcHeight = y;
      }
    } catch { /* keep default */ }
    return ids;
  }

  /** First source node whose name contains one of the fragments. */
  private findSourceNode(frags: string[]): THREE.Object3D | null {
    if (!this.sourceRoot) return null;
    let found: THREE.Object3D | null = null;
    this.sourceRoot.traverse((o) => {
      if (found) return;
      const n = (o.name || "").toLowerCase();
      if (n && frags.some((f) => n.includes(f))) found = o;
    });
    return found;
  }

  get clipIds(): string[] {
    return [...this.actions.keys()];
  }

  // ------------------------------------------------------------------
  // Pose-matched segues: sample any take's pose without touching the live
  // mixer (nearest-keyframe reads straight off the clip tracks), so the
  // next dance can be chosen for body continuity: hands and feet land
  // where the current dance leaves them.
  // ------------------------------------------------------------------

  /** Track list for a take, with each track resolved to its source node. */
  private takeTrackList(takeId: string): Array<{ node: THREE.Object3D; prop: "quaternion" | "position" | "scale"; times: ArrayLike<number>; values: ArrayLike<number> }> {
    const cached = this.takeTracks.get(takeId);
    if (cached) return cached;
    const out: Array<{ node: THREE.Object3D; prop: "quaternion" | "position" | "scale"; times: ArrayLike<number>; values: ArrayLike<number> }> = [];
    const clip = this.takeClips.get(takeId);
    if (clip && this.sourceRoot) {
      if (this.nodeByName.size === 0) {
        this.sourceRoot.traverse((o) => {
          if (o.name && !this.nodeByName.has(o.name)) this.nodeByName.set(o.name, o);
        });
      }
      for (const track of clip.tracks as unknown as Array<{ name: string; times: ArrayLike<number>; values: ArrayLike<number> }>) {
        const dot = track.name.lastIndexOf(".");
        if (dot < 0) continue;
        const nodeName = track.name.slice(0, dot);
        const prop = track.name.slice(dot + 1) as "quaternion" | "position" | "scale";
        if (prop !== "quaternion" && prop !== "position" && prop !== "scale") continue;
        const node = this.nodeByName.get(nodeName) ?? this.nodeByName.get(nodeName.replace(/_\d+$/, ""));
        if (!node || track.times.length === 0) continue;
        out.push({ node, prop, times: track.times, values: track.values });
      }
    }
    this.takeTracks.set(takeId, out);
    return out;
  }

  /** Nearest-keyframe sample of one track into a target quat/vec. */
  private sampleTrack(t: { times: ArrayLike<number>; values: ArrayLike<number> }, time: number, isQuat: boolean, outQ: THREE.Quaternion, outV: THREE.Vector3): void {
    const n = t.times.length;
    let bi = 0;
    let bd = Math.abs(t.times[0] - time);
    for (let i = 1; i < n; i++) {
      const d = Math.abs(t.times[i] - time);
      if (d < bd) { bd = d; bi = i; }
    }
    const v = t.values;
    if (isQuat) outQ.set(v[bi * 4] as number, v[bi * 4 + 1] as number, v[bi * 4 + 2] as number, v[bi * 4 + 3] as number);
    else outV.set(v[bi * 3] as number, v[bi * 3 + 1] as number, v[bi * 3 + 2] as number);
  }

  /** World position of a source node with one take's pose applied at time t. */
  private sourceNodePos(node: THREE.Object3D, takeId: string, t: number, out: THREE.Vector3): THREE.Vector3 {
    // Gather this take's overrides along the ancestor chain (root first).
    const chain: THREE.Object3D[] = [];
    let n: THREE.Object3D | null = node;
    while (n && n !== this.sourceRoot) {
      chain.unshift(n);
      n = n.parent;
    }
    const tracks = this.takeTrackList(takeId);
    const byNode = new Map<THREE.Object3D, { q?: THREE.Quaternion; p?: THREE.Vector3; s?: THREE.Vector3 }>();
    for (const tr of tracks) {
      if (!chain.includes(tr.node)) continue;
      let e = byNode.get(tr.node);
      if (!e) { e = {}; byNode.set(tr.node, e); }
      if (tr.prop === "quaternion") {
        const q = new THREE.Quaternion();
        this.sampleTrack(tr, t, true, q, new THREE.Vector3());
        e.q = q;
      } else {
        const v = new THREE.Vector3();
        this.sampleTrack(tr, t, false, new THREE.Quaternion(), v);
        if (tr.prop === "position") e.p = v; else e.s = v;
      }
    }
    const m = new THREE.Matrix4();
    const M = new THREE.Matrix4().identity();
    for (const c of chain) {
      const o = byNode.get(c);
      // NOTE: composed into a scratch matrix, never written back — the live
      // mixer state is untouched.
      m.compose(o?.p ?? c.position, o?.q ?? c.quaternion, o?.s ?? c.scale);
      M.multiply(m);
    }
    return out.setFromMatrixPosition(M);
  }

  /** Scale-free end-effector signature: hips-relative offsets of the hands,
   * feet and head, divided by rig height. Comparable across any two takes
   * (or against the live target rig) regardless of proportions. */
  private poseFeature(takeId: string, t: number, slots: { [k: string]: THREE.Object3D }, height: number, hips: THREE.Vector3, out: number[]): number[] | null {
    const keys = ["handL", "handR", "footL", "footR", "head"];
    const v = new THREE.Vector3();
    for (const k of keys) {
      const node = slots[k];
      if (!node) return null;
      this.sourceNodePos(node, takeId, t, v);
      out.push((v.x - hips.x) / height, (v.y - hips.y) / height, (v.z - hips.z) / height);
    }
    return out;
  }

  /** Current live pose of the TARGET rig in the same feature space. */
  private targetFeature(height: number): number[] | null {
    const keys = ["handL", "handR", "footL", "footR", "head"];
    const hips = this.slotTarget.get("hips");
    if (!hips) return null;
    const hp = new THREE.Vector3();
    hips.getWorldPosition(hp);
    const out: number[] = [];
    const v = new THREE.Vector3();
    for (const k of keys) {
      const b = this.slotTarget.get(k);
      if (!b) return null;
      b.getWorldPosition(v);
      out.push((v.x - hp.x) / height, (v.y - hp.y) / height, (v.z - hp.z) / height);
    }
    return out;
  }

  /** Mean joint speed of a take (cached): samples 12 snapshots across the
   * clip and sums per-slot angular travel. */
  takeEnergy(takeId: string): number {
    const cached = this.takeEnergyRaw.get(takeId);
    if (cached !== undefined) return cached;
    const clip = this.takeClips.get(takeId);
    const tracks = this.takeTrackList(takeId);
    let raw = 0;
    if (clip && clip.duration > 0 && tracks.length > 0) {
      const K = 12;
      const qA = new THREE.Quaternion();
      const qB = new THREE.Quaternion();
      const dummy = new THREE.Vector3();
      for (let k = 1; k <= K; k++) {
        let step = 0;
        let n = 0;
        for (const tr of tracks) {
          if (tr.prop !== "quaternion") continue;
          this.sampleTrack(tr, (clip.duration * (k - 1)) / K, true, qA, dummy);
          this.sampleTrack(tr, (clip.duration * k) / K, true, qB, dummy);
          const d = qA.angleTo(qB);
          if (isFinite(d)) { step += d; n++; }
        }
        if (n > 0) raw += step / n;
      }
      raw /= clip.duration;
    }
    this.takeEnergyRaw.set(takeId, raw);
    return raw;
  }

  private normEnergy(takeId: string): number {
    if (!this.energyNorm) {
      let mn = Infinity;
      let mx = -Infinity;
      for (const id of this.actions.keys()) {
        const e = this.takeEnergy(id);
        if (e < mn) mn = e;
        if (e > mx) mx = e;
      }
      if (!isFinite(mn) || !isFinite(mx) || mx - mn < 1e-9) this.energyNorm = { min: 0, max: 1 };
      else this.energyNorm = { min: mn, max: mx };
    }
    const { min, max } = this.energyNorm;
    return Math.max(0, Math.min(1, (this.takeEnergy(takeId) - min) / (max - min + 1e-9)));
  }

  /**
   * Choose the next take for musical, seamless dancing: the candidate whose
   * CURRENT pose (takes run continuously, so "now" is mid-dance) lands
   * closest to the live blended pose — hands and feet already where the
   * next move wants them — biased toward the music's energy and away from
   * immediate repeats. Returns a take id, or null when nothing qualifies.
   */
  pickTake(candidates: string[], targetEnergy: number, targetHeight: number): string | null {
    const ids = candidates.filter((id) => this.actions.has(id));
    if (ids.length === 0) return null;
    if (ids.length === 1) {
      this.lastTake = ids[0];
      return ids[0];
    }
    const tgt = this.targetFeature(Math.max(0.5, targetHeight));
    const slotMap: { [k: string]: THREE.Object3D } = {};
    for (const [slot, node] of this.slotSource) slotMap[slot] = node;
    const hipsNode = this.slotSource.get("hips");
    let hipsPos = new THREE.Vector3();
    if (hipsNode) hipsNode.getWorldPosition(hipsPos);
    let best: string | null = null;
    let bestScore = Infinity;
    for (const id of ids) {
      const act = this.actions.get(id);
      const clip = this.takeClips.get(id);
      let poseDist = 0.5; // neutral when a take can't be sampled
      if (act && clip && clip.duration > 0 && tgt && hipsNode) {
        const t = ((act.time % clip.duration) + clip.duration) % clip.duration;
        const feat: number[] = [];
        if (this.poseFeature(id, t, slotMap, Math.max(0.5, this.srcHeight), hipsPos, feat)) {
          let d = 0;
          for (let i = 0; i < feat.length; i++) {
            const dd = feat[i] - (tgt[i] ?? 0);
            d += dd * dd;
          }
          poseDist = Math.sqrt(d);
        }
      }
      let score = poseDist + 0.5 * Math.abs(this.normEnergy(id) - targetEnergy);
      if (id === this.lastTake) score += 0.12;
      if (score < bestScore) { bestScore = score; best = id; }
    }
    if (best) this.lastTake = best;
    return best;
  }

  /** Source bind-pose world orientation of a node (clone), or null. */
  bindQuatOf(o: THREE.Object3D): THREE.Quaternion | null {
    const q = this.srcBindQuat.get(o);
    return q ? q.clone() : null;
  }

  /** Source-rig nodes for name matching (plain Object3D hierarchy is fine). */
  get sourceNodes(): THREE.Object3D[] {
    if (!this.sourceRoot) return [];
    const out: THREE.Object3D[] = [];
    this.sourceRoot.traverse((o) => out.push(o));
    return out.filter((o) => o !== this.sourceRoot);
  }

  /** Bind target-model bones to source nodes. Call once per model (after its bind snapshot). */
  bindModel(slots: MocapSlotDef[]): boolean {
    this.slots = [];
    this.bySlot.clear();
    this.slotTarget.clear();
    this.slotSource.clear();
    if (slots.length < 8) return false;
    // Rewind the source rig to its bind pose first: on model switches the
    // mixer may have left the shared source mid-dance, and srcBind must be
    // captured at rest (as in the mxrel proof), never mid-pose.
    try {
      if (this.mixer) this.mixer.setTime(0);
    } catch { /* keep current pose; binds degrade gracefully */ }
    if (this.sourceRoot) this.sourceRoot.updateMatrixWorld(true);
    const byTarget = new Map<THREE.Object3D, string>();
    for (const s of slots) byTarget.set(s.target, s.slot);
    for (const def of slots) {
      this.slotTarget.set(def.slot, def.target as THREE.Bone);
      this.slotSource.set(def.slot, def.source);
      def.target.updateWorldMatrix(true, false);
      def.source.updateWorldMatrix(true, false);
      // Depth from the scene root so parents always solve before children.
      let depth = 0;
      let q: THREE.Object3D | null = def.target.parent;
      while (q) { depth++; q = q.parent; }
      const parentObj: THREE.Object3D | null = def.target.parent;
      const parentBind = parentObj
        ? parentObj.getWorldQuaternion(new THREE.Quaternion())
        : new THREE.Quaternion();
      const rt: SlotRuntime = {
        def,
        tgtBind: def.target.getWorldQuaternion(new THREE.Quaternion()),
        srcBind: def.source.getWorldQuaternion(new THREE.Quaternion()),
        parentObj,
        parentBind,
        depth,
        wantWorld: new THREE.Quaternion(),
        local: new THREE.Quaternion(),
      };
      this.slots.push(rt);
      this.bySlot.set(def.slot, rt);
    }
    // Shallow-first: a mapped parent's wantWorld is ready before its child
    // needs it (SLOTS order already satisfies this; depth sort guarantees it
    // for any rig, including unmapped intermediates like Quaternius' Body).
    this.slots.sort((a, b) => a.depth - b.depth);
    return true;
  }

  /**
   * Switch dances with a source-space crossfade. All library takes run
   * continuously, so the incoming dance is NOT restarted — the mixer
   * weights ramp complementarily from the outgoing action to it. The dip
   * is deliberately short (a beat-boundary hit, not a melt): with
   * pose-matched take selection the endpoints already meet, so a longer
   * blend would only drag limbs through non-choreographed in-betweens.
   */
  play(idPrefix: string): boolean {
    if (!this.mixer) return false;
    const id = [...this.actions.keys()].find((k) => k === idPrefix || k.indexOf(`${idPrefix}:`) === 0);
    if (!id) return false;
    if (this.current === id) return true;
    const act = this.actions.get(id);
    if (!act) return false;
    if (this.current) {
      const prev = this.actions.get(this.current);
      if (prev && prev !== act) {
        prev.setEffectiveWeight(1);
        this.fade = { old: prev, t: 0, dur: 0.2 };
      }
    }
    this.current = id;
    act.setEffectiveWeight(this.fade ? 0 : 1);
    if (!act.isRunning()) act.play();
    return true;
  }

  get currentId(): string | null {
    return this.current;
  }

  /** Advance the source clip(s) and recompute every slot's target-space quat. */
  update(dt: number): boolean {
    if (!this.mixer || !this.current) return false;
    const step = Math.min(0.08, Math.max(0.0001, dt));
    // Resolve the move-change crossfade before advancing so the mixer
    // blends on this frame's weights.
    const cur = this.actions.get(this.current);
    if (this.fade) {
      this.fade.t += step;
      const u = Math.min(1, this.fade.t / this.fade.dur);
      const a = u * u * (3 - 2 * u);
      this.fade.old.setEffectiveWeight(1 - a);
      if (cur) cur.setEffectiveWeight(a);
      if (u >= 1) {
        this.fade.old.setEffectiveWeight(0);
        this.fade = null;
      }
    } else if (cur) {
      cur.setEffectiveWeight(1);
    }
    this.mixer.update(step);
    if (this.sourceRoot) this.sourceRoot.updateMatrixWorld(true);
    // Bone -> slot for immediate-parent lookups (unmapped intermediates like
    // Quaternius' Body stay at bind, so their static parentBind is exact).
    const slotOf = new Map<THREE.Object3D, SlotRuntime>();
    for (const rt of this.slots) slotOf.set(rt.def.target, rt);
    const done = new Set<string>();
    for (const rt of this.slots) {
      const sq = rt.def.source.getWorldQuaternion(this.tmpA);
      // wantWorld = tgtBind * (srcBind^-1 * srcNow)
      const want = this.tmpB.copy(rt.srcBind).invert().multiply(sq);
      want.premultiply(rt.tgtBind);
      rt.wantWorld.copy(want);
      // local = parentNow^-1 * wantWorld, where parentNow is the mapped
      // parent's just-computed wantWorld when the IMMEDIATE parent is itself
      // mapped (depth sort guarantees it is ready), else the static bind
      // parent. Using the nearest mapped ancestor here (instead of the
      // immediate parent) folds centimeter rigs ~90 deg — the mxrel bug.
      let parentW: THREE.Quaternion = rt.parentBind;
      const par = rt.parentObj;
      if (par) {
        const prt = slotOf.get(par);
        if (prt && done.has(prt.def.slot)) parentW = prt.wantWorld;
      }
      // local = parentNow^-1 * wantWorld
      rt.local.copy(parentW).invert().multiply(want);
      done.add(rt.def.slot);
    }
    return true;
  }

  quatFor(slot: string): THREE.Quaternion | null {
    const rt = this.bySlot.get(slot);
    return rt ? rt.local : null;
  }
}
