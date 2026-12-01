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
      ids.push(c.name);
    }
    return ids;
  }

  get clipIds(): string[] {
    return [...this.actions.keys()];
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
   * is deliberately short (a beat-boundary hit, not a melt): long blends
   * drag limbs through non-choreographed in-betweens that read as broken.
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
        this.fade = { old: prev, t: 0, dur: 0.15 };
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
