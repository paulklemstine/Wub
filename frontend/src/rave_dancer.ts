// -----------------------------------------------------------------------------
// Rave Dancer: a neon line-art devil woman dancing dead-centre of the lightshow.
//
// Only her CONTOUR is drawn. The body is one union silhouette punched hollow
// with a destination-out pass, so there is no fill, no bikini and no interior
// seams: just a burning outline around a nude figure. An oversized head carries
// the Wub creature's own animated eyes and mouth, composited from its live face
// buffer and aligned on the anchor the avatar reports.
//
// The tail is drawn BEHIND the body in the same pass, so the same punch-out
// erases any part of it that falls inside her silhouette: it can only ever be
// seen emerging from behind her.
//
// Pose and jiggle are beat-locked to the transport:
//   transport -> a sharp accent on every beat (step, hip snap, head bob)
//   drums     -> knee lift, chest bounce, hip pop
//   bass      -> slow body roll, hair whip, thigh sway
//   vocals    -> arm swing height, shoulder shimmy
//   mix       -> rim-light and backlight intensity
// -----------------------------------------------------------------------------

export interface RaveDancerEnv {
  drums: number;
  bass: number;
  vocals: number;
  other: number;
  mix: number;
  bpm: number;
  section: string;
}

export interface FaceAnchor {
  x: number;
  y: number;
  scale: number;
}

const TAU = Math.PI * 2;

/** Dance routine: every entry is one 8-beat sequence. */
interface DanceMove {
  sway: number;
  twerk: number;
  roll: number;
  arm: number;
  arch: number;
  /** High leg raise / kick, 0..1 */
  leg: number;
  /** Wide straddle, 0..1 */
  split: number;
  /** Knee bend / squat, 0..1 */
  crouch: number;
}

const MOVES: DanceMove[] = [
  { sway: 1.00, twerk: 0.15, roll: 0.60, arm: 1.00, arch: 0.30, leg: 0.00, split: 0.00, crouch: 0.00 }, // step-touch
  { sway: 0.22, twerk: 1.00, roll: 0.25, arm: 0.50, arch: 0.80, leg: 0.10, split: 0.00, crouch: 0.55 }, // twerk
  { sway: 0.50, twerk: 0.10, roll: 1.00, arm: 1.20, arch: 0.60, leg: 0.15, split: 0.00, crouch: 0.10 }, // body roll
  { sway: 0.90, twerk: 0.35, roll: 0.50, arm: 0.70, arch: 0.40, leg: 0.20, split: 0.10, crouch: 0.25 }, // hip circle
  { sway: 0.45, twerk: 0.60, roll: 0.80, arm: 1.80, arch: 0.90, leg: 0.40, split: 0.00, crouch: 0.00 }, // hair flip
  { sway: 0.70, twerk: 0.45, roll: 0.90, arm: 0.60, arch: 1.10, leg: 0.30, split: 0.00, crouch: 0.15 }, // slow grind
  { sway: 0.35, twerk: 0.85, roll: 0.40, arm: 0.90, arch: 0.20, leg: 0.10, split: 0.20, crouch: 0.90 }, // deep drop
  { sway: 0.18, twerk: 0.05, roll: 0.35, arm: 1.60, arch: 0.50, leg: 1.00, split: 0.00, crouch: 0.00 }, // high kick
  { sway: 0.20, twerk: 0.05, roll: 0.30, arm: 0.95, arch: 0.30, leg: 0.05, split: 1.00, crouch: 0.35 }, // straddle
  { sway: 0.26, twerk: 0.10, roll: 0.70, arm: 1.15, arch: 0.95, leg: 0.75, split: 0.15, crouch: 0.05 }, // arabesque
  { sway: 0.85, twerk: 0.25, roll: 0.55, arm: 1.70, arch: 0.45, leg: 0.05, split: 0.30, crouch: 0.55 }, // windmill
  { sway: 0.55, twerk: 0.70, roll: 0.35, arm: 0.45, arch: 0.25, leg: 0.45, split: 0.20, crouch: 0.80 }, // squat bounce
  { sway: 0.75, twerk: 0.20, roll: 0.85, arm: 0.75, arch: 0.65, leg: 0.60, split: 0.55, crouch: 0.20 }, // side kick
  { sway: 0.60, twerk: 0.50, roll: 0.45, arm: 1.40, arch: 0.35, leg: 0.10, split: 0.00, crouch: 0.40 }, // shimmy
];

const clamp = (v: number, lo: number, hi: number): number =>
  v < lo ? lo : v > hi ? hi : v;

/** One damped-spring step: gives the jiggle channels their overshoot. */
function spring(
  value: number,
  vel: number,
  target: number,
  stiffness: number,
  damping: number,
  dt: number
): [number, number] {
  const accel = (target - value) * stiffness - vel * damping;
  const v = vel + accel * dt;
  return [value + v * dt, v];
}

/** Two-bone IK: returns the knee/elbow position for a hip->foot chain. */
function ik2(
  hx: number,
  hy: number,
  tx: number,
  ty: number,
  l1: number,
  l2: number,
  bendSign: number
): { x: number; y: number } {
  const dx = tx - hx;
  const dy = ty - hy;
  const raw = Math.hypot(dx, dy);
  const d = clamp(raw, Math.abs(l1 - l2) + 0.001, l1 + l2 - 0.001);
  const cosA = clamp((l1 * l1 + d * d - l2 * l2) / (2 * l1 * d), -1, 1);
  const a = Math.acos(cosA);
  const base = Math.atan2(dy, dx);
  const ang = base + bendSign * a;
  return { x: hx + Math.cos(ang) * l1, y: hy + Math.sin(ang) * l1 };
}

interface Pt {
  x: number;
  y: number;
}

/** Tapered capsule path (wide at `a`, narrow at `b`). */
function limbPath(
  c: CanvasRenderingContext2D,
  a: Pt,
  b: Pt,
  w1: number,
  w2: number
): void {
  const th = Math.atan2(b.y - a.y, b.x - a.x);
  const r1 = Math.max(0.5, w1 * 0.5);
  const r2 = Math.max(0.5, w2 * 0.5);
  c.beginPath();
  c.arc(a.x, a.y, r1, th + Math.PI * 0.5, th - Math.PI * 0.5, false);
  c.arc(b.x, b.y, r2, th - Math.PI * 0.5, th + Math.PI * 0.5, false);
  c.closePath();
}

export class RaveDancer {
  private canvas: HTMLCanvasElement | null = null;
  private ctx: CanvasRenderingContext2D | null = null;

  // The live Wub face buffer + where the eyes/mouth sit inside it.
  private faceCanvas: HTMLCanvasElement | null = null;
  private faceAnchor: FaceAnchor = { x: 0.5, y: 0.5, scale: 1 };

  private off: HTMLCanvasElement | null = null;
  private offCtx: CanvasRenderingContext2D | null = null;

  private time = 0;
  private phase = 0;

  // Damped springs: chest bounce, hip pop, hair/tail whip.
  // Each breast rides its OWN spring so they jiggle independently.
  private chest = 0;
  private chestVel = 0;
  private breastL = 0;
  private breastVelL = 0;
  private breastR = 0;
  private breastVelR = 0;
  private hip = 0;
  private hipVel = 0;
  private hair = 0;
  private hairVel = 0;

  // Beat clock: one sharp accent per beat, alternating step side.
  private lastBeat = -1;
  private stepSide = 1;
  private beatPulse = 0;

  // Dance-move sequencer. Each entry is a blend weight; every 8 beats the
  // routine advances and the weights crossfade into the next move.
  // 0 step-touch, 1 twerk, 2 body roll, 3 hip circle, 4 hair flip.
  private moveW: number[] = MOVES.map((_, i) => (i === 0 ? 1 : 0));

  // Rear-view blend: she turns around and shows her buttocks during the
  // twerk-heavy passages, then turns back. 0 = front, 1 = back.
  private rearW = 0;

  private glow = 0;
  private lastKick = 0;
  private lastDt = 1 / 60;
  private visible = true;

  // Weighted tail: verlet chain that drags behind her hips.
  private tailChain: Array<{ x: number; y: number; px: number; py: number }> = [];
  private tailKick = 0;

  /** "devil" gets horns and a spade tail; "angel" gets wings and a halo. */
  public variant: "devil" | "angel" = "devil";
  /** Horizontal placement as a fraction of the stage width. */
  public centerX = 0.5;
  /** Size multiplier so two figures can share the stage. */
  public sizeScale = 1;
  /** Offsets her place in the 7-move routine so the duo is never in lockstep. */
  public moveBias = 0;

  public attach(canvas: HTMLCanvasElement | null): void {
    this.canvas = canvas;
    this.ctx = canvas ? canvas.getContext("2d") : null;
  }

  /** Point her at the creature's live face buffer. */
  public attachFace(canvas: HTMLCanvasElement | null): void {
    this.faceCanvas = canvas;
  }

  /** Tell her where the eyes and mouth were painted this frame. */
  public setFaceAnchor(anchor: FaceAnchor): void {
    this.faceAnchor = anchor;
  }

  public setVisible(on: boolean): void {
    this.visible = on;
    if (this.canvas) this.canvas.style.display = on ? "block" : "none";
  }

  public update(env: RaveDancerEnv, dt: number): void {
    const step = clamp(dt, 0.001, 0.08);
    this.lastDt = step;
    this.time += step;
    const bpm = clamp(env.bpm || 126, 60, 200);
    this.phase += step * (bpm / 60) * TAU;

    // Hard beat accent: every beat the pose snaps to the other side and the
    // springs take a hit, so the dancing reads on the beat and not just near it.
    const beat = Math.floor(this.phase / TAU);
    if (beat !== this.lastBeat) {
      this.lastBeat = beat;
      this.stepSide = -this.stepSide;
      this.beatPulse = 1;
      this.hipVel += 4.2 * this.stepSide;
      this.chestVel += 2.6;
      this.hairVel += 1.4;
      this.tailKick = 1;
    }
    this.beatPulse = Math.max(0, this.beatPulse - step * 4.2);

    const moveIdx = (Math.floor(beat / 4) + this.moveBias) % MOVES.length;
    for (let i = 0; i < MOVES.length; i++) {
      const target = i === moveIdx ? 1 : 0;
      this.moveW[i] += (target - this.moveW[i]) * Math.min(1, step * 2.5);
    }

    const kick = env.drums;
    const rising = kick > 0.28 && kick > this.lastKick + 0.05;
    this.lastKick = this.lastKick * 0.82 + kick * 0.18;
    const punch = rising ? Math.min(1, kick * 1.35) : 0;

    // Softer springs + bigger drive = perkier, bouncier breasts.
    // Each breast has its OWN spring (different stiffness, opposite beat
    // excitation) so they never move as one plate.
    const chestTarget = 0.26 * env.bass + 1.15 * punch;
    [this.chest, this.chestVel] = spring(this.chest, this.chestVel, chestTarget, 128, 6.8, step);
    const driveL = chestTarget + (this.stepSide > 0 ? 0.22 * this.beatPulse : 0);
    const driveR = chestTarget + (this.stepSide < 0 ? 0.22 * this.beatPulse : 0);
    [this.breastL, this.breastVelL] = spring(this.breastL, this.breastVelL, driveL, 118, 6.2, step);
    [this.breastR, this.breastVelR] = spring(this.breastR, this.breastVelR, driveR, 138, 7.4, step);
    // Turn her around for the twerk passages: rear view fades in with the
    // twerk weight and out again after.
    const wTwerkNow = this.moveW.reduce((acc, w, i) => acc + w * MOVES[i].twerk, 0);
    const rearTarget = wTwerkNow > 0.45 ? 1 : 0;
    this.rearW += (rearTarget - this.rearW) * Math.min(1, step * 1.6);
    const hipTarget = 0.22 * env.drums + 0.55 * punch;
    [this.hip, this.hipVel] = spring(this.hip, this.hipVel, hipTarget, 190, 10, step);
    const hairTarget = 0.5 * env.bass + 0.25 * env.mix;
    [this.hair, this.hairVel] = spring(this.hair, this.hairVel, hairTarget, 90, 9, step);

    const glowTarget = 0.25 + 0.75 * env.mix;
    this.glow += (glowTarget - this.glow) * Math.min(1, step * 6);
  }

  /** Paint her into the attached canvas, centred on the stage. */
  public draw(clear = true): void {
    if (!this.visible || !this.canvas) return;
    if (!this.ctx) this.ctx = this.canvas.getContext("2d");
    const ctx = this.ctx;
    if (!ctx) return;

    const rect = this.canvas.getBoundingClientRect();
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = Math.max(160, Math.round((rect.width || this.canvas.width || 640) * dpr));
    const h = Math.max(120, Math.round((rect.height || this.canvas.height || 360) * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
    if (clear) ctx.clearRect(0, 0, w, h);

    const isAngel = this.variant === "angel";
    const u = (Math.min(w, h) / 135) * this.sizeScale;
    const originX = w * this.centerX;
    const hipLineY = h * 0.615;
    const phase = this.phase;
    const glow = this.glow;
    const accent = this.beatPulse;
    const side = this.stepSide;
    const rimColor = isAngel ? "#9fe9ff" : "#ff3410";
    const backGlow = isAngel ? "255, 200, 120" : "255, 40, 20";
    const mv = this.moveW;
    let wSway = 0;
    let wTwerk = 0;
    let wRoll = 0;
    let wArm = 0;
    let wArch = 0;
    let wLeg = 0;
    let wSplit = 0;
    let wCrouch = 0;
    for (let i = 0; i < MOVES.length; i++) {
      const m = MOVES[i];
      const w = mv[i];
      wSway += w * m.sway;
      wTwerk += w * m.twerk;
      wRoll += w * m.roll;
      wArm += w * m.arm;
      wArch += w * m.arch;
      wLeg += w * m.leg;
      wSplit += w * m.split;
      wCrouch += w * m.crouch;
    }
    // Twerk: fast 16th-note hip bounce that drives the glute pop.
    const twerk = Math.max(0, Math.sin(phase * 4)) * wTwerk;

    // -- pose ----------------------------------------------------------------
    const sway = Math.sin(phase);
    const double = Math.sin(phase * 2);
    const bounce = double * 2.0 * (0.35 + 0.65 * this.hip);
    const lean = 0.115 * sway * (0.5 + wSway * 0.5) + 0.07 * this.hip + 0.07 * accent * side;
    const bodyRoll = (0.115 * Math.sin(phase * 0.5) + 0.035 * accent * side) * (0.4 + wRoll) + 0.05 * this.hip;

    // Back arch: the lower back hollows while the chest lifts, deepening on the
    // beat. This is what sells the rear three-quarter read.
    const arch = clamp(0.18 + 0.50 * accent + 0.35 * wArch, 0, 1.15);

    const hipX = originX + sway * 6.5 * wSway * u + accent * 2.6 * u * side + twerk * 0.6 * u * side;
    // Hips drop on every twerk pulse; the glutes follow a beat later.
    const hipY = hipLineY + bounce * u + accent * 1.0 * u + arch * 0.6 * u - twerk * 1.7 * u + wCrouch * 8.5 * u;

    const thigh = 19 * u;
    const shin = 19 * u;
    const upperArm = 13 * u;
    const foreArm = 12 * u;

    const hipL: Pt = { x: hipX - 4.2 * u, y: hipY - 0.5 * u };
    const hipR: Pt = { x: hipX + 4.2 * u, y: hipY - 0.5 * u };

    // The beat picks which foot pops; the other stays planted.
    const liftL = (Math.max(0, Math.sin(phase)) * 5.5 + (side > 0 ? accent * 7 : 0)) * u * (0.4 + 0.6 * this.hip);
    const liftR = (Math.max(0, Math.sin(phase + Math.PI)) * 5.5 + (side < 0 ? accent * 7 : 0)) * u * (0.4 + 0.6 * this.hip);

    // Gymnastic extensions: one leg sweeps up on the kick/arabesque moves and
    // both legs open wide on the straddle.
    const raiseKick = Math.max(0, wLeg);
    const raiseL = side > 0 ? raiseKick : 0;
    const raiseR = side < 0 ? raiseKick : 0;
    const stance = 11 + 10 * wSplit;
    const splitLift = wSplit * 7 * u;
    const kickLiftL = raiseL * 26 * u * (0.85 + 0.15 * Math.sin(phase * 2));
    const kickLiftR = raiseR * 26 * u * (0.85 + 0.15 * Math.sin(phase * 2 + 1));
    const footL: Pt = {
      x: hipX - (stance + raiseL * 15) * u + sway * 2.0 * u,
      y: hipLineY + 38 * u - liftL - kickLiftL - splitLift,
    };
    const footR: Pt = {
      x: hipX + (stance + raiseR * 15) * u + sway * 2.0 * u,
      y: hipLineY + 38 * u - liftR - kickLiftR - splitLift,
    };
    const kneeL = ik2(hipL.x, hipL.y, footL.x, footL.y, thigh, shin, -1);
    const kneeR = ik2(hipR.x, hipR.y, footR.x, footR.y, thigh, shin, 1);

    const shoulder: Pt = {
      x: hipX + Math.sin(lean) * 27 * u - arch * 2.0 * u,
      y: hipY - Math.cos(lean) * 27 * u - arch * 0.9 * u,
    };
    const neckBase: Pt = {
      x: shoulder.x + Math.sin(lean) * 4.6 * u,
      y: shoulder.y - Math.cos(lean) * 4.6 * u,
    };
    const headTilt = lean * 1.6 + double * 0.06;
    // Oversized doll head, deliberately out of proportion with the body.
    const headR = 11.5 * u;
    const head: Pt = {
      x: neckBase.x + Math.sin(headTilt) * (headR + 2.4 * u),
      y: neckBase.y - Math.cos(headTilt) * (headR + 2.4 * u) + Math.sin(phase * 2 + 0.8) * 1.1 * u
        + accent * 0.9 * u,
    };

    const pump = 0.5 + 0.5 * Math.sin(phase * 2);
    const armLift = 3.5 * u * (0.3 + 0.7 * clamp(glow, 0, 1));
    const armSwing = wArm * (0.6 + 0.4 * pump);
    const handL: Pt = {
      x: shoulder.x - (26.5 + 2 * wArm) * u,
      y: shoulder.y + (10 - 9 * armSwing) * u - armLift * 0.4 - accent * 3.5 * u,
    };
    const handR: Pt = {
      x: shoulder.x + (26.5 + 2 * wArm) * u,
      y: shoulder.y + (10 - 9 * wArm * (1.2 - 0.4 * pump)) * u - armLift * 0.4 - accent * 3.5 * u,
    };
    const shL: Pt = { x: shoulder.x - 8.8 * u, y: shoulder.y + 1.4 * u };
    const shR: Pt = { x: shoulder.x + 8.8 * u, y: shoulder.y + 1.4 * u };
    const elbowL = ik2(shL.x, shL.y, handL.x, handL.y, upperArm, foreArm, -1);
    const elbowR = ik2(shR.x, shR.y, handR.x, handR.y, upperArm, foreArm, 1);

    // Small, high, perky breasts: less mass, more lift and more overshoot.
    const chestDrive = clamp(this.chest, 0, 1.6);
    const driveL = clamp(this.breastL, 0, 1.8);
    const driveR = clamp(this.breastR, 0, 1.8);
    const rearW = clamp(this.rearW, 0, 1);
    const frontW = 1 - rearW;

    // Full, high bust: the outline itself swells out to a wide apex, tucks
    // hard underneath, then releases into the waist so the breasts read as
    // volume in the contour line. Exaggerated on purpose. The shelf flattens
    // as she turns around (no bust outline from behind).
    const hipHalf = (9.9 * u * (1 + 0.05 * this.hip + twerk * 0.04)) * (1 + 0.10 * rearW);
    const waistHalf = 2.45 * u;
    const shHalf = 5.9 * u;
    const bustHalf = 13.6 * u * (1 + 0.22 * chestDrive) * (1 - 0.80 * rearW);
    // Perky: carried high on the ribcage, and the whole shelf swings on a
    // lag so it trails the hips instead of moving with them.
    // Each breast rides its OWN spring, so they jiggle out of sync.
    const bustSway = Math.sin(phase * 2 - 0.7) * 1.5 * u * wSway;
    const bustLift = chestDrive * 1.9 * u;
    const bustY = shoulder.y + 8.2 * u - bustLift + Math.sin(phase * 2 - 1.2) * 0.8 * u * wSway;
    const bustY_L = bustY + Math.sin(phase * 2 - 0.5) * 0.9 * u * (0.3 + driveL) + driveL * 1.2 * u - chestDrive * 1.2 * u;
    const bustY_R = bustY + Math.sin(phase * 2 - 1.1) * 0.9 * u * (0.3 + driveR) + driveR * 1.2 * u - chestDrive * 1.2 * u;
    const bustDrop = 6.4 * u * (1 + 0.22 * chestDrive);
    // Round and full: each breast is its own circle merged into the union,
    // so the outline wraps a perfect round form. Radius follows its own
    // spring; both shrink away as she turns around.
    const bustR_L = 6.6 * u * (1 + 0.20 * driveL) * frontW;
    const bustR_R = 6.6 * u * (1 + 0.20 * driveR) * frontW;
    // Round full buttocks: two circles merged into the union, swelling with
    // the twerk as she turns around to show them off.
    const gluteR = (4.2 + 2.8 * rearW) * u * (1 + 0.14 * twerk + 0.05 * this.hip);
    const gluteY = hipY + (7.4 - 1.4 * rearW) * u - twerk * 0.9 * u;
    const gluteSpread = 5.6 * u;
    const waist: Pt = {
      x: (hipX + shoulder.x) * 0.5 + Math.sin(phase + 1.2) * 0.9 * u + arch * 0.8 * u,
      y: (hipY + shoulder.y) * 0.5,
    };
    const hairWhip = this.hair * 10 * u;

    // -- silhouette shapes (one union outline) -------------------------------
    const buildShapes = (c: CanvasRenderingContext2D): Array<() => void> => {
      const shapes: Array<() => void> = [];
      const cap = (a: Pt, b: Pt, w1: number, w2: number): void => {
        shapes.push(() => limbPath(c, a, b, w1, w2));
      };
      const ell = (x: number, y: number, rx: number, ry: number, rot: number): void => {
        shapes.push(() => {
          c.beginPath();
          c.ellipse(x, y, rx, ry, rot, 0, TAU);
        });
      };

      // ONE continuous body path: crotch -> left leg -> torso -> right leg.
      // Because the hip flows straight into the thigh in the same path, there
      // is no union seam and no corner at the leg/hip junction.
      shapes.push(() => {
        const kneeR0 = 3.1 * u;
        const ankleR0 = 1.5 * u;

        c.beginPath();
        c.moveTo(hipX, hipY + 6.0 * u);

        // Left inner thigh, shin, foot, then back up the outside of the leg.
        c.bezierCurveTo(
          hipX - 2.4 * u, hipY + 4.6 * u,
          kneeL.x + kneeR0 + 0.5 * u, kneeL.y - 3 * u,
          kneeL.x + kneeR0, kneeL.y
        );
        c.bezierCurveTo(
          kneeL.x + kneeR0, kneeL.y + 5 * u,
          footL.x + ankleR0, footL.y - 4 * u,
          footL.x + ankleR0, footL.y - 1 * u
        );
        c.quadraticCurveTo(
          footL.x, footL.y + 2.4 * u,
          footL.x - ankleR0, footL.y - 1 * u
        );
        c.bezierCurveTo(
          footL.x - ankleR0, footL.y - 4 * u,
          kneeL.x - kneeR0, kneeL.y + 5 * u,
          kneeL.x - kneeR0, kneeL.y
        );
        c.bezierCurveTo(
          kneeL.x - kneeR0 - 0.4 * u, kneeL.y - 5 * u,
          hipX - hipHalf, hipY + 4.0 * u,
          hipX - hipHalf, hipY - 1.2 * u
        );

        // Left torso: hip -> waist -> underbust tuck -> bust apex ->
        // upper bust -> deep armpit tuck -> shoulder. The tuck-then-flare is
        // what makes the breasts pop in the outline.
        c.bezierCurveTo(
          hipX - hipHalf * 0.98, hipY - 4.6 * u,
          waist.x - waistHalf * 1.95, waist.y + 5.2 * u,
          waist.x - waistHalf * 1.06, waist.y
        );
        c.bezierCurveTo(
          waist.x - waistHalf * 1.02, waist.y - 3.6 * u,
          shoulder.x - bustHalf * 0.62 + bustSway, bustY_L + bustDrop * 0.72,
          shoulder.x - bustHalf * 0.78 + bustSway, bustY_L + bustDrop * 0.42
        );
        c.bezierCurveTo(
          shoulder.x - bustHalf * 1.08 + bustSway, bustY_L + bustDrop * 0.28,
          shoulder.x - bustHalf * 1.06 + bustSway, bustY_L - bustDrop * 0.18,
          shoulder.x - bustHalf + bustSway, bustY_L - bustDrop * 0.28
        );
        c.bezierCurveTo(
          shoulder.x - bustHalf * 0.88 + bustSway, bustY_L - bustDrop * 1.02,
          shoulder.x - shHalf * 1.45, shoulder.y + 4.2 * u,
          shoulder.x - shHalf * 0.94, shoulder.y
        );
        c.quadraticCurveTo(
          shoulder.x, shoulder.y - 3.4 * u,
          shoulder.x + shHalf * 0.94, shoulder.y
        );

        // Right torso mirror: shoulder -> deep armpit tuck -> bust apex ->
        // underbust tuck -> waist -> hip.
        c.bezierCurveTo(
          shoulder.x + shHalf * 1.45, shoulder.y + 4.2 * u,
          shoulder.x + bustHalf * 0.88 + bustSway, bustY_R - bustDrop * 1.02,
          shoulder.x + bustHalf + bustSway, bustY_R - bustDrop * 0.28
        );
        c.bezierCurveTo(
          shoulder.x + bustHalf * 1.06 + bustSway, bustY_R - bustDrop * 0.18,
          shoulder.x + bustHalf * 1.08 + bustSway, bustY_R + bustDrop * 0.28,
          shoulder.x + bustHalf * 0.78 + bustSway, bustY_R + bustDrop * 0.42
        );
        c.bezierCurveTo(
          shoulder.x + bustHalf * 0.62 + bustSway, bustY_R + bustDrop * 0.72,
          waist.x + waistHalf * 1.02, waist.y - 3.6 * u,
          waist.x + waistHalf * 1.06, waist.y
        );
        c.bezierCurveTo(
          waist.x + waistHalf * 1.95, waist.y + 5.2 * u,
          hipX + hipHalf * 0.98, hipY - 4.6 * u,
          hipX + hipHalf, hipY - 1.2 * u
        );

        // Right leg: outer thigh down, foot, back up the inner thigh.
        c.bezierCurveTo(
          hipX + hipHalf, hipY + 4.0 * u,
          kneeR.x + kneeR0 + 0.4 * u, kneeR.y - 5 * u,
          kneeR.x + kneeR0, kneeR.y
        );
        c.bezierCurveTo(
          kneeR.x + kneeR0, kneeR.y + 5 * u,
          footR.x + ankleR0, footR.y - 4 * u,
          footR.x + ankleR0, footR.y - 1 * u
        );
        c.quadraticCurveTo(
          footR.x, footR.y + 2.4 * u,
          footR.x - ankleR0, footR.y - 1 * u
        );
        c.bezierCurveTo(
          footR.x - ankleR0, footR.y - 4 * u,
          kneeR.x - kneeR0, kneeR.y + 5 * u,
          kneeR.x - kneeR0, kneeR.y
        );
        c.bezierCurveTo(
          kneeR.x - kneeR0 - 0.5 * u, kneeR.y - 3 * u,
          hipX + 2.4 * u, hipY + 4.6 * u,
          hipX, hipY + 6.0 * u
        );
        c.closePath();
      });

      // Round full breasts: two circles merged into the union so the outline
      // wraps perfect round forms that jiggle independently. They shrink
      // away as she turns around.
      ell(
        shoulder.x - bustHalf * 0.52 + bustSway,
        bustY_L,
        bustR_L,
        bustR_L,
        0
      );
      ell(
        shoulder.x + bustHalf * 0.52 + bustSway,
        bustY_R,
        bustR_R,
        bustR_R,
        0
      );

      // Round full buttocks: two circles merged into the union, swelling as
      // she turns around to show them off.
      ell(
        hipX - gluteSpread,
        gluteY,
        gluteR,
        gluteR,
        0
      );
      ell(
        hipX + gluteSpread,
        gluteY,
        gluteR,
        gluteR,
        0
      );

      // Neck + arms.
      cap(neckBase, head, 4.6 * u, 4.2 * u);
      cap(shL, elbowL, 4.7 * u, 3.4 * u);
      cap(elbowL, handL, 3.4 * u, 2.4 * u);
      cap(shR, elbowR, 4.7 * u, 3.4 * u);
      cap(elbowR, handR, 3.4 * u, 2.4 * u);
      ell(handL.x, handL.y, 1.7 * u, 1.7 * u, 0);
      ell(handR.x, handR.y, 1.7 * u, 1.7 * u, 0);

      // Head + hair.
      ell(head.x, head.y, headR * 0.95, headR, headTilt);
      shapes.push(() => {
        c.beginPath();
        c.moveTo(head.x - headR * 1.05, head.y - headR * 0.2);
        c.quadraticCurveTo(head.x - headR * 1.34, head.y + 9 * u, head.x - headR * 0.50, head.y + 12 * u);
        c.quadraticCurveTo(head.x, head.y + 13.5 * u, head.x + headR * 0.50, head.y + 12 * u);
        c.quadraticCurveTo(head.x + headR * 1.34, head.y + 9 * u, head.x + headR * 1.05, head.y - headR * 0.2);
        c.quadraticCurveTo(head.x, head.y - headR * 1.5, head.x - headR * 1.05, head.y - headR * 0.2);
        c.closePath();
      });
      shapes.push(() => {
        const tieX = head.x - headR * 0.9;
        const tieY = head.y - headR * 0.5;
        c.beginPath();
        c.moveTo(tieX + 2 * u, tieY - 1 * u);
        c.quadraticCurveTo(
          tieX - 9 * u - hairWhip * 0.4,
          tieY + 11 * u,
          tieX - 2 * u - hairWhip,
          tieY + 30 * u
        );
        c.quadraticCurveTo(
          tieX + 9 * u - hairWhip * 0.2,
          tieY + 15 * u,
          tieX + 5 * u,
          tieY + 1 * u
        );
        c.closePath();
      });

      // Horns (devil only).
      for (const s of isAngel ? [] : [-1, 1]) {
        shapes.push(() => {
          c.beginPath();
          c.moveTo(head.x + s * headR * 0.46, head.y - headR * 0.82);
          c.quadraticCurveTo(
            head.x + s * headR * 0.90, head.y - headR * 1.10,
            head.x + s * headR * 0.80, head.y - headR * 1.78
          );
          c.quadraticCurveTo(
            head.x + s * headR * 0.56, head.y - headR * 1.14,
            head.x + s * headR * 0.18, head.y - headR * 1.06
          );
          c.closePath();
        });
      }
      return shapes;
    };

    // -- hollow outline: tail behind, then dilate the union, punch it out -----
    if (!this.off) {
      this.off = document.createElement("canvas");
      this.offCtx = this.off.getContext("2d");
    }
    const off = this.off;
    const g = this.offCtx;
    if (off && g) {
      if (off.width !== w || off.height !== h) {
        off.width = w;
        off.height = h;
      }
      g.setTransform(1, 0, 0, 1, 0, 0);
      g.clearRect(0, 0, w, h);
      g.save();
      g.translate(hipX, hipY);
      g.rotate(bodyRoll);
      g.translate(-hipX, -hipY);

      // 1a. ANGEL WINGS: behind the shoulders, masked out inside her body.
      if (isAngel) {
        // Broad wing per side: long leading edge, three primaries on the
        // trailing edge, rooted at the shoulder blade so the punch keeps it
        // clear of her body.
        g.strokeStyle = "rgba(165, 236, 255, 0.95)";
        g.lineWidth = 0.55 * u;
        for (const sd of [-1, 1]) {
          const bx = shoulder.x;
          const by = shoulder.y;
          const px = (n: number): number => bx + sd * n * u;
          const py = (n: number): number => by + n * u;
          const grad = g.createLinearGradient(px(9), py(-4), px(33), py(-30));
          grad.addColorStop(0, "rgba(80, 180, 255, 0.28)");
          grad.addColorStop(0.5, "rgba(185, 235, 255, 0.80)");
          grad.addColorStop(1, "rgba(255, 255, 255, 0.96)");
          g.fillStyle = grad;
          g.beginPath();
          g.moveTo(px(9), py(-4));
          g.quadraticCurveTo(px(18), py(-26), px(33), py(-30));
          g.quadraticCurveTo(px(30), py(-16), px(31), py(-10));
          g.quadraticCurveTo(px(24), py(-18), px(23), py(-12));
          g.quadraticCurveTo(px(25), py(-2), px(26), py(2));
          g.quadraticCurveTo(px(19), py(-4), px(17), py(2));
          g.quadraticCurveTo(px(16), py(8), px(15), py(12));
          g.quadraticCurveTo(px(11), py(6), px(9), py(-4));
          g.closePath();
          g.fill();
          g.stroke();
        }
      }

      // 1b. TAIL (devil only): a weighted chain with real follow-through. It
      //     is drawn before the punch so no part of it can show inside her.
      if (!isAngel) {
        const rootX = hipX + 5.0 * u;
        const rootY = hipY - 4.0 * u;
        const links = 8;
        const seg = 1.7 * u;
        // Upward tail: initialized standing straight up behind her, with a
        // strong lift force so it holds vertical instead of draping down.
        // The spade stays locked upright (see tip rotation below).
        if (this.tailChain.length !== links) {
          this.tailChain = [];
          for (let i = 0; i < links; i++) {
            const x = rootX + i * seg * 0.18;
            const y = rootY - i * seg * 0.95;
            this.tailChain.push({ x, y, px: x, py: y });
          }
        }
        const chain = this.tailChain;
        this.tailKick *= 0.94;
        chain[0].x = rootX;
        chain[0].y = rootY;
        chain[0].px = rootX;
        chain[0].py = rootY;

        // Verlet integration: strong upward lift so the tail stands up behind
        // her back, plus a gentle outward push so it clears her silhouette.
        const lift = -0.85 * u;
        const drift = 0.35 * u;
        for (let i = 1; i < links; i++) {
          const node = chain[i];
          const vx = (node.x - node.px) * 0.955;
          const vy = (node.y - node.py) * 0.955;
          node.px = node.x;
          node.py = node.y;
          // A travelling wave down the chain: this is what makes it flop and
          // curl instead of sticking out like a rod.
          const t = i / links;
          // Two overlapping waves at different frequencies plus the beat kick
          // make the whole thing thrash instead of swinging as one piece.
          const wave =
            Math.sin(this.time * 5.2 - i * 0.85) * 0.18 * u * (0.30 + t) +
            Math.sin(this.time * 9.1 - i * 1.6) * 0.07 * u * t;
          const kick = this.tailKick;
          node.x += vx + drift * (1 - 0.25 * t) + wave
            + kick * Math.sin(i * 1.7) * 1.5 * u * t;
          node.y += vy + lift * (1 + 0.25 * t)
            + kick * Math.cos(i * 1.3) * 0.7 * u * t;
        }
        // Reach clamp: the chain can bend and pile up, but never extend past
        // its nominal length, so it stays short and stumpy.
        const maxReach = links * seg * 0.92;
        for (let i = 1; i < links; i++) {
          const dx = chain[i].x - chain[0].x;
          const dy = chain[i].y - chain[0].y;
          const dist = Math.hypot(dx, dy);
          if (dist > maxReach) {
            const k = maxReach / dist;
            chain[i].x = chain[0].x + dx * k;
            chain[i].y = chain[0].y + dy * k;
          }
        }

        // Thickness constraint: a real rope resists folding back through
        // itself. Keeping every other link a minimum distance apart gives the
        // chain volume, so it kinks and coils instead of collapsing flat.
        for (let i = 2; i < links; i++) {
          const a = chain[i - 2];
          const b = chain[i];
          const dx = b.x - a.x;
          const dy = b.y - a.y;
          const dist = Math.hypot(dx, dy) || 1;
          const minSpan = seg * 1.22;
          if (dist < minSpan) {
            const push = ((minSpan - dist) / dist) * 0.5;
            b.x += dx * push;
            b.y += dy * push;
            a.x -= dx * push;
            a.y -= dy * push;
          }
        }

        // Stiffness breathes: firm on the beat, soft between, so the chain
        // alternates between holding a shape and pouring through it.
        const stiff = clamp(
          0.62 + 0.34 * this.tailKick + 0.12 * Math.sin(this.time * 0.85),
          0.30,
          1
        );
        // Girth swells with the pulse and a slow independent swell.
        const girth = 1 + 0.20 * this.tailKick + 0.11 * Math.sin(this.time * 1.6 + 0.6);

        // Bending stiffness: an actual rope resists sharp kinks. Pulling each
        // inner link toward the midpoint of its neighbours gives it a natural
        // curved arc instead of a chain of straight sticks.
        const bend = 0.14 + 0.10 * this.tailKick;
        for (let i = 1; i < links - 1; i++) {
          const midX = (chain[i - 1].x + chain[i + 1].x) * 0.5;
          const midY = (chain[i - 1].y + chain[i + 1].y) * 0.5;
          chain[i].x += (midX - chain[i].x) * bend;
          chain[i].y += (midY - chain[i].y) * bend;
        }

        // Distance constraints, root pinned.
        for (let iter = 0; iter < 3; iter++) {
          for (let i = 1; i < links; i++) {
            const a = chain[i - 1];
            const b = chain[i];
            const dx = b.x - a.x;
            const dy = b.y - a.y;
            const dist = Math.hypot(dx, dy) || 1;
            const push = ((dist - seg) / dist) * stiff;
            if (i === 1) {
              b.x -= dx * push;
              b.y -= dy * push;
            } else {
              a.x += dx * push * 0.5;
              a.y += dy * push * 0.5;
              b.x -= dx * push * 0.5;
              b.y -= dy * push * 0.5;
            }
          }
        }

        // Heavy tapering body with a wet highlight down the middle.
        g.lineCap = "round";
        for (let pass = 0; pass < 2; pass++) {
          for (let i = 1; i < links; i++) {
            const t0 = (i - 1) / links;
            const t1 = i / links;
            const w = (7.2 - 3.4 * t1) * u * girth;
            g.strokeStyle = pass === 0 ? "#ff5a24" : "rgba(255, 210, 170, 0.55)";
            g.lineWidth = pass === 0 ? w : Math.max(0.6, w * 0.32);
            g.beginPath();
            g.moveTo(chain[i - 1].x, chain[i - 1].y);
            g.lineTo(chain[i].x, chain[i].y);
            g.stroke();
            void t0;
          }
          if (pass === 0) {
            // Offset the highlight slightly so it reads as a slick surface.
            for (let i = 1; i < links; i++) {
              chain[i].y -= 0.35 * u;
            }
          } else {
            for (let i = 1; i < links; i++) {
              chain[i].y += 0.35 * u;
            }
          }
        }

        // Devil spade tip, locked upright: the spade itself always points up
        // no matter which way the chain swings.
        const tip = chain[links - 1];
        g.save();
        g.translate(tip.x, tip.y);
        g.rotate(-Math.PI / 2);
        g.beginPath();
        g.moveTo(-0.6 * u, 0);
        g.quadraticCurveTo(-3.4 * u, -5.0 * u, 1.0 * u, -2.9 * u);
        g.quadraticCurveTo(3.2 * u, -2.2 * u, 6.4 * u, 0);
        g.quadraticCurveTo(3.6 * u, 2.4 * u, 1.0 * u, 2.9 * u);
        g.quadraticCurveTo(-3.4 * u, 5.0 * u, -0.6 * u, 0);
        g.closePath();
        g.lineJoin = "round";
        g.lineCap = "round";
        g.fillStyle = "#ff2a12";
        g.strokeStyle = "#ff2a12";
        g.lineWidth = 1.4 * u;
        g.fill();
        g.stroke();
        g.restore();
      }

      // 2. Body union, dilated by stroking every shape.
      const ring = Math.max(1.1, 0.85 * u);
      g.fillStyle = rimColor;
      g.strokeStyle = rimColor;
      g.lineJoin = "round";
      g.lineCap = "round";
      const shapes = buildShapes(g);
      g.lineWidth = ring * 2;
      for (const shape of shapes) {
        shape();
        g.fill();
        g.stroke();
      }

      // 3. Punch the interior out, together with any tail inside her.
      g.globalCompositeOperation = "destination-out";
      for (const shape of shapes) {
        shape();
        g.fill();
      }
      g.globalCompositeOperation = "source-over";
      g.restore();

    }

    // -- behind her: backlight, embers, then a solid black body ---------------
    ctx.save();
    ctx.translate(hipX, hipY);
    ctx.rotate(bodyRoll);
    ctx.translate(-hipX, -hipY);

    // Backlight so the black body reads against the shader.
    const halo = ctx.createRadialGradient(hipX, hipY - 6 * u, 2 * u, hipX, hipY - 6 * u, 46 * u);
    halo.addColorStop(0, `rgba(${backGlow}, ${0.16 + 0.20 * glow})`);
    halo.addColorStop(1, "rgba(0, 0, 0, 0)");
    ctx.fillStyle = halo;
    ctx.beginPath();
    ctx.arc(hipX, hipY - 6 * u, 46 * u, 0, TAU);
    ctx.fill();

    // Ember motes rise behind her, never over the black body.
    for (let k = 0; k < 11; k++) {
      const rise = (this.time * (0.22 + k * 0.02) + k * 0.09) % 1;
      const a = k * 2.4 + Math.sin(this.time * 0.8 + k) * 0.6;
      const rad = (16 + 12 * Math.abs(Math.sin(a))) * u;
      const mx = hipX + Math.cos(a) * rad;
      const my = hipY + 28 * u - rise * 60 * u;
      const tw = 0.4 + 0.6 * Math.pow(Math.abs(Math.sin(this.time * 3.4 + k * 1.7)), 2);
      const size = (0.6 + 1.1 * tw) * u * (0.5 + 0.7 * glow);
      ctx.fillStyle = k % 3 === 0 ? "#ffe9a8" : k % 3 === 1 ? "#ff7a2a" : "#ff2a1a";
      ctx.globalAlpha = (1 - rise) * (0.3 + 0.55 * tw) * clamp(glow, 0, 1);
      ctx.beginPath();
      ctx.arc(mx, my, size, 0, TAU);
      ctx.fill();
    }

    // Internal silhouette: pure black inside the neon edge. Double-filled
    // so the bust shelf reads as solid black with no shader bleed.
    ctx.globalAlpha = 1;
    ctx.fillStyle = "#000000";
    for (const shape of buildShapes(ctx)) {
      shape();
      ctx.fill();
    }
    for (const shape of buildShapes(ctx)) {
      shape();
      ctx.fill();
    }
    ctx.restore();

    // -- neon contour, over the black body -----------------------------------
    if (off && g) {
      ctx.save();
      ctx.globalCompositeOperation = "lighter";
      ctx.filter = `blur(${Math.max(2, 3 * dpr)}px)`;
      ctx.globalAlpha = 0.85;
      ctx.drawImage(off, 0, 0);
      ctx.filter = "none";
      ctx.globalAlpha = 1;
      ctx.drawImage(off, 0, 0);
      ctx.restore();
    }

    // -- creases and face, painted over the black ----------------------------
    ctx.save();
    ctx.translate(hipX, hipY);
    ctx.rotate(bodyRoll);
    ctx.translate(-hipX, -hipY);

    // -- curves and creases in the SAME neon as the outline -------------------
    // Same colour, same width, same glow as the outer ring: no dim hints.
    const innerRing = Math.max(1.1, 0.85 * u);
    ctx.strokeStyle = rimColor;
    ctx.lineWidth = innerRing;
    ctx.lineCap = "round";
    ctx.shadowBlur = 12 * u * (0.35 + 0.65 * glow);
    ctx.shadowColor = rimColor;

    // Collarbones.
    for (const s of [-1, 1]) {
      ctx.beginPath();
      ctx.arc(
        shoulder.x + s * 4.6 * u,
        shoulder.y + 2.4 * u,
        3.8 * u,
        Math.PI * 1.10,
        Math.PI * 1.62
      );
      ctx.stroke();
    }


    // Navel.
    ctx.beginPath();
    ctx.arc(hipX, waist.y + 6.0 * u, 0.85 * u, 0, TAU);
    ctx.stroke();
    // -- body lines -----------------------------------------------------------
    // Cleavage: a soft seam down the middle of the bust, riding the sway.
    // Front view only: it fades out as she turns around.
    ctx.globalAlpha = frontW;
    ctx.beginPath();
    ctx.moveTo(shoulder.x, bustY - bustDrop * 1.04);
    ctx.quadraticCurveTo(
      shoulder.x + bustSway * 0.6 + Math.sin(phase * 2) * 0.4 * u,
      bustY + bustDrop * 0.10,
      shoulder.x,
      bustY + bustDrop * 0.84
    );
    ctx.stroke();
    ctx.globalAlpha = 1;

    // Groin crease: front view only, fades as she turns around.
    ctx.globalAlpha = frontW;
    for (const sd of [-1, 1]) {
      ctx.beginPath();
      ctx.moveTo(hipX + sd * hipHalf * 0.82, hipY - 4.8 * u);
      ctx.quadraticCurveTo(
        hipX + sd * hipHalf * 0.44,
        hipY - 0.2 * u,
        hipX + sd * 1.7 * u,
        hipY + 4.4 * u
      );
      ctx.stroke();
    }
    ctx.globalAlpha = 1;

    // Bare back: spine hollow + shoulder blades, fading in as she turns.
    ctx.globalAlpha = rearW;
    ctx.beginPath();
    ctx.moveTo(hipX, hipY - 2.4 * u);
    ctx.bezierCurveTo(
      hipX - arch * 1.4 * u, hipY - 8 * u,
      waist.x - arch * 2.2 * u, waist.y + 2 * u,
      neckBase.x, neckBase.y + 1.2 * u
    );
    ctx.stroke();
    for (const s of [-1, 1]) {
      ctx.beginPath();
      ctx.arc(
        shoulder.x + s * 3.6 * u,
        shoulder.y + 3.0 * u,
        3.6 * u,
        Math.PI * 0.92,
        Math.PI * 1.5
      );
      ctx.stroke();
    }
    // Under-glute folds: the curves that read as bare buttocks, strongest
    // from behind.
    ctx.globalAlpha = 0.35 + 0.65 * rearW;
    for (const s of [-1, 1]) {
      ctx.beginPath();
      ctx.arc(
        hipX + s * gluteSpread,
        gluteY + gluteR * 0.34,
        gluteR * 0.82,
        Math.PI * 0.16,
        Math.PI * 0.80
      );
      ctx.stroke();
    }
    ctx.globalAlpha = 1;

    // -- mini string bikini ---------------------------------------------------
    const stringColor = isAngel ? "rgba(236, 252, 255, 0.96)" : "rgba(255, 214, 122, 0.96)";
    ctx.save();
    ctx.strokeStyle = stringColor;
    ctx.fillStyle = stringColor;
    ctx.lineWidth = 0.5 * u;
    ctx.lineCap = "round";
    ctx.shadowBlur = 9 * u * (0.3 + 0.5 * glow);
    ctx.shadowColor = stringColor;

    // Tiny triangle cups + halter strings, one per breast, no bridge line
    // between them. Front view only: they fade out as she turns around.
    const topAlpha = frontW;
    for (const sd of [-1, 1]) {
      const sideY = sd < 0 ? bustY_L : bustY_R;
      const cx = shoulder.x + sd * bustHalf * 0.46 + bustSway;
      const cy = sideY + bustDrop * 0.16;
      const halfW = bustHalf * 0.21;
      ctx.beginPath();
      ctx.moveTo(cx - halfW, cy - bustDrop * 0.20);
      ctx.lineTo(cx + halfW, cy - bustDrop * 0.20);
      ctx.quadraticCurveTo(cx, cy + bustDrop * 0.26, cx - halfW, cy - bustDrop * 0.20);
      ctx.closePath();
      ctx.globalAlpha = 0.34 * topAlpha;
      ctx.fill();
      ctx.globalAlpha = topAlpha;
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(cx + sd * halfW * 0.2, cy - bustDrop * 0.20);
      ctx.quadraticCurveTo(
        neckBase.x + sd * 1.7 * u,
        neckBase.y + 0.5 * u,
        neckBase.x,
        neckBase.y - 0.6 * u
      );
      ctx.stroke();
    }
    ctx.globalAlpha = 1;

    // Slingshot bottoms + hip strings.
    ctx.beginPath();
    ctx.moveTo(hipX - hipHalf * 0.30, hipY - 1.2 * u);
    ctx.lineTo(hipX, hipY + 4.4 * u);
    ctx.lineTo(hipX + hipHalf * 0.30, hipY - 1.2 * u);
    ctx.closePath();
    ctx.globalAlpha = 0.30;
    ctx.fill();
    ctx.globalAlpha = 1;
    ctx.stroke();
    for (const sd of [-1, 1]) {
      ctx.beginPath();
      ctx.moveTo(hipX + sd * hipHalf * 0.30, hipY - 1.2 * u);
      ctx.quadraticCurveTo(
        hipX + sd * hipHalf * 0.94,
        hipY - 6.4 * u,
        hipX + sd * hipHalf * 0.52,
        waist.y + 1.2 * u
      );
      ctx.stroke();
    }
    ctx.restore();

    // Knee creases only: no seams running up the thighs.
    for (const knee of [kneeL, kneeR]) {
      ctx.beginPath();
      ctx.arc(knee.x, knee.y, 2.1 * u, Math.PI * 0.15, Math.PI * 0.85);
      ctx.stroke();
    }

    // -- halo (angel only) ---------------------------------------------------
    if (isAngel) {
      ctx.save();
      ctx.strokeStyle = "#dff4ff";
      ctx.lineWidth = 1.5 * u;
      ctx.shadowBlur = 20 * u * (0.4 + 0.6 * glow);
      ctx.shadowColor = "#7fe0ff";
      ctx.beginPath();
      ctx.ellipse(
        head.x,
        head.y - headR * 1.52,
        headR * 0.64,
        headR * 0.20,
        headTilt * 0.4,
        0,
        TAU
      );
      ctx.stroke();
      ctx.restore();
    }

    // -- her face: the creature's own eyes and mouth, blown up ---------------
    // Front view only: it fades as she turns her back to the viewer.
    if (this.faceCanvas && frontW > 0.02) {
      const src = this.faceCanvas;
      const a = this.faceAnchor;
      const fx = a.x * src.width;
      const fy = a.y * src.height;
      // Measured on the live buffer: face spans ~104*scale wide and sits
      // ~10*scale above its anchor. Scale it to the oversized head.
      const faceW = 104 * (a.scale || 1);
      const k = (1.78 * headR) / Math.max(1, faceW);
      const faceCentreLift = 10 * (a.scale || 1) * k;
      ctx.save();
      ctx.translate(head.x, head.y + faceCentreLift - 0.6 * u);
      ctx.rotate(headTilt * 0.5);
      ctx.scale(k, k);
      ctx.globalCompositeOperation = "lighter";
      ctx.globalAlpha = frontW;
      ctx.drawImage(src, -fx, -fy);
      ctx.restore();
    }

    ctx.restore();
  }
}
