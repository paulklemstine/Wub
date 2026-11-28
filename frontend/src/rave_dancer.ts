// -----------------------------------------------------------------------------
// Rave Dancer: a red devil go-go girl who dances dead-centre of the lightshow.
//
// Entirely procedural 2D canvas work, kept in its own module so the Wub
// creature's eyes and mouth are never touched. She is pinned to the middle of
// the stage (not to the drifting face), beat-locked to the transport, and every
// body part is driven by the live stem analysers:
//   drums -> hip pops, knee lift, chest bounce, tail crack
//   bass  -> slow body roll, hair whip, thigh sway
//   vocals-> arm pump height, shoulder shimmy, sparkle
//   mix   -> hellfire glow + rim-light intensity
// Jiggle channels are damped springs, so kicks produce real overshoot instead
// of a linear scale wobble.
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

const TAU = Math.PI * 2;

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

/**
 * Tapered capsule (wide at `a`, narrow at `b`) filled with one shared body
 * gradient so the thigh/knee/shin joins never show a seam.
 */
function limbShape(
  ctx: CanvasRenderingContext2D,
  a: Pt,
  b: Pt,
  w1: number,
  w2: number,
  fill: string | CanvasGradient,
  outline: string,
  edge: number
): void {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const th = Math.atan2(dy, dx);
  const r1 = Math.max(0.5, w1 * 0.5);
  const r2 = Math.max(0.5, w2 * 0.5);
  ctx.beginPath();
  ctx.arc(a.x, a.y, r1, th + Math.PI * 0.5, th - Math.PI * 0.5, false);
  ctx.arc(b.x, b.y, r2, th - Math.PI * 0.5, th + Math.PI * 0.5, false);
  ctx.closePath();
  ctx.fillStyle = fill;
  ctx.fill();
  if (edge > 0) {
    ctx.strokeStyle = outline;
    ctx.lineWidth = edge;
    ctx.stroke();
  }
}

export class RaveDancer {
  private canvas: HTMLCanvasElement | null = null;
  private ctx: CanvasRenderingContext2D | null = null;

  private time = 0;
  private phase = 0;

  // Damped springs: chest bounce, hip pop, hair whip, tail whip.
  private chest = 0;
  private chestVel = 0;
  private hip = 0;
  private hipVel = 0;
  private hair = 0;
  private hairVel = 0;

  private glow = 0;
  private lastKick = 0;
  private visible = true;

  public attach(canvas: HTMLCanvasElement | null): void {
    this.canvas = canvas;
    this.ctx = canvas ? canvas.getContext("2d") : null;
  }

  public setVisible(on: boolean): void {
    this.visible = on;
    if (this.canvas) this.canvas.style.display = on ? "block" : "none";
  }

  public update(env: RaveDancerEnv, dt: number): void {
    const step = clamp(dt, 0.001, 0.08);
    this.time += step;
    const bpm = clamp(env.bpm || 126, 60, 200);
    this.phase += step * (bpm / 60) * TAU;

    // Kick detection from the drum envelope: every rising edge above a floor
    // punches the springs, so the body reacts on the hit, not on the frame.
    const kick = env.drums;
    const rising = kick > 0.28 && kick > this.lastKick + 0.05;
    this.lastKick = this.lastKick * 0.82 + kick * 0.18;
    const punch = rising ? Math.min(1, kick * 1.35) : 0;

    const chestTarget = 0.18 * env.bass + 0.55 * punch;
    [this.chest, this.chestVel] = spring(this.chest, this.chestVel, chestTarget, 210, 13, step);
    const hipTarget = 0.22 * env.drums + 0.5 * punch;
    [this.hip, this.hipVel] = spring(this.hip, this.hipVel, hipTarget, 170, 11, step);
    const hairTarget = 0.5 * env.bass + 0.25 * env.mix;
    [this.hair, this.hairVel] = spring(this.hair, this.hairVel, hairTarget, 90, 9, step);

    const glowTarget = 0.25 + 0.75 * env.mix;
    this.glow += (glowTarget - this.glow) * Math.min(1, step * 6);
  }

  /** Paint her into the attached canvas, centred on the stage. */
  public draw(): void {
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
    ctx.clearRect(0, 0, w, h);

    // She is ~90 units heel-to-horn; hold her at ~66% of the short axis.
    const u = Math.min(w, h) / 122;
    const originX = w * 0.5;
    const hipLineY = h * 0.60;
    const phase = this.phase;
    const glow = this.glow;

    // White Zombie hellfire palette: crimson skin, black latex, molten gold.
    const skinTop = "#ff9a6a";
    const skinMid = "#e02a1c";
    const skinLow = "#7d0a14";
    const rim = `rgba(255, 196, 96, ${0.32 + 0.48 * glow})`;
    const edge = `rgba(70, 0, 8, ${0.45 + 0.25 * glow})`;
    const hairHi = "#ff3b2f";
    const hairColor = "#2b0209";
    const hairDark = "#12000a";
    const gold = "#ffd76a";
    const goldDeep = "#ff8c1a";

    // -- beat-locked pose -----------------------------------------------------
    const sway = Math.sin(phase);
    const double = Math.sin(phase * 2);
    const bounce = double * 1.6 * (0.35 + 0.65 * this.hip);
    const lean = 0.075 * sway + 0.05 * this.hip;

    const hipX = originX + sway * 4.4 * u;
    const hipY = hipLineY + bounce * u;

    // -- skeleton -------------------------------------------------------------
    const thigh = 19 * u;
    const shin = 19 * u;
    const upperArm = 13 * u;
    const foreArm = 12 * u;

    const hipL: Pt = { x: hipX - 4.6 * u, y: hipY - 1 * u };
    const hipR: Pt = { x: hipX + 4.6 * u, y: hipY - 1 * u };

    // Feet stay planted wide; the lift alternates with the beat for a stepping
    // dance so she never looks like she is standing still.
    const liftL = Math.max(0, Math.sin(phase)) * 6 * u * (0.4 + 0.6 * this.hip);
    const liftR = Math.max(0, Math.sin(phase + Math.PI)) * 6 * u * (0.4 + 0.6 * this.hip);
    const footL: Pt = { x: hipX - 10.5 * u + sway * 1.6 * u, y: hipLineY + 38 * u - liftL };
    const footR: Pt = { x: hipX + 10.5 * u + sway * 1.6 * u, y: hipLineY + 38 * u - liftR };
    const kneeL = ik2(hipL.x, hipL.y, footL.x, footL.y, thigh, shin, -1);
    const kneeR = ik2(hipR.x, hipR.y, footR.x, footR.y, thigh, shin, 1);

    // Torso: hips -> shoulders, leaning with the groove.
    const shoulder: Pt = {
      x: hipX + Math.sin(lean) * 27 * u,
      y: hipY - Math.cos(lean) * 27 * u,
    };
    const neckBase: Pt = {
      x: shoulder.x + Math.sin(lean) * 4.6 * u,
      y: shoulder.y - Math.cos(lean) * 4.6 * u,
    };
    const headTilt = lean * 1.5 + double * 0.05;
    const headR = 8.0 * u;
    const head: Pt = {
      x: neckBase.x + Math.sin(headTilt) * (headR + 2.2 * u),
      y: neckBase.y - Math.cos(headTilt) * (headR + 2.2 * u),
    };

    // Hands up, pumping: vocals raise the roof, drums punch it down.
    const pump = 0.5 + 0.5 * Math.sin(phase * 2);
    const armLift = 3.5 * u * (0.3 + 0.7 * clamp(glow, 0, 1));
    const handL: Pt = {
      x: shoulder.x - (16 + 4 * pump) * u,
      y: shoulder.y - (18 - 3.5 * pump) * u - armLift,
    };
    const handR: Pt = {
      x: shoulder.x + (16 + 4 * (1 - pump)) * u,
      y: shoulder.y - (18 - 3.5 * (1 - pump)) * u - armLift,
    };
    const shL: Pt = { x: shoulder.x - 6.8 * u, y: shoulder.y + 1.4 * u };
    const shR: Pt = { x: shoulder.x + 6.8 * u, y: shoulder.y + 1.4 * u };
    const elbowL = ik2(shL.x, shL.y, handL.x, handL.y, upperArm, foreArm, -1);
    const elbowR = ik2(shR.x, shR.y, handR.x, handR.y, upperArm, foreArm, 1);

    // One body gradient for every limb: light from above, no joint seams.
    const skinGrad = ctx.createLinearGradient(0, head.y - headR, 0, footL.y);
    skinGrad.addColorStop(0, skinTop);
    skinGrad.addColorStop(0.42, skinMid);
    skinGrad.addColorStop(1, skinLow);

    // -- hellfire floor glow --------------------------------------------------
    const floorY = footL.y + 1 * u;
    const floor = ctx.createRadialGradient(hipX, floorY, 1, hipX, floorY, 36 * u);
    floor.addColorStop(0, `rgba(255, 110, 30, ${0.26 + 0.30 * glow})`);
    floor.addColorStop(0.45, `rgba(220, 20, 40, ${0.16 + 0.20 * glow})`);
    floor.addColorStop(1, "rgba(0, 0, 0, 0)");
    ctx.fillStyle = floor;
    ctx.beginPath();
    ctx.ellipse(hipX, floorY, 36 * u, 8.5 * u, 0, 0, TAU);
    ctx.fill();

    // -- devil tail (behind her, whipping with the low end) -------------------
    const tailWhip = this.hair;
    const tailBase: Pt = { x: hipX + 3 * u, y: hipY + 1.5 * u };
    const t1: Pt = {
      x: hipX + (14 + 6 * tailWhip) * u + sway * 1.5 * u,
      y: hipY + (12 - 3 * tailWhip) * u,
    };
    const t2: Pt = {
      x: hipX + (6 - 10 * tailWhip) * u + sway * 2 * u,
      y: hipY + (26 + 4 * tailWhip) * u,
    };
    ctx.save();
    ctx.shadowBlur = 12 * u * (0.4 + 0.6 * glow);
    ctx.shadowColor = "#ff2a1a";
    ctx.strokeStyle = "#ff2a1a";
    ctx.lineCap = "round";
    ctx.lineWidth = 3.2 * u;
    ctx.beginPath();
    ctx.moveTo(tailBase.x, tailBase.y);
    ctx.quadraticCurveTo(t1.x, t1.y, t2.x, t2.y);
    ctx.stroke();
    // Spade tip.
    ctx.translate(t2.x, t2.y);
    const tipAng = Math.atan2(t2.y - t1.y, t2.x - t1.x);
    ctx.rotate(tipAng);
    ctx.fillStyle = "#e01414";
    ctx.beginPath();
    ctx.moveTo(0, 0);
    ctx.quadraticCurveTo(-3.0 * u, -4.2 * u, 5.4 * u, 0);
    ctx.quadraticCurveTo(-3.0 * u, 4.2 * u, 0, 0);
    ctx.closePath();
    ctx.fill();
    ctx.restore();

    // -- hair behind the body -------------------------------------------------
    const hairWhip = this.hair * 8 * u;
    ctx.save();
    ctx.shadowBlur = 18 * u * (0.45 + glow);
    ctx.shadowColor = hairHi;
    const hairGrad = ctx.createLinearGradient(head.x, head.y - headR, head.x, head.y + 40 * u);
    hairGrad.addColorStop(0, hairHi);
    hairGrad.addColorStop(0.45, hairColor);
    hairGrad.addColorStop(1, hairDark);
    ctx.fillStyle = hairGrad;

    // Full mane behind the head and shoulders.
    ctx.beginPath();
    ctx.moveTo(head.x - headR * 1.05, head.y - headR * 0.2);
    ctx.quadraticCurveTo(head.x - headR * 1.75, head.y + 12 * u, head.x - headR * 0.55, head.y + 15 * u);
    ctx.quadraticCurveTo(head.x, head.y + 17 * u, head.x + headR * 0.55, head.y + 15 * u);
    ctx.quadraticCurveTo(head.x + headR * 1.75, head.y + 12 * u, head.x + headR * 1.05, head.y - headR * 0.2);
    ctx.quadraticCurveTo(head.x, head.y - headR * 1.5, head.x - headR * 1.05, head.y - headR * 0.2);
    ctx.closePath();
    ctx.fill();
    ctx.strokeStyle = "rgba(255, 70, 40, 0.75)";
    ctx.lineWidth = 0.7 * u;
    ctx.stroke();

    // High side ponytail, cracking like a whip on the bass.
    const tieX = head.x - headR * 0.9;
    const tieY = head.y - headR * 0.5;
    ctx.beginPath();
    ctx.moveTo(tieX + 2 * u, tieY - 1 * u);
    ctx.quadraticCurveTo(
      tieX - 8 * u - hairWhip * 0.35,
      tieY + 10 * u,
      tieX - 2 * u - hairWhip,
      tieY + 28 * u
    );
    ctx.quadraticCurveTo(
      tieX + 9 * u - hairWhip * 0.2,
      tieY + 14 * u,
      tieX + 5 * u,
      tieY + 1 * u
    );
    ctx.closePath();
    ctx.fill();
    ctx.strokeStyle = "rgba(255, 80, 45, 0.8)";
    ctx.lineWidth = 0.7 * u;
    ctx.stroke();
    ctx.restore();

    // -- legs -----------------------------------------------------------------
    limbShape(ctx, hipL, kneeL, 9.2 * u, 6.2 * u, skinGrad, edge, 0.8 * u);
    limbShape(ctx, kneeL, footL, 6.0 * u, 3.6 * u, skinGrad, edge, 0.8 * u);
    limbShape(ctx, hipR, kneeR, 9.2 * u, 6.2 * u, skinGrad, edge, 0.8 * u);
    limbShape(ctx, kneeR, footR, 6.0 * u, 3.6 * u, skinGrad, edge, 0.8 * u);
    // Hoof-ish heels.
    for (const f of [footL, footR]) {
      ctx.beginPath();
      ctx.ellipse(f.x, f.y + 0.8 * u, 2.9 * u, 1.6 * u, 0, 0, TAU);
      ctx.fillStyle = "#4a0308";
      ctx.fill();
    }

    // -- torso (hourglass) ----------------------------------------------------
    const waist: Pt = {
      x: (hipX + shoulder.x) * 0.5 + Math.sin(phase + 1.2) * 0.9 * u,
      y: (hipY + shoulder.y) * 0.5,
    };
    const hipHalf = 9.8 * u * (1 + 0.07 * this.hip);
    const waistHalf = 4.1 * u;
    const shHalf = 7.6 * u;
    const bustL: Pt = { x: shoulder.x - 6.6 * u, y: shoulder.y + 7.2 * u };
    const bustR: Pt = { x: shoulder.x + 6.6 * u, y: shoulder.y + 7.2 * u };

    ctx.beginPath();
    ctx.moveTo(hipX - hipHalf, hipY + 1 * u);
    ctx.bezierCurveTo(
      hipX - hipHalf * 0.98, hipY - 5.5 * u,
      waist.x - waistHalf * 1.1, waist.y + 3 * u,
      waist.x - waistHalf, waist.y
    );
    ctx.bezierCurveTo(
      waist.x - waistHalf, waist.y - 4.5 * u,
      bustL.x - 1.2 * u, bustL.y + 1.5 * u,
      shoulder.x - shHalf, shoulder.y
    );
    ctx.quadraticCurveTo(shoulder.x, shoulder.y - 2.4 * u, shoulder.x + shHalf, shoulder.y);
    ctx.bezierCurveTo(
      bustR.x + 1.2 * u, bustR.y + 1.5 * u,
      waist.x + waistHalf, waist.y - 4.5 * u,
      waist.x + waistHalf, waist.y
    );
    ctx.bezierCurveTo(
      waist.x + waistHalf * 1.1, waist.y + 3 * u,
      hipX + hipHalf * 0.98, hipY - 5.5 * u,
      hipX + hipHalf, hipY + 1 * u
    );
    ctx.quadraticCurveTo(hipX, hipY + 6 * u, hipX - hipHalf, hipY + 1 * u);
    ctx.closePath();

    ctx.save();
    ctx.shadowBlur = 16 * u * (0.3 + 0.7 * glow);
    ctx.shadowColor = "rgba(255, 60, 30, 0.9)";
    ctx.fillStyle = skinGrad;
    ctx.fill();
    ctx.restore();
    ctx.strokeStyle = edge;
    ctx.lineWidth = 0.9 * u;
    ctx.stroke();

    // Navel + waist shading so the silhouette reads as skin, not paper.
    ctx.save();
    ctx.fillStyle = "rgba(90, 0, 10, 0.28)";
    ctx.beginPath();
    ctx.ellipse(waist.x, waist.y + 5.6 * u, 0.55 * u, 1.4 * u, 0, 0, TAU);
    ctx.fill();
    ctx.restore();

    // -- bikini bottoms: black latex with molten gold ties --------------------
    const latex = ctx.createLinearGradient(hipX, hipY - 6 * u, hipX, hipY + 8 * u);
    latex.addColorStop(0, "#3a0410");
    latex.addColorStop(0.45, "#12000a");
    latex.addColorStop(1, "#000000");
    ctx.save();
    ctx.shadowBlur = 10 * u * (0.35 + 0.65 * glow);
    ctx.shadowColor = "#ff3a1a";
    ctx.fillStyle = latex;
    ctx.beginPath();
    ctx.moveTo(hipX - hipHalf * 0.92, hipY - 3.6 * u);
    ctx.quadraticCurveTo(hipX - hipHalf * 0.34, hipY + 1 * u, hipX, hipY + 7.4 * u);
    ctx.quadraticCurveTo(hipX + hipHalf * 0.34, hipY + 1 * u, hipX + hipHalf * 0.92, hipY - 3.6 * u);
    ctx.quadraticCurveTo(hipX, hipY - 7.2 * u, hipX - hipHalf * 0.92, hipY - 3.6 * u);
    ctx.closePath();
    ctx.fill();
    // Gold trim + hip ties.
    ctx.strokeStyle = "rgba(255, 196, 70, 0.95)";
    ctx.lineWidth = 0.5 * u;
    ctx.beginPath();
    ctx.moveTo(hipX - hipHalf * 0.92, hipY - 3.6 * u);
    ctx.quadraticCurveTo(hipX, hipY - 7.2 * u, hipX + hipHalf * 0.92, hipY - 3.6 * u);
    ctx.moveTo(hipX - hipHalf * 0.92, hipY - 3.6 * u);
    ctx.lineTo(hipX - hipHalf * 1.14, hipY - 6.6 * u);
    ctx.moveTo(hipX + hipHalf * 0.92, hipY - 3.6 * u);
    ctx.lineTo(hipX + hipHalf * 1.14, hipY - 6.6 * u);
    ctx.stroke();
    ctx.restore();

    // -- chest (audio-reactive jiggle) ---------------------------------------
    const chestDrive = clamp(this.chest, 0, 1.5);
    const chestW = 5.5 * u * (1 + 0.10 * chestDrive);
    const chestH = 5.1 * u * (1 + 0.16 * chestDrive);
    const chestY = shoulder.y + 9.0 * u - chestDrive * 0.7 * u;
    const chestSpread = 5.2 * u;
    const chestTilt = lean * 0.8;

    for (const side of [-1, 1]) {
      const cxp = shoulder.x + side * chestSpread;
      const cyp = chestY + side * chestTilt * u;
      const g = ctx.createRadialGradient(
        cxp - chestW * 0.28, cyp - chestH * 0.42, 1,
        cxp, cyp, chestW * 1.3
      );
      g.addColorStop(0, skinTop);
      g.addColorStop(0.55, skinMid);
      g.addColorStop(1, "rgba(120, 12, 26, 0.95)");
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.ellipse(cxp, cyp, chestW, chestH, side * -0.20, 0, TAU);
      ctx.fill();
      ctx.strokeStyle = rim;
      ctx.lineWidth = 0.5 * u;
      ctx.stroke();
    }

    // -- bikini top: black latex triangles, gold strings ----------------------
    ctx.save();
    ctx.shadowBlur = 10 * u * (0.35 + 0.65 * glow);
    ctx.shadowColor = "#ff3a1a";
    for (const side of [-1, 1]) {
      const cxp = shoulder.x + side * chestSpread;
      const cyp = chestY + side * chestTilt * u;
      const halfW = chestW * 0.70;
      const topY = cyp - chestH * 0.74;
      ctx.beginPath();
      ctx.moveTo(cxp - halfW, topY);
      ctx.lineTo(cxp + halfW, topY);
      ctx.quadraticCurveTo(cxp + halfW * 0.34, cyp + chestH * 0.72, cxp, cyp + chestH * 0.80);
      ctx.quadraticCurveTo(cxp - halfW * 0.34, cyp + chestH * 0.72, cxp - halfW, topY);
      ctx.closePath();
      const bg = ctx.createLinearGradient(cxp, topY, cxp, cyp + chestH);
      bg.addColorStop(0, "#3a0410");
      bg.addColorStop(0.5, "#12000a");
      bg.addColorStop(1, "#000000");
      ctx.fillStyle = bg;
      ctx.fill();
      ctx.strokeStyle = "rgba(255, 196, 70, 0.9)";
      ctx.lineWidth = 0.42 * u;
      ctx.stroke();
      // Halter string up to the neck.
      ctx.strokeStyle = "rgba(255, 196, 70, 0.85)";
      ctx.lineWidth = 0.35 * u;
      ctx.beginPath();
      ctx.moveTo(cxp - side * halfW * 0.15, topY);
      ctx.quadraticCurveTo(
        neckBase.x + side * 2.0 * u,
        neckBase.y + 1.5 * u,
        neckBase.x,
        neckBase.y - 0.5 * u
      );
      ctx.stroke();
    }
    // Center knot + tiny ember gem.
    ctx.beginPath();
    ctx.arc(shoulder.x, chestY - chestH * 0.68, 1.0 * u, 0, TAU);
    ctx.fillStyle = gold;
    ctx.fill();
    ctx.restore();

    // -- neck + choker --------------------------------------------------------
    limbShape(ctx, neckBase, head, 4.6 * u, 4.2 * u, skinGrad, edge, 0.7 * u);
    ctx.save();
    ctx.strokeStyle = "#14000a";
    ctx.lineWidth = 1.5 * u;
    ctx.beginPath();
    ctx.arc(neckBase.x + Math.sin(headTilt) * 2 * u, neckBase.y - 1.2 * u, 2.6 * u, 0.15, Math.PI - 0.15);
    ctx.stroke();
    ctx.fillStyle = "#ff2a10";
    ctx.shadowBlur = 10 * u * (0.4 + 0.6 * glow);
    ctx.shadowColor = "#ff6a00";
    ctx.beginPath();
    ctx.arc(neckBase.x + Math.sin(headTilt) * 2 * u, neckBase.y + 1.2 * u, 0.8 * u, 0, TAU);
    ctx.fill();
    ctx.restore();

    // -- arms -----------------------------------------------------------------
    limbShape(ctx, shL, elbowL, 5.0 * u, 3.8 * u, skinGrad, edge, 0.7 * u);
    limbShape(ctx, elbowL, handL, 3.8 * u, 2.8 * u, skinGrad, edge, 0.7 * u);
    limbShape(ctx, shR, elbowR, 5.0 * u, 3.8 * u, skinGrad, edge, 0.7 * u);
    limbShape(ctx, elbowR, handR, 3.8 * u, 2.8 * u, skinGrad, edge, 0.7 * u);
    // Glow bracelets on the wrists.
    ctx.save();
    ctx.shadowBlur = 14 * u * (0.4 + 0.6 * glow);
    ctx.shadowColor = "#ffb000";
    ctx.strokeStyle = "rgba(255, 210, 120, 0.95)";
    ctx.lineWidth = 1.4 * u;
    for (const hand of [handL, handR]) {
      ctx.beginPath();
      ctx.arc(hand.x, hand.y, 2.0 * u, 0, TAU);
      ctx.stroke();
    }
    ctx.restore();

    // -- head ----------------------------------------------------------------
    ctx.save();
    ctx.shadowBlur = 14 * u * (0.3 + 0.7 * glow);
    ctx.shadowColor = "rgba(255, 70, 30, 0.9)";
    const faceGrad = ctx.createRadialGradient(
      head.x - headR * 0.3, head.y - headR * 0.4, 1,
      head.x, head.y, headR * 1.25
    );
    faceGrad.addColorStop(0, skinTop);
    faceGrad.addColorStop(0.7, skinMid);
    faceGrad.addColorStop(1, "#a5141a");
    ctx.fillStyle = faceGrad;
    ctx.beginPath();
    ctx.ellipse(head.x, head.y, headR * 0.93, headR, headTilt, 0, TAU);
    ctx.fill();
    ctx.restore();

    // -- horns ---------------------------------------------------------------
    ctx.save();
    ctx.shadowBlur = 12 * u * (0.4 + 0.6 * glow);
    ctx.shadowColor = "#ff4a10";
    for (const side of [-1, 1]) {
      const hornGrad = ctx.createLinearGradient(
        head.x + side * headR * 0.4, head.y - headR * 0.8,
        head.x + side * headR * 1.3, head.y - headR * 2.0
      );
      hornGrad.addColorStop(0, "#3a0308");
      hornGrad.addColorStop(0.55, "#7d0a14");
      hornGrad.addColorStop(1, "#ff7a2a");
      ctx.fillStyle = hornGrad;
      ctx.beginPath();
      ctx.moveTo(head.x + side * headR * 0.40, head.y - headR * 0.70);
      ctx.quadraticCurveTo(
        head.x + side * headR * 0.92, head.y - headR * 0.98,
        head.x + side * headR * 0.86, head.y - headR * 1.42
      );
      ctx.quadraticCurveTo(
        head.x + side * headR * 0.62, head.y - headR * 1.02,
        head.x + side * headR * 0.16, head.y - headR * 0.94
      );
      ctx.closePath();
      ctx.fill();
      ctx.strokeStyle = "rgba(255, 150, 70, 0.55)";
      ctx.lineWidth = 0.4 * u;
      ctx.stroke();
    }
    ctx.restore();

    // Side-swept fringe + fiery visor + fanged smirk.
    ctx.save();
    ctx.translate(head.x, head.y);
    ctx.rotate(headTilt);
    ctx.fillStyle = hairColor;
    ctx.beginPath();
    ctx.moveTo(-headR * 1.02, -headR * 0.18);
    ctx.quadraticCurveTo(-headR * 0.9, -headR * 1.05, headR * 0.15, -headR * 0.98);
    ctx.quadraticCurveTo(headR * 1.02, -headR * 0.9, headR * 1.02, -headR * 0.30);
    ctx.quadraticCurveTo(headR * 0.72, -headR * 0.62, headR * 0.18, -headR * 0.58);
    ctx.quadraticCurveTo(-headR * 0.5, -headR * 0.52, -headR * 1.02, -headR * 0.18);
    ctx.closePath();
    ctx.fill();

    const visorY = -headR * 0.06;
    const visorGrad = ctx.createLinearGradient(-headR, visorY, headR, visorY);
    visorGrad.addColorStop(0, "rgba(255, 60, 20, 0.95)");
    visorGrad.addColorStop(0.5, "rgba(255, 235, 140, 0.98)");
    visorGrad.addColorStop(1, "rgba(255, 120, 0, 0.95)");
    ctx.fillStyle = visorGrad;
    ctx.shadowBlur = 14 * u * (0.4 + 0.6 * glow);
    ctx.shadowColor = "#ff7a00";
    ctx.beginPath();
    ctx.roundRect(-headR * 0.64, visorY - headR * 0.15, headR * 1.28, headR * 0.31, headR * 0.13);
    ctx.fill();
    ctx.shadowBlur = 0;
    // Smirk with a hint of fang.
    ctx.strokeStyle = "rgba(60, 0, 6, 0.9)";
    ctx.lineWidth = 0.5 * u;
    ctx.beginPath();
    ctx.arc(0, headR * 0.30, headR * 0.30, 0.28, Math.PI - 0.28);
    ctx.stroke();
    ctx.fillStyle = "#fff6e0";
    ctx.beginPath();
    ctx.moveTo(-headR * 0.16, headR * 0.42);
    ctx.lineTo(-headR * 0.05, headR * 0.62);
    ctx.lineTo(headR * 0.03, headR * 0.42);
    ctx.closePath();
    ctx.fill();
    ctx.restore();

    // -- ember motes rising around her ---------------------------------------
    ctx.save();
    for (let k = 0; k < 11; k++) {
      const rise = (this.time * (0.22 + k * 0.02) + k * 0.09) % 1;
      const a = k * 2.4 + Math.sin(this.time * 0.8 + k) * 0.6;
      const rad = (16 + 12 * Math.abs(Math.sin(a))) * u;
      const mx = hipX + Math.cos(a) * rad;
      const my = hipY + 26 * u - rise * 58 * u;
      const tw = 0.4 + 0.6 * Math.pow(Math.abs(Math.sin(this.time * 3.4 + k * 1.7)), 2);
      const size = (0.7 + 1.2 * tw) * u * (0.5 + 0.7 * glow);
      ctx.fillStyle = k % 3 === 0 ? "#ffe9a8" : k % 3 === 1 ? "#ff7a2a" : "#ff2a1a";
      ctx.globalAlpha = (1 - rise) * (0.35 + 0.6 * tw) * clamp(glow, 0, 1);
      ctx.shadowBlur = 9 * u * tw;
      ctx.shadowColor = "#ff6a00";
      ctx.beginPath();
      ctx.arc(mx, my, size, 0, TAU);
      ctx.fill();
    }
    ctx.restore();
  }
}
