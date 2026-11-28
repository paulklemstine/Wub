// -----------------------------------------------------------------------------
// Rave Dancer: a red-devil silhouette go-go girl pinned to the centre of the
// lightshow, in the high-contrast White Zombie poster idiom: near-black body,
// burning rim light, halftone grain, blood-red latex.
//
// Her head wears the Wub creature's OWN animated eyes and mouth. Nothing in
// tamagotchi.ts is redrawn or forked: this module composites the live face
// buffer, aligned by the anchor the avatar reports each frame, so the waveform
// eyes and the lip-sync mouth are literally the same pixels.
//
// Everything is beat-locked to the transport and driven by the stem analysers:
//   drums -> hip pops, knee lift, chest bounce, tail crack
//   bass  -> slow body roll, hair whip, thigh sway
//   vocals-> arm pump height, shoulder shimmy
//   mix   -> rim-light and backlight intensity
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

export interface FaceAnchor {
  x: number;
  y: number;
  scale: number;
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

/** Tapered capsule (wide at `a`, narrow at `b`) filled with one shared body
 *  gradient so thigh/knee/shin joins never show a seam. */
function limbPath(
  ctx: CanvasRenderingContext2D,
  a: Pt,
  b: Pt,
  w1: number,
  w2: number
): void {
  const th = Math.atan2(b.y - a.y, b.x - a.x);
  const r1 = Math.max(0.5, w1 * 0.5);
  const r2 = Math.max(0.5, w2 * 0.5);
  ctx.beginPath();
  ctx.arc(a.x, a.y, r1, th + Math.PI * 0.5, th - Math.PI * 0.5, false);
  ctx.arc(b.x, b.y, r2, th - Math.PI * 0.5, th + Math.PI * 0.5, false);
  ctx.closePath();
}

export class RaveDancer {
  private canvas: HTMLCanvasElement | null = null;
  private ctx: CanvasRenderingContext2D | null = null;

  // The live Wub face buffer + where the eyes/mouth sit inside it.
  private faceCanvas: HTMLCanvasElement | null = null;
  private faceAnchor: FaceAnchor = { x: 0.5, y: 0.5, scale: 1 };

  private time = 0;
  private phase = 0;

  // Damped springs: chest bounce, hip pop, hair/tail whip.
  private chest = 0;
  private chestVel = 0;
  private hip = 0;
  private hipVel = 0;
  private hair = 0;
  private hairVel = 0;

  private glow = 0;
  private lastKick = 0;
  private visible = true;
  private dotPattern: CanvasPattern | null = null;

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
    this.time += step;
    const bpm = clamp(env.bpm || 126, 60, 200);
    this.phase += step * (bpm / 60) * TAU;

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

  private pattern(ctx: CanvasRenderingContext2D): CanvasPattern | null {
    if (this.dotPattern) return this.dotPattern;
    const tile = document.createElement("canvas");
    tile.width = 6;
    tile.height = 6;
    const tctx = tile.getContext("2d");
    if (!tctx) return null;
    tctx.fillStyle = "rgba(0, 0, 0, 0.55)";
    tctx.beginPath();
    tctx.arc(2.5, 2.5, 1.0, 0, TAU);
    tctx.fill();
    this.dotPattern = ctx.createPattern(tile, "repeat");
    return this.dotPattern;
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

    const u = Math.min(w, h) / 122;
    const originX = w * 0.5;
    const hipLineY = h * 0.60;
    const phase = this.phase;
    const glow = this.glow;

    // White Zombie print palette: ink-black body, burning rim, blood latex.
    const inkTop = "#2a0208";
    const inkMid = "#12000a";
    const inkLow = "#000000";
    const rim = `rgba(255, 96, 40, ${0.45 + 0.5 * glow})`;
    const rimHot = `rgba(255, 176, 90, ${0.35 + 0.5 * glow})`;
    const blood = "#d81226";
    const bloodDeep = "#6b020c";
    const gold = "#ffcf5c";

    // -- pose ----------------------------------------------------------------
    const sway = Math.sin(phase);
    const double = Math.sin(phase * 2);
    const bounce = double * 2.0 * (0.35 + 0.65 * this.hip);
    const lean = 0.115 * sway + 0.07 * this.hip;
    const bodyRoll = 0.115 * Math.sin(phase * 0.5) + 0.05 * this.hip;

    const hipX = originX + sway * 6.5 * u;
    const hipY = hipLineY + bounce * u;

    const thigh = 19 * u;
    const shin = 19 * u;
    const upperArm = 13 * u;
    const foreArm = 12 * u;

    const hipL: Pt = { x: hipX - 4.8 * u, y: hipY - 1 * u };
    const hipR: Pt = { x: hipX + 4.8 * u, y: hipY - 1 * u };

    const liftL = Math.max(0, Math.sin(phase)) * 7.5 * u * (0.4 + 0.6 * this.hip);
    const liftR = Math.max(0, Math.sin(phase + Math.PI)) * 7.5 * u * (0.4 + 0.6 * this.hip);
    const footL: Pt = { x: hipX - 11 * u + sway * 2.0 * u, y: hipLineY + 38 * u - liftL };
    const footR: Pt = { x: hipX + 11 * u + sway * 2.0 * u, y: hipLineY + 38 * u - liftR };
    const kneeL = ik2(hipL.x, hipL.y, footL.x, footL.y, thigh, shin, -1);
    const kneeR = ik2(hipR.x, hipR.y, footR.x, footR.y, thigh, shin, 1);

    const shoulder: Pt = {
      x: hipX + Math.sin(lean) * 27 * u,
      y: hipY - Math.cos(lean) * 27 * u,
    };
    const neckBase: Pt = {
      x: shoulder.x + Math.sin(lean) * 4.6 * u,
      y: shoulder.y - Math.cos(lean) * 4.6 * u,
    };
    const headTilt = lean * 1.6 + double * 0.06;
    const headR = 8.0 * u;
    const head: Pt = {
      x: neckBase.x + Math.sin(headTilt) * (headR + 2.2 * u),
      y: neckBase.y - Math.cos(headTilt) * (headR + 2.2 * u) + Math.sin(phase * 2 + 0.8) * 1.1 * u,
    };

    const pump = 0.5 + 0.5 * Math.sin(phase * 2);
    const armLift = 3.5 * u * (0.3 + 0.7 * clamp(glow, 0, 1));
    const handL: Pt = {
      x: shoulder.x - (15 + 6 * pump) * u,
      y: shoulder.y - (19 - 6 * pump) * u - armLift,
    };
    const handR: Pt = {
      x: shoulder.x + (15 + 6 * (1 - pump)) * u,
      y: shoulder.y - (19 - 6 * (1 - pump)) * u - armLift,
    };
    const shL: Pt = { x: shoulder.x - 6.8 * u, y: shoulder.y + 1.4 * u };
    const shR: Pt = { x: shoulder.x + 6.8 * u, y: shoulder.y + 1.4 * u };
    const elbowL = ik2(shL.x, shL.y, handL.x, handL.y, upperArm, foreArm, -1);
    const elbowR = ik2(shR.x, shR.y, handR.x, handR.y, upperArm, foreArm, 1);

    // -- backlight halo (stays level; drawn before the roll) ------------------
    const halo = ctx.createRadialGradient(hipX, hipY - 4 * u, 4 * u, hipX, hipY - 4 * u, 48 * u);
    halo.addColorStop(0, `rgba(255, 40, 20, ${0.30 + 0.30 * glow})`);
    halo.addColorStop(0.45, `rgba(150, 8, 20, ${0.16 + 0.18 * glow})`);
    halo.addColorStop(1, "rgba(0, 0, 0, 0)");
    ctx.fillStyle = halo;
    ctx.beginPath();
    ctx.arc(hipX, hipY - 4 * u, 48 * u, 0, TAU);
    ctx.fill();

    // -- whole-body roll ------------------------------------------------------
    ctx.save();
    ctx.translate(hipX, hipY);
    ctx.rotate(bodyRoll);
    ctx.translate(-hipX, -hipY);

    const inkGrad = ctx.createLinearGradient(0, head.y - headR * 2, 0, footL.y);
    inkGrad.addColorStop(0, inkTop);
    inkGrad.addColorStop(0.4, inkMid);
    inkGrad.addColorStop(1, inkLow);

    const dots = this.pattern(ctx);
    const paint = (path: () => void, lw: number): void => {
      path();
      ctx.fillStyle = inkGrad;
      ctx.fill();
      if (dots) {
        ctx.save();
        ctx.globalAlpha = 0.18;
        ctx.fillStyle = dots;
        path();
        ctx.fill();
        ctx.restore();
      }
      ctx.strokeStyle = rim;
      ctx.lineWidth = lw;
      ctx.shadowBlur = 12 * u * (0.35 + 0.65 * glow);
      ctx.shadowColor = "#ff3a10";
      ctx.stroke();
      ctx.shadowBlur = 0;
    };

    // -- devil tail -----------------------------------------------------------
    const tailWhip = this.hair;
    const tailBase: Pt = { x: hipX + 3 * u, y: hipY + 1.5 * u };
    const t1: Pt = {
      x: hipX + (15 + 7 * tailWhip) * u + sway * 2 * u,
      y: hipY + (12 - 4 * tailWhip) * u,
    };
    const t2: Pt = {
      x: hipX + (5 - 12 * tailWhip) * u + sway * 3 * u,
      y: hipY + (27 + 5 * tailWhip) * u,
    };
    ctx.save();
    ctx.shadowBlur = 14 * u * (0.4 + 0.6 * glow);
    ctx.shadowColor = "#ff2a10";
    ctx.strokeStyle = blood;
    ctx.lineCap = "round";
    ctx.lineWidth = 3.0 * u;
    ctx.beginPath();
    ctx.moveTo(tailBase.x, tailBase.y);
    ctx.quadraticCurveTo(t1.x, t1.y, t2.x, t2.y);
    ctx.stroke();
    ctx.translate(t2.x, t2.y);
    ctx.rotate(Math.atan2(t2.y - t1.y, t2.x - t1.x));
    ctx.fillStyle = "#ff1a10";
    ctx.beginPath();
    ctx.moveTo(0, 0);
    ctx.quadraticCurveTo(-3.2 * u, -4.4 * u, 6.0 * u, 0);
    ctx.quadraticCurveTo(-3.2 * u, 4.4 * u, 0, 0);
    ctx.closePath();
    ctx.fill();
    ctx.restore();

    // -- hair (ink silhouette, rim lit) --------------------------------------
    const hairWhip = this.hair * 10 * u;
    ctx.save();
    ctx.fillStyle = "#06000a";
    ctx.strokeStyle = rim;
    ctx.lineWidth = 0.8 * u;
    ctx.shadowBlur = 14 * u * (0.3 + 0.7 * glow);
    ctx.shadowColor = "#ff2f18";

    ctx.beginPath();
    ctx.moveTo(head.x - headR * 1.05, head.y - headR * 0.2);
    ctx.quadraticCurveTo(head.x - headR * 1.85, head.y + 12 * u, head.x - headR * 0.55, head.y + 16 * u);
    ctx.quadraticCurveTo(head.x, head.y + 18 * u, head.x + headR * 0.55, head.y + 16 * u);
    ctx.quadraticCurveTo(head.x + headR * 1.85, head.y + 12 * u, head.x + headR * 1.05, head.y - headR * 0.2);
    ctx.quadraticCurveTo(head.x, head.y - headR * 1.5, head.x - headR * 1.05, head.y - headR * 0.2);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();

    const tieX = head.x - headR * 0.9;
    const tieY = head.y - headR * 0.5;
    ctx.beginPath();
    ctx.moveTo(tieX + 2 * u, tieY - 1 * u);
    ctx.quadraticCurveTo(
      tieX - 9 * u - hairWhip * 0.4,
      tieY + 11 * u,
      tieX - 2 * u - hairWhip,
      tieY + 30 * u
    );
    ctx.quadraticCurveTo(
      tieX + 9 * u - hairWhip * 0.2,
      tieY + 15 * u,
      tieX + 5 * u,
      tieY + 1 * u
    );
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    ctx.restore();

    // -- legs ----------------------------------------------------------------
    paint(() => limbPath(ctx, hipL, kneeL, 9.6 * u, 6.4 * u), 1.0 * u);
    paint(() => limbPath(ctx, kneeL, footL, 6.2 * u, 3.6 * u), 1.0 * u);
    paint(() => limbPath(ctx, hipR, kneeR, 9.6 * u, 6.4 * u), 1.0 * u);
    paint(() => limbPath(ctx, kneeR, footR, 6.2 * u, 3.6 * u), 1.0 * u);
    for (const f of [footL, footR]) {
      ctx.beginPath();
      ctx.ellipse(f.x, f.y + 0.8 * u, 3.0 * u, 1.7 * u, 0, 0, TAU);
      ctx.fillStyle = "#050002";
      ctx.fill();
      ctx.strokeStyle = rim;
      ctx.lineWidth = 0.6 * u;
      ctx.stroke();
    }

    // -- torso (hourglass silhouette) ----------------------------------------
    const waist: Pt = {
      x: (hipX + shoulder.x) * 0.5 + Math.sin(phase + 1.2) * 1.1 * u,
      y: (hipY + shoulder.y) * 0.5,
    };
    const hipHalf = 10.4 * u * (1 + 0.07 * this.hip);
    const waistHalf = 3.7 * u;
    const shHalf = 7.8 * u;
    const bustL: Pt = { x: shoulder.x - 6.8 * u, y: shoulder.y + 7.4 * u };
    const bustR: Pt = { x: shoulder.x + 6.8 * u, y: shoulder.y + 7.4 * u };

    const torsoPath = (): void => {
      ctx.beginPath();
      ctx.moveTo(hipX - hipHalf, hipY + 1 * u);
      ctx.bezierCurveTo(
        hipX - hipHalf * 0.98, hipY - 5.5 * u,
        waist.x - waistHalf * 1.15, waist.y + 3 * u,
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
        waist.x + waistHalf * 1.15, waist.y + 3 * u,
        hipX + hipHalf * 0.98, hipY - 5.5 * u,
        hipX + hipHalf, hipY + 1 * u
      );
      ctx.quadraticCurveTo(hipX, hipY + 6 * u, hipX - hipHalf, hipY + 1 * u);
      ctx.closePath();
    };
    paint(torsoPath, 1.1 * u);

    // -- chest (audio-reactive jiggle, silhouette with rim only) -------------
    const chestDrive = clamp(this.chest, 0, 1.5);
    const chestW = 6.0 * u * (1 + 0.10 * chestDrive);
    const chestH = 5.5 * u * (1 + 0.16 * chestDrive);
    const chestY = shoulder.y + 9.0 * u - chestDrive * 0.7 * u;
    const chestSpread = 5.4 * u;
    const chestTilt = lean * 0.8;

    for (const side of [-1, 1]) {
      const cxp = shoulder.x + side * chestSpread;
      const cyp = chestY + side * chestTilt * u;
      ctx.beginPath();
      ctx.ellipse(cxp, cyp, chestW, chestH, side * -0.20, 0, TAU);
      ctx.fillStyle = inkGrad;
      ctx.fill();
      ctx.strokeStyle = rim;
      ctx.lineWidth = 0.9 * u;
      ctx.stroke();
    }

    // -- blood latex bikini --------------------------------------------------
    ctx.save();
    ctx.shadowBlur = 12 * u * (0.35 + 0.65 * glow);
    ctx.shadowColor = "#ff1a10";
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
      bg.addColorStop(0, "#ff3a2a");
      bg.addColorStop(0.55, blood);
      bg.addColorStop(1, bloodDeep);
      ctx.fillStyle = bg;
      ctx.fill();
      ctx.strokeStyle = gold;
      ctx.lineWidth = 0.4 * u;
      ctx.stroke();
      // Halter string.
      ctx.strokeStyle = gold;
      ctx.lineWidth = 0.32 * u;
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
    // Bottoms.
    ctx.beginPath();
    ctx.moveTo(hipX - hipHalf * 0.92, hipY - 3.6 * u);
    ctx.quadraticCurveTo(hipX - hipHalf * 0.34, hipY + 1 * u, hipX, hipY + 7.2 * u);
    ctx.quadraticCurveTo(hipX + hipHalf * 0.34, hipY + 1 * u, hipX + hipHalf * 0.92, hipY - 3.6 * u);
    ctx.quadraticCurveTo(hipX, hipY - 7.2 * u, hipX - hipHalf * 0.92, hipY - 3.6 * u);
    ctx.closePath();
    const botGrad = ctx.createLinearGradient(hipX, hipY - 4 * u, hipX, hipY + 8 * u);
    botGrad.addColorStop(0, "#ff3a2a");
    botGrad.addColorStop(1, bloodDeep);
    ctx.fillStyle = botGrad;
    ctx.fill();
    ctx.strokeStyle = gold;
    ctx.lineWidth = 0.4 * u;
    ctx.stroke();
    // Center knot.
    ctx.beginPath();
    ctx.arc(shoulder.x, chestY - chestH * 0.68, 1.0 * u, 0, TAU);
    ctx.fillStyle = gold;
    ctx.fill();
    ctx.restore();

    // -- neck ----------------------------------------------------------------
    paint(() => limbPath(ctx, neckBase, head, 4.6 * u, 4.2 * u), 0.8 * u);

    // -- arms ----------------------------------------------------------------
    paint(() => limbPath(ctx, shL, elbowL, 5.0 * u, 3.8 * u), 0.9 * u);
    paint(() => limbPath(ctx, elbowL, handL, 3.8 * u, 2.8 * u), 0.9 * u);
    paint(() => limbPath(ctx, shR, elbowR, 5.0 * u, 3.8 * u), 0.9 * u);
    paint(() => limbPath(ctx, elbowR, handR, 3.8 * u, 2.8 * u), 0.9 * u);
    ctx.save();
    ctx.shadowBlur = 16 * u * (0.4 + 0.6 * glow);
    ctx.shadowColor = "#ffb000";
    ctx.strokeStyle = "rgba(255, 210, 120, 0.95)";
    ctx.lineWidth = 1.4 * u;
    for (const hand of [handL, handR]) {
      ctx.beginPath();
      ctx.arc(hand.x, hand.y, 2.0 * u, 0, TAU);
      ctx.stroke();
    }
    ctx.restore();

    // -- head: solid ink silhouette ------------------------------------------
    ctx.beginPath();
    ctx.ellipse(head.x, head.y, headR * 0.95, headR, headTilt, 0, TAU);
    ctx.fillStyle = "#08000c";
    ctx.fill();
    ctx.strokeStyle = rim;
    ctx.lineWidth = 0.9 * u;
    ctx.stroke();

    // -- horns ---------------------------------------------------------------
    ctx.save();
    ctx.shadowBlur = 12 * u * (0.4 + 0.6 * glow);
    ctx.shadowColor = "#ff4a10";
    for (const side of [-1, 1]) {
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
      ctx.fillStyle = "#0a0004";
      ctx.fill();
      ctx.strokeStyle = rimHot;
      ctx.lineWidth = 0.5 * u;
      ctx.stroke();
    }
    ctx.restore();

    // -- fringe over the scalp ----------------------------------------------
    ctx.save();
    ctx.translate(head.x, head.y);
    ctx.rotate(headTilt);
    ctx.fillStyle = "#06000a";
    ctx.beginPath();
    ctx.moveTo(-headR * 1.02, -headR * 0.18);
    ctx.quadraticCurveTo(-headR * 0.9, -headR * 1.05, headR * 0.15, -headR * 0.98);
    ctx.quadraticCurveTo(headR * 1.02, -headR * 0.9, headR * 1.02, -headR * 0.30);
    ctx.quadraticCurveTo(headR * 0.72, -headR * 0.62, headR * 0.18, -headR * 0.58);
    ctx.quadraticCurveTo(-headR * 0.5, -headR * 0.52, -headR * 1.02, -headR * 0.18);
    ctx.closePath();
    ctx.fill();
    ctx.strokeStyle = "rgba(255, 70, 40, 0.55)";
    ctx.lineWidth = 0.4 * u;
    ctx.stroke();
    ctx.restore();

    // -- THE WUB CREATURE'S OWN EYES AND MOUTH -------------------------------
    // Composite the live face buffer, aligned on the anchor the avatar reports.
    // Additive blending drops the buffer's empty pixels, so only the glowing
    // waveform eyes and lip-synced mouth land on her silhouette.
    if (this.faceCanvas) {
      const src = this.faceCanvas;
      const a = this.faceAnchor;
      const fx = a.x * src.width;
      const fy = a.y * src.height;
      // Measured on the live buffer: the eyes+mouth span ~104*scale wide and
      // sit ~10*scale above their anchor point.
      const faceW = 104 * (a.scale || 1);
      const k = (13.2 * u) / Math.max(1, faceW);
      const faceCentreLift = 10 * (a.scale || 1) * k;
      ctx.save();
      ctx.translate(head.x, head.y + faceCentreLift + 0.9 * u);
      ctx.rotate(headTilt * 0.5);
      ctx.scale(k, k);
      ctx.globalCompositeOperation = "lighter";
      ctx.drawImage(src, -fx, -fy);
      ctx.restore();
    }

    ctx.restore(); // body roll

    // -- ember motes ---------------------------------------------------------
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
