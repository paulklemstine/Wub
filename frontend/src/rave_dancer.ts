// -----------------------------------------------------------------------------
// Rave Dancer: a neon line-art devil woman dancing dead-centre of the lightshow.
//
// Only her CONTOUR is drawn. The body is a single union silhouette punched
// hollow with a destination-out pass, so no fill, no bikini, no interior seams:
// just a burning outline around a nude figure. An oversized head carries the Wub
// creature's own animated eyes and mouth, composited from its live face buffer
// and aligned on the anchor the avatar reports. Nothing in tamagotchi.ts is
// redrawn or forked.
//
// Pose and jiggle are beat-locked to the transport and driven by the stems:
//   drums -> hip pops, knee lift, chest bounce, tail crack
//   bass  -> slow body roll, hair whip, thigh sway
//   vocals-> arm pump height, shoulder shimmy
//   mix   -> rim-light and backlight intensity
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

    const u = Math.min(w, h) / 135;
    const originX = w * 0.5;
    const hipLineY = h * 0.615;
    const phase = this.phase;
    const glow = this.glow;

    const rimColor = "#ff3410";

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
    // Oversized doll head: deliberately out of proportion with the body.
    const headR = 11.5 * u;
    const head: Pt = {
      x: neckBase.x + Math.sin(headTilt) * (headR + 2.4 * u),
      y: neckBase.y - Math.cos(headTilt) * (headR + 2.4 * u) + Math.sin(phase * 2 + 0.8) * 1.1 * u,
    };

    const pump = 0.5 + 0.5 * Math.sin(phase * 2);
    const armLift = 3.5 * u * (0.3 + 0.7 * clamp(glow, 0, 1));
    // Kept wide of the oversized head so the arms stay separate contours and
    // pump alternately instead of fusing with the hair.
    const handL: Pt = {
      x: shoulder.x - 21.5 * u,
      y: shoulder.y + (2 + 6 * pump) * u - armLift * 0.4,
    };
    const handR: Pt = {
      x: shoulder.x + 21.5 * u,
      y: shoulder.y + (2 + 6 * (1 - pump)) * u - armLift * 0.4,
    };
    const shL: Pt = { x: shoulder.x - 7.4 * u, y: shoulder.y + 1.4 * u };
    const shR: Pt = { x: shoulder.x + 7.4 * u, y: shoulder.y + 1.4 * u };
    const elbowL = ik2(shL.x, shL.y, handL.x, handL.y, upperArm, foreArm, -1);
    const elbowR = ik2(shR.x, shR.y, handR.x, handR.y, upperArm, foreArm, 1);

    const chestDrive = clamp(this.chest, 0, 1.5);
    const chestW = 6.0 * u * (1 + 0.10 * chestDrive);
    const chestH = 5.5 * u * (1 + 0.16 * chestDrive);
    const chestY = shoulder.y + 9.0 * u - chestDrive * 0.7 * u;
    const chestSpread = 5.4 * u;
    const chestTilt = lean * 0.8;

    const hipHalf = 10.4 * u * (1 + 0.07 * this.hip);
    const waistHalf = 3.7 * u;
    const shHalf = 7.8 * u;
    const waist: Pt = {
      x: (hipX + shoulder.x) * 0.5 + Math.sin(phase + 1.2) * 1.1 * u,
      y: (hipY + shoulder.y) * 0.5,
    };
    const bustL: Pt = { x: shoulder.x - 6.8 * u, y: shoulder.y + 7.4 * u };
    const bustR: Pt = { x: shoulder.x + 6.8 * u, y: shoulder.y + 7.4 * u };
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

      // Legs + feet.
      cap(hipL, kneeL, 9.6 * u, 6.4 * u);
      cap(kneeL, footL, 6.2 * u, 3.6 * u);
      cap(hipR, kneeR, 9.6 * u, 6.4 * u);
      cap(kneeR, footR, 6.2 * u, 3.6 * u);
      ell(footL.x, footL.y + 0.8 * u, 3.0 * u, 1.7 * u, 0);
      ell(footR.x, footR.y + 0.8 * u, 3.0 * u, 1.7 * u, 0);

      // Torso hourglass.
      shapes.push(() => {
        c.beginPath();
        c.moveTo(hipX - hipHalf, hipY + 1 * u);
        c.bezierCurveTo(
          hipX - hipHalf * 0.98, hipY - 5.5 * u,
          waist.x - waistHalf * 1.15, waist.y + 3 * u,
          waist.x - waistHalf, waist.y
        );
        c.bezierCurveTo(
          waist.x - waistHalf, waist.y - 4.5 * u,
          bustL.x - 1.2 * u, bustL.y + 1.5 * u,
          shoulder.x - shHalf, shoulder.y
        );
        c.quadraticCurveTo(shoulder.x, shoulder.y - 2.4 * u, shoulder.x + shHalf, shoulder.y);
        c.bezierCurveTo(
          bustR.x + 1.2 * u, bustR.y + 1.5 * u,
          waist.x + waistHalf, waist.y - 4.5 * u,
          waist.x + waistHalf, waist.y
        );
        c.bezierCurveTo(
          waist.x + waistHalf * 1.15, waist.y + 3 * u,
          hipX + hipHalf * 0.98, hipY - 5.5 * u,
          hipX + hipHalf, hipY + 1 * u
        );
        c.quadraticCurveTo(hipX, hipY + 6 * u, hipX - hipHalf, hipY + 1 * u);
        c.closePath();
      });

      // Bust.
      for (const side of [-1, 1]) {
        ell(
          shoulder.x + side * chestSpread,
          chestY + side * chestTilt * u,
          chestW,
          chestH,
          side * -0.20
        );
      }

      // Neck + arms.
      cap(neckBase, head, 4.6 * u, 4.2 * u);
      cap(shL, elbowL, 5.0 * u, 3.8 * u);
      cap(elbowL, handL, 3.8 * u, 2.8 * u);
      cap(shR, elbowR, 5.0 * u, 3.8 * u);
      cap(elbowR, handR, 3.8 * u, 2.8 * u);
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

      // Horns.
      for (const side of [-1, 1]) {
        shapes.push(() => {
          c.beginPath();
          c.moveTo(head.x + side * headR * 0.46, head.y - headR * 0.82);
          c.quadraticCurveTo(
            head.x + side * headR * 0.90, head.y - headR * 1.10,
            head.x + side * headR * 0.80, head.y - headR * 1.78
          );
          c.quadraticCurveTo(
            head.x + side * headR * 0.56, head.y - headR * 1.14,
            head.x + side * headR * 0.18, head.y - headR * 1.06
          );
          c.closePath();
        });
      }
      return shapes;
    };

    // -- hollow outline: dilate the union, then punch the interior out --------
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
      g.globalCompositeOperation = "destination-out";
      for (const shape of shapes) {
        shape();
        g.fill();
      }
      g.globalCompositeOperation = "source-over";
      g.restore();

      ctx.save();
      ctx.globalCompositeOperation = "lighter";
      // Soft neon bleed first, crisp line on top.
      ctx.filter = `blur(${Math.max(2, 3 * dpr)}px)`;
      ctx.globalAlpha = 0.85;
      ctx.drawImage(off, 0, 0);
      ctx.filter = "none";
      ctx.globalAlpha = 1;
      ctx.drawImage(off, 0, 0);
      ctx.restore();
    }

    // -- the rest is drawn straight onto the stage ---------------------------
    ctx.save();
    ctx.translate(hipX, hipY);
    ctx.rotate(bodyRoll);
    ctx.translate(-hipX, -hipY);

    // Backlight so the empty interior reads against the shader.
    const halo = ctx.createRadialGradient(hipX, hipY - 6 * u, 2 * u, hipX, hipY - 6 * u, 46 * u);
    halo.addColorStop(0, `rgba(255, 40, 20, ${0.16 + 0.20 * glow})`);
    halo.addColorStop(1, "rgba(0, 0, 0, 0)");
    ctx.fillStyle = halo;
    ctx.beginPath();
    ctx.arc(hipX, hipY - 6 * u, 46 * u, 0, TAU);
    ctx.fill();

    // Interior detail lines: underbust, navel, hip crease, knees.
    ctx.strokeStyle = `rgba(255, 120, 70, ${0.30 + 0.35 * glow})`;
    ctx.lineWidth = 0.45 * u;
    ctx.lineCap = "round";
    for (const side of [-1, 1]) {
      const cxp = shoulder.x + side * chestSpread;
      const cyp = chestY + side * chestTilt * u;
      ctx.beginPath();
      ctx.arc(cxp, cyp + chestH * 0.15, chestW * 0.82, Math.PI * 0.16, Math.PI * 0.84);
      ctx.stroke();
    }
    ctx.beginPath();
    ctx.arc(hipX, waist.y + 6.2 * u, 0.9 * u, 0, TAU);
    ctx.stroke();
    for (const k of [kneeL, kneeR]) {
      ctx.beginPath();
      ctx.arc(k.x, k.y, 2.2 * u, Math.PI * 0.15, Math.PI * 0.85);
      ctx.stroke();
    }

    // -- devil tail (a line, so it is contour by nature) ----------------------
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
    ctx.shadowBlur = 16 * u * (0.4 + 0.6 * glow);
    ctx.shadowColor = "#ff2a10";
    ctx.strokeStyle = "#ff5a24";
    ctx.lineCap = "round";
    ctx.lineWidth = 2.2 * u;
    ctx.beginPath();
    ctx.moveTo(tailBase.x, tailBase.y);
    ctx.quadraticCurveTo(t1.x, t1.y, t2.x, t2.y);
    ctx.stroke();
    ctx.translate(t2.x, t2.y);
    ctx.rotate(Math.atan2(t2.y - t1.y, t2.x - t1.x));
    ctx.beginPath();
    ctx.moveTo(-1.2 * u, 0);
    ctx.quadraticCurveTo(-2.6 * u, -3.6 * u, 5.0 * u, 0);
    ctx.quadraticCurveTo(-2.6 * u, 3.6 * u, -1.2 * u, 0);
    ctx.closePath();
    ctx.fillStyle = "#ff1a10";
    ctx.fill();
    ctx.restore();

    // -- her face: the creature's own eyes and mouth, blown up ---------------
    if (this.faceCanvas) {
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
      ctx.drawImage(src, -fx, -fy);
      ctx.restore();
    }

    ctx.restore();

    // -- ember motes ---------------------------------------------------------
    ctx.save();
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
    ctx.restore();
  }
}
