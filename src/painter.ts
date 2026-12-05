// 読む → 意味の空間へ → 理解 → 絵として定着、の4段階を Canvas 2D で描く。
// 乱数はすべて文章から決まる種から作るので、同じ文章・同じ画面の大きさなら毎回同じ絵になる。
import { rng, type Reading, type Vec3 } from './analysis';

export type Stage = 0 | 1 | 2 | 3 | 4; // 0 読む / 1 意味の空間へ / 2 理解 / 3 絵として定着 / 4 完成

type XY = [number, number];
interface View {
  scale: number;
  cx: number;
  cy: number;
}

const BG_TOP = '#121b2e';
const BG_BOTTOM = '#090f1b';
const GRID = 'rgba(160, 180, 220, 0.07)';
const AXIS_TEXT = 'rgba(170, 186, 220, 0.38)';
const HAND = '"Klee One", "Hiragino Mincho ProN", serif';
const SANS = '"Murecho", "Hiragino Sans", sans-serif';
// 照らされた概念の数
export const LIT = 3;

const ease = (t: number) => (t <= 0 ? 0 : t >= 1 ? 1 : t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
const clamp01 = (t: number) => Math.min(1, Math.max(0, t));
const lerp = (a: number, b: number, t: number) => a + (b - a) * t;

// 主成分の値(0〜1)を、暗い背景で見える明るさの色にする
function rgb(c: Vec3, a = 1, lift = 0): string {
  const ch = (x: number) => Math.round(lerp(70 + 185 * x, 255, lift));
  return `rgba(${ch(c[0])}, ${ch(c[1])}, ${ch(c[2])}, ${a})`;
}

interface Timeline {
  read: number; // 1トークンが現れる間隔
  d1: number;
  stagger: number; // トークンが空間へ飛び立つ間隔
  flight: number;
  d2: number;
  d3: number;
  d4: number;
}

function timeline(n: number): Timeline {
  const read = Math.min(150, 2400 / n);
  const stagger = Math.min(120, 2200 / n);
  const flight = 1100;
  return { read, d1: n * read + 500, stagger, flight, d2: n * stagger + flight + 300, d3: 3000, d4: 5000 };
}

interface Particle {
  path: XY[];
  color: Vec3;
  lift: number;
}

export class Painter {
  private ctx: CanvasRenderingContext2D;
  private art = document.createElement('canvas');
  private actx = this.art.getContext('2d')!;
  private W = 0;
  private H = 0;
  private dpr = 1;
  private reading: Reading | null = null;
  private seed = 0;
  private start = 0;
  private raf = 0;
  private tl: Timeline | null = null;
  private particles: Particle[] = [];
  private drawn = 0;
  private stage: Stage | -1 = -1;
  private stripPos: XY[] = [];
  private stripFont = 20;

  constructor(
    private canvas: HTMLCanvasElement,
    private onStage: (s: Stage) => void,
  ) {
    this.ctx = canvas.getContext('2d')!;
    new ResizeObserver(() => this.resize()).observe(canvas);
    this.resize();
  }

  private resize() {
    const r = this.canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const W = Math.round(r.width);
    const H = Math.round(r.height);
    if (W === this.W && H === this.H && dpr === this.dpr) return;
    this.W = W;
    this.H = H;
    this.dpr = dpr;
    for (const c of [this.canvas, this.art]) {
      c.width = Math.max(1, Math.round(W * dpr));
      c.height = Math.max(1, Math.round(H * dpr));
    }
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.actx.setTransform(dpr, 0, 0, dpr, 0, 0);
    if (!this.reading) return this.idle();
    // 大きさが変わったら、進行中なら位置を測り直し、完成後なら完成形を描き直す
    this.layoutStrip();
    if (this.stage === 4) this.finish();
    else if (this.stage === 3) {
      this.prepareParticles();
      this.drawn = 0;
    }
  }

  /** まだ何も描いていないときの画面 */
  idle() {
    this.reading = null;
    cancelAnimationFrame(this.raf);
    this.background(1);
    const ctx = this.ctx;
    ctx.fillStyle = 'rgba(200, 212, 240, 0.5)';
    ctx.font = `15px ${SANS}`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    const lines = this.W < 480 ? ['ここに、AIが文章を読み', '理解していく過程が描かれます'] : ['ここに、AIが文章を読み、理解していく過程が描かれます'];
    lines.forEach((l, i) => ctx.fillText(l, this.W / 2, this.H / 2 + (i - (lines.length - 1) / 2) * 24));
    ctx.textAlign = 'left';
  }

  play(reading: Reading, seed: number, instant: boolean) {
    cancelAnimationFrame(this.raf);
    this.reading = reading;
    this.seed = seed;
    this.tl = timeline(reading.points.length);
    this.particles = [];
    this.drawn = 0;
    this.stage = -1;
    this.actx.clearRect(0, 0, this.W, this.H);
    this.layoutStrip();
    if (instant) return this.finish();
    this.start = performance.now();
    const loop = (now: number) => {
      if (this.frame(now - this.start)) this.raf = requestAnimationFrame(loop);
    };
    this.raf = requestAnimationFrame(loop);
  }

  private setStage(s: Stage) {
    if (s === this.stage) return;
    this.stage = s;
    this.onStage(s);
  }

  // ---- 座標 ----

  private fit(pts: XY[], pad: number, top = 0): View {
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (const [x, y] of pts) {
      x0 = Math.min(x0, x); x1 = Math.max(x1, x);
      y0 = Math.min(y0, y); y1 = Math.max(y1, y);
    }
    const w = Math.max(x1 - x0, 1e-6);
    const h = Math.max(y1 - y0, 1e-6);
    // 下側には文章の帯を置かないが、ラベルの分だけ余白を取る
    const scale = Math.min((this.W - pad * 2) / w, (this.H - pad * 2 - top) / h);
    // top の分だけ中心を下にずらす(画面の中心は H/2 に固定なので、世界座標の中心を上へずらす)
    return { scale, cx: (x0 + x1) / 2, cy: (y0 + y1) / 2 + top / 2 / scale };
  }

  private views() {
    const r = this.reading!;
    const pad = Math.max(36, Math.min(this.W, this.H) * 0.09);
    const full = this.fit([...r.points.map((p) => p.pos), ...r.anchors.map((a) => a.pos)], pad);
    // 「読む」の帯と重ならないよう、帯の高さだけ上を空ける
    const stripBottom = this.stripPos.length ? this.stripPos[this.stripPos.length - 1][1] + this.stripFont : 0;
    const traj = this.fit(r.points.map((p) => p.pos), pad * 1.6, stripBottom);
    // 寄りすぎると点の散らばりが誇張されるので、全体表示の3倍までに留める
    if (traj.scale > full.scale * 3) {
      traj.cy -= (stripBottom / 2) * (1 / traj.scale - 1 / (full.scale * 3));
      traj.scale = full.scale * 3;
    }
    return { full, traj };
  }

  private toScreen(v: View, [x, y]: XY): XY {
    // 第2主成分は上向きを正にする
    return [this.W / 2 + (x - v.cx) * v.scale, this.H / 2 - (y - v.cy) * v.scale];
  }

  private camera(t: number): View {
    const { full, traj } = this.views();
    const tl = this.tl!;
    const zoomOut = ease(clamp01((t - tl.d1 - tl.d2) / 1500));
    return {
      scale: Math.exp(lerp(Math.log(traj.scale), Math.log(full.scale), zoomOut)),
      cx: lerp(traj.cx, full.cx, zoomOut),
      cy: lerp(traj.cy, full.cy, zoomOut),
    };
  }

  // 「読む」段階でトークンを並べる帯(画面上部に左から右へ、折り返して並べる)
  private layoutStrip() {
    const r = this.reading;
    if (!r) return;
    const ctx = this.ctx;
    this.stripFont = this.W < 480 ? 17 : 21;
    ctx.font = `${this.stripFont}px ${HAND}`;
    const pad = this.W < 480 ? 16 : 28;
    const gap = this.stripFont * 0.18;
    const lineH = this.stripFont * 1.7;
    let x = pad;
    let y = pad + this.stripFont;
    this.stripPos = r.points.map((p) => {
      const w = ctx.measureText(p.token).width;
      if (x + w > this.W - pad && x > pad) {
        x = pad;
        y += lineH;
      }
      const pos: XY = [x, y];
      x += w + gap;
      return pos;
    });
  }

  // ---- 1フレーム ----

  /** 続けるなら true */
  private frame(t: number): boolean {
    const r = this.reading!;
    const tl = this.tl!;
    const n = r.points.length;
    const t2 = t - tl.d1; // 意味の空間へ
    const t3 = t2 - tl.d2; // 理解
    const t4 = t3 - tl.d3; // 絵として定着
    this.setStage(t4 >= 0 ? 3 : t3 >= 0 ? 2 : t2 >= 0 ? 1 : 0);
    if (t4 >= tl.d4) {
      this.finish();
      return false;
    }

    const cam = this.camera(t);
    const screen = r.points.map((p) => this.toScreen(cam, p.pos));
    this.background(1 - 0.6 * ease(clamp01(t4 / tl.d4)));

    // 絵として定着: 粒子の流れを少しずつ描き足す
    if (t4 >= 0) {
      if (!this.particles.length) this.prepareParticles();
      const target = Math.floor(this.particles.length * ease(clamp01(t4 / (tl.d4 * 0.85))));
      this.paintParticles(target);
      this.ctx.drawImage(this.art, 0, 0, this.W, this.H);
    }

    const ctx = this.ctx;
    const fadeLate = 1 - ease(clamp01(t4 / 1800)); // 定着していくにつれ、説明の線や文字は退く

    // 概念アンカー
    if (t3 >= 0) this.drawAnchors(cam, clamp01(t3 / 1200), clamp01((t3 - 1300) / 1200), t4 >= 0 ? ease(clamp01(t4 / tl.d4)) : 0);

    // 思考の軌跡(線)と点
    const arrived = (i: number) => clamp01((t2 - i * tl.stagger) / tl.flight);
    const cur: XY[] = screen.map((s, i) => {
      const a = ease(arrived(i));
      const from = this.stripPos[i];
      // 帯から空間へ、少し弧を描いて飛ぶ
      const mx = (from[0] + s[0]) / 2;
      const my = Math.min(from[1], s[1]) - 40;
      const u = 1 - a;
      return [u * u * from[0] + 2 * u * a * mx + a * a * s[0], u * u * from[1] + 2 * u * a * my + a * a * s[1]];
    });
    if (t2 >= 0) {
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      for (let i = 1; i < n; i++) {
        if (arrived(i) <= 0) break;
        const c = r.points[i].color;
        ctx.strokeStyle = rgb(c, 0.55 * lerp(1, 0.25, 1 - fadeLate));
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.moveTo(...cur[i - 1]);
        ctx.lineTo(...cur[i]);
        ctx.stroke();
      }
      for (let i = 0; i < n; i++) {
        const a = arrived(i);
        if (a <= 0) continue;
        const p = r.points[i];
        const rad = (3 + p.shift * 7) * ease(a);
        this.glow(cur[i], rad * 3.2, p.color, 0.35 * ease(a));
        ctx.fillStyle = rgb(p.color, 1, 0.25);
        ctx.beginPath();
        ctx.arc(cur[i][0], cur[i][1], Math.max(0.5, rad * 0.55), 0, Math.PI * 2);
        ctx.fill();
        if (a >= 1 && fadeLate > 0) {
          ctx.fillStyle = `rgba(214, 224, 246, ${0.75 * fadeLate * (t3 >= 0 ? lerp(1, 0.45, clamp01(t3 / 1200)) : 1)})`;
          ctx.font = `12px ${SANS}`;
          ctx.textBaseline = 'middle';
          ctx.fillText(p.token, cur[i][0] + rad * 0.7 + 4, cur[i][1] - 1);
        }
      }
    }

    // 読む: トークンが1つずつ現れる帯。空間へ飛び立ったものから消えていく
    ctx.font = `${this.stripFont}px ${HAND}`;
    ctx.textBaseline = 'alphabetic';
    for (let i = 0; i < n; i++) {
      const appear = clamp01((t - i * tl.read) / 260);
      if (appear <= 0) break;
      const fly = t2 >= 0 ? arrived(i) : 0;
      if (fly >= 1) continue;
      const [x, y] = fly > 0 ? cur[i] : this.stripPos[i];
      const alpha = appear * (1 - ease(fly));
      ctx.fillStyle = `rgba(236, 240, 250, ${alpha})`;
      ctx.save();
      ctx.translate(x, y + (1 - ease(appear)) * 8);
      if (fly > 0) ctx.scale(1 - 0.6 * ease(fly), 1 - 0.6 * ease(fly));
      ctx.fillText(r.points[i].token, 0, 0);
      ctx.restore();
      // 今読んでいるトークンの下に、読む位置の印を置く
      const reading = t < tl.d1 && Math.floor(t / tl.read) === i;
      if (reading) {
        const w = ctx.measureText(r.points[i].token).width;
        ctx.fillStyle = rgb(r.points[i].color, 0.9, 0.2);
        ctx.fillRect(x, y + 6, w, 2);
      }
    }
    return true;
  }

  private background(gridAlpha: number) {
    const { ctx, W, H } = this;
    const g = ctx.createLinearGradient(0, 0, 0, H);
    g.addColorStop(0, BG_TOP);
    g.addColorStop(1, BG_BOTTOM);
    ctx.globalCompositeOperation = 'source-over';
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, W, H);
    if (gridAlpha <= 0) return;
    // 意味の空間の座標軸(主成分の方向)を示す格子
    ctx.globalAlpha = gridAlpha;
    ctx.strokeStyle = GRID;
    ctx.lineWidth = 1;
    const step = Math.max(48, Math.min(W, H) / 8);
    ctx.beginPath();
    for (let x = (W / 2) % step; x < W; x += step) {
      ctx.moveTo(Math.round(x) + 0.5, 0);
      ctx.lineTo(Math.round(x) + 0.5, H);
    }
    for (let y = (H / 2) % step; y < H; y += step) {
      ctx.moveTo(0, Math.round(y) + 0.5);
      ctx.lineTo(W, Math.round(y) + 0.5);
    }
    ctx.stroke();
    ctx.fillStyle = AXIS_TEXT;
    ctx.font = `11px ${SANS}`;
    ctx.textBaseline = 'alphabetic';
    ctx.textAlign = 'right';
    ctx.fillText('第1主成分 →', W - 12, H - 12);
    ctx.save();
    ctx.translate(16, H - 12);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = 'left';
    ctx.fillText('第2主成分 →', 0, 0);
    ctx.restore();
    ctx.globalAlpha = 1;
  }

  // 発光や粒子の上でも読めるよう、暗い縁取りを付けた文字
  private label(text: string, x: number, y: number, font: string, fill: string) {
    const ctx = this.ctx;
    ctx.font = font;
    ctx.textBaseline = 'middle';
    // 右端からはみ出すときは点の左側に置く
    const w = ctx.measureText(text).width;
    if (x + w > this.W - 8) x -= w + 32;
    ctx.lineJoin = 'round';
    ctx.lineWidth = 4;
    ctx.strokeStyle = 'rgba(9, 15, 27, 0.75)';
    ctx.strokeText(text, x, y);
    ctx.fillStyle = fill;
    ctx.fillText(text, x, y);
  }

  private glow([x, y]: XY, radius: number, c: Vec3, alpha: number) {
    if (radius <= 0 || alpha <= 0) return;
    const ctx = this.ctx;
    const g = ctx.createRadialGradient(x, y, 0, x, y, radius);
    g.addColorStop(0, rgb(c, alpha, 0.3));
    g.addColorStop(1, rgb(c, 0));
    ctx.globalCompositeOperation = 'lighter';
    ctx.fillStyle = g;
    ctx.fillRect(x - radius, y - radius, radius * 2, radius * 2);
    ctx.globalCompositeOperation = 'source-over';
  }

  /** appear: 概念が現れる(0〜1) / light: 近い概念が光る(0〜1) / settle: 絵に溶け込む(0〜1) */
  private drawAnchors(cam: View, appear: number, light: number, settle: number) {
    const r = this.reading!;
    const ctx = this.ctx;
    const lit = r.top.slice(0, LIT);
    const sentence = this.toScreen(cam, r.points[r.points.length - 1].pos);
    ctx.textBaseline = 'middle';
    r.anchors.forEach((a, j) => {
      const s = this.toScreen(cam, a.pos);
      const rank = lit.indexOf(j);
      const on = rank >= 0 ? ease(light) : 0;
      const base = ease(appear) * lerp(1, 0.35, settle);
      if (rank >= 0 && on > 0) {
        // 文章全体(軌跡の終点)から、近いと判断した概念へ線を引く
        ctx.setLineDash([3, 5]);
        ctx.strokeStyle = `rgba(255, 244, 214, ${0.45 * on * (1 - settle) * (1 - rank * 0.25)})`;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(...sentence);
        ctx.lineTo(...s);
        ctx.stroke();
        ctx.setLineDash([]);
        const pulse = 1 + 0.08 * Math.sin(performance.now() / 380 + j);
        this.glow(s, (26 - rank * 5) * on * pulse, a.color, 0.55 * on);
        this.glow(s, 10 * on, [1, 0.96, 0.84], 0.7 * on);
      }
      ctx.fillStyle = rank >= 0 && on > 0 ? `rgba(255, 246, 222, ${Math.max(base * 0.5, on)})` : `rgba(170, 186, 220, ${0.5 * base})`;
      ctx.beginPath();
      ctx.arc(s[0], s[1], rank >= 0 ? lerp(2, 3.5, on) : 2, 0, Math.PI * 2);
      ctx.fill();
      if (rank >= 0 && on > 0) {
        this.label(a.word, s[0] + lerp(7, 16, on), s[1], `500 ${Math.round(lerp(12, 16 - rank, on))}px ${SANS}`, `rgba(255, 246, 222, ${Math.max(base * 0.45, on * lerp(1, 0.85, settle))})`);
      } else {
        ctx.font = `12px ${SANS}`;
        ctx.fillStyle = `rgba(170, 186, 220, ${0.42 * base})`;
        ctx.fillText(a.word, s[0] + 7, s[1]);
      }
    });
  }

  // ---- 絵として定着 ----

  // 粒子の流れの場: 軌跡に沿って流れ、照らされた概念のまわりを巡り、ゆるやかな揺らぎが加わる
  private prepareParticles() {
    const r = this.reading!;
    const { full } = this.views();
    const rand = rng(this.seed);
    const pts = r.points.map((p) => this.toScreen(full, p.pos));
    const lit = r.top.slice(0, LIT).map((j) => ({ s: this.toScreen(full, r.anchors[j].pos), c: r.anchors[j].color, w: 1 - r.top.indexOf(j) * 0.25 }));
    const unit = Math.min(this.W, this.H);
    const noise = valueNoise(this.seed ^ 0x9e3779b9);
    const fieldScale = 2.2 / unit;

    // 点が1つしか無いときも流れが作れるように、軌跡を最低2点にする
    const path = pts.length > 1 ? pts : [pts[0], [pts[0][0] + 1, pts[0][1]] as XY];
    const colors = r.points.map((p) => p.color);
    const nearestOnPath = (x: number, y: number) => {
      let best = { d: Infinity, i: 0, t: 0 };
      for (let i = 0; i < path.length - 1; i++) {
        const [ax, ay] = path[i];
        const [bx, by] = path[i + 1];
        const dx = bx - ax, dy = by - ay;
        const l2 = dx * dx + dy * dy || 1;
        const t = clamp01(((x - ax) * dx + (y - ay) * dy) / l2);
        const px = ax + dx * t - x, py = ay + dy * t - y;
        const d = px * px + py * py;
        if (d < best.d) best = { d, i, t };
      }
      return best;
    };

    const count = Math.round(lerp(700, 1600, clamp01((this.W * this.H) / (1200 * 800))));
    const weights = r.points.map((p) => 0.3 + p.shift);
    const wsum = weights.reduce((a, b) => a + b, 0);
    const gauss = () => Math.sqrt(-2 * Math.log(rand() + 1e-9)) * Math.cos(2 * Math.PI * rand());
    const particles: Particle[] = [];
    for (let k = 0; k < count; k++) {
      let x: number, y: number, color: Vec3, lift = 0;
      if (lit.length && rand() < 0.22) {
        const a = lit[Math.floor(rand() * lit.length)];
        x = a.s[0] + gauss() * unit * 0.04;
        y = a.s[1] + gauss() * unit * 0.04;
        color = a.c;
        lift = 0.35;
      } else {
        let pick = rand() * wsum;
        let i = 0;
        while (i < weights.length - 1 && (pick -= weights[i]) > 0) i++;
        x = pts[i][0] + gauss() * unit * 0.05;
        y = pts[i][1] + gauss() * unit * 0.05;
        color = colors[i];
      }
      const steps = 30 + Math.floor(rand() * 70);
      const dir = rand() < 0.5 ? 1 : -1;
      const pathXY: XY[] = [[x, y]];
      let c = color;
      for (let s = 0; s < steps; s++) {
        const near = nearestOnPath(x, y);
        const [ax, ay] = path[near.i];
        const [bx, by] = path[near.i + 1];
        let tx = bx - ax, ty = by - ay;
        const tl = Math.hypot(tx, ty) || 1;
        tx /= tl; ty /= tl;
        const d = Math.sqrt(near.d);
        const along = Math.exp(-d / (unit * 0.12));
        // 軌跡に近いほど軌跡に沿って流れる
        let vx = tx * along * dir;
        let vy = ty * along * dir;
        // 揺らぎ(値ノイズの角度)
        const ang = noise(x * fieldScale, y * fieldScale) * Math.PI * 4;
        vx += Math.cos(ang) * 0.7;
        vy += Math.sin(ang) * 0.7;
        // 照らされた概念のまわりを巡る
        for (const a of lit) {
          const ox = x - a.s[0], oy = y - a.s[1];
          const od = Math.hypot(ox, oy) || 1;
          const f = a.w * Math.exp(-od / (unit * 0.1));
          vx += (-oy / od) * f * 1.4 - (ox / od) * f * 0.25;
          vy += (ox / od) * f * 1.4 - (oy / od) * f * 0.25;
        }
        const vl = Math.hypot(vx, vy) || 1;
        x += (vx / vl) * unit * 0.004;
        y += (vy / vl) * unit * 0.004;
        pathXY.push([x, y]);
        if (lift === 0) {
          const a = colors[near.i], b = colors[Math.min(near.i + 1, colors.length - 1)];
          c = [lerp(a[0], b[0], near.t), lerp(a[1], b[1], near.t), lerp(a[2], b[2], near.t)];
        }
      }
      particles.push({ path: pathXY, color: c, lift });
    }
    this.particles = particles;
    this.actx.clearRect(0, 0, this.W, this.H);
    this.drawn = 0;
  }

  private paintParticles(upto: number) {
    const ctx = this.actx;
    ctx.globalCompositeOperation = 'lighter';
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    for (; this.drawn < upto && this.drawn < this.particles.length; this.drawn++) {
      const p = this.particles[this.drawn];
      ctx.strokeStyle = rgb(p.color, p.lift ? 0.07 : 0.085, p.lift);
      ctx.lineWidth = p.lift ? 1.1 : 1.4;
      ctx.beginPath();
      ctx.moveTo(...p.path[0]);
      for (let i = 1; i < p.path.length; i++) ctx.lineTo(...p.path[i]);
      ctx.stroke();
      // 粒子の出発点に小さな光の粒
      const [x, y] = p.path[0];
      ctx.fillStyle = rgb(p.color, 0.22, 0.4);
      ctx.fillRect(x - 0.6, y - 0.6, 1.2, 1.2);
    }
    ctx.globalCompositeOperation = 'source-over';
  }

  /** 完成形を描く(アニメーションの最後、画面の大きさが変わったとき、動きを減らす設定のとき) */
  private finish() {
    cancelAnimationFrame(this.raf);
    const r = this.reading!;
    this.setStage(4);
    this.prepareParticles();
    this.paintParticles(this.particles.length);
    const { full } = this.views();
    this.background(0.4);
    this.ctx.drawImage(this.art, 0, 0, this.W, this.H);
    // 思考の軌跡を、なめらかな発光する線として残す
    const pts = r.points.map((p) => this.toScreen(full, p.pos));
    const ctx = this.ctx;
    ctx.globalCompositeOperation = 'lighter';
    for (const [w, a] of [[6, 0.06], [2.5, 0.14], [1, 0.5]] as const) {
      for (let i = 1; i < pts.length; i++) {
        ctx.strokeStyle = rgb(r.points[i].color, a, 0.2);
        ctx.lineWidth = w;
        ctx.lineCap = 'round';
        ctx.beginPath();
        const p0 = pts[Math.max(i - 2, 0)], p1 = pts[i - 1], p2 = pts[i], p3 = pts[Math.min(i + 1, pts.length - 1)];
        ctx.moveTo(...p1);
        ctx.bezierCurveTo(p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6, p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6, p2[0], p2[1]);
        ctx.stroke();
      }
    }
    ctx.globalCompositeOperation = 'source-over';
    r.points.forEach((p, i) => {
      this.glow(pts[i], 4 + p.shift * 12, p.color, 0.45);
      ctx.fillStyle = rgb(p.color, 0.95, 0.35);
      ctx.beginPath();
      ctx.arc(pts[i][0], pts[i][1], 1.2 + p.shift * 1.8, 0, Math.PI * 2);
      ctx.fill();
    });
    this.drawAnchorsStatic(full);
  }

  private drawAnchorsStatic(cam: View) {
    const r = this.reading!;
    const ctx = this.ctx;
    const lit = r.top.slice(0, LIT);
    ctx.textBaseline = 'middle';
    r.anchors.forEach((a, j) => {
      const s = this.toScreen(cam, a.pos);
      const rank = lit.indexOf(j);
      if (rank < 0) {
        ctx.fillStyle = 'rgba(170, 186, 220, 0.18)';
        ctx.beginPath();
        ctx.arc(s[0], s[1], 1.5, 0, Math.PI * 2);
        ctx.fill();
        return;
      }
      this.glow(s, 26 - rank * 5, a.color, 0.5);
      this.glow(s, 9, [1, 0.96, 0.84], 0.6);
      this.label(a.word, s[0] + 16, s[1], `500 ${15 - rank}px ${SANS}`, 'rgba(255, 246, 222, 0.95)');
    });
  }
}

// 種から決まる2次元の値ノイズ(0〜1)
function valueNoise(seed: number) {
  const rand = rng(seed);
  const size = 256;
  const table = Float32Array.from({ length: size }, () => rand());
  const perm = Uint8Array.from({ length: size }, (_, i) => i);
  for (let i = size - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [perm[i], perm[j]] = [perm[j], perm[i]];
  }
  const at = (x: number, y: number) => table[perm[(perm[x & 255] + y) & 255]];
  const smooth = (t: number) => t * t * (3 - 2 * t);
  return (x: number, y: number) => {
    const xi = Math.floor(x), yi = Math.floor(y);
    const fx = smooth(x - xi), fy = smooth(y - yi);
    return lerp(lerp(at(xi, yi), at(xi + 1, yi), fx), lerp(at(xi, yi + 1), at(xi + 1, yi + 1), fx), fy);
  };
}
