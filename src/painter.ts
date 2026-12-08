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

const BG_TOP = '#0b0e15';
const BG_BOTTOM = '#040507';
const GRID = 'rgba(160, 180, 220, 0.07)';
const AXIS_TEXT = 'rgba(170, 186, 220, 0.38)';
/** 絵が完成してから文字を見せておく時間と、消していく時間(ミリ秒) */
const LABEL_HOLD = 2000;
const LABEL_FADE = 2500;
const MONO = 'ui-monospace, "SF Mono", "JetBrains Mono", Menlo, Consolas, "Hiragino Kaku Gothic ProN", "Hiragino Sans", "Noto Sans JP", "Yu Gothic", Meiryo, monospace';
const SANS = '"Hiragino Kaku Gothic ProN", "Hiragino Sans", "Noto Sans JP", "Yu Gothic", Meiryo, system-ui, sans-serif';

// 教えた言葉の名前と画家の印の色(lovenf.org の燐光の緑)。生まれ持った概念語の名前(白・淡い青)と見分けられるようにする
const MINE = (a: number) => `rgba(127, 232, 191, ${a})`;
const MINE_SOFT = (a: number) => `rgba(160, 236, 206, ${a})`;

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
  // 短い文章は全体で約2.4秒で読み終える。長い文章は少しずつ長く見せるが、どんなに長くても
  // 読む段階は12秒、意味の空間へ飛ぶ段階は9秒に収める(16k トークンで1分近く待たせないため)
  const read = Math.min(150, Math.min(12000, 2400 + n * 1.2) / n);
  const stagger = Math.min(120, Math.min(9000, 2200 + n) / n);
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
  /** 帯に使える高さ。長い文章で帯がこれより下に伸びるときは、読む位置に合わせて上へ送る */
  private stripMax = 0;
  /** 点が多いときに、名前や発光を付ける点(理解が大きく動いたもの)だけを選んでおく */
  private named = new Set<number>();
  private glowing = new Set<number>();
  /** 粒子の多さ(1 が基準) */
  private density = 1;
  /** 粒子をどの大きさの画面に合わせて作ったか(同じ大きさなら作り直さない) */
  private particleSize = '';
  /** 最後に描いた待ち画面の内容(大きさが変わったら描き直す) */
  private idleArgs: [string | undefined, number | undefined] = [undefined, undefined];
  /** 完成した絵の、文字のない状態の写しと、その上に名前を描く処理(完成後に文字を出し入れするのに使う) */
  private labelBase: HTMLCanvasElement | null = null;
  private labelDraw: (() => void)[] = [];
  /** いま描いている文字の濃さ(0〜1)と、文字を出しておくかどうか */
  private labelAlpha = 0;
  private labelsOn = false;
  /** 動きを減らす設定のときは、文字の出し入れも一瞬で切り替える */
  private instant = false;
  /** 文字を出しておくかどうかが変わったときに呼ぶ(画面のボタンの表示を合わせる) */
  onLabels: (shown: boolean) => void = () => {};
  /** 画家の印(7×7 のマスの濃さ)。言葉を教えた画家だけが、完成した絵の右上に押す */
  seal: number[] | null = null;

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
    // 大きさを変えると粒子を描いた絵も消えるので、描き直す
    this.drawn = 0;
    if (!this.reading) return this.idle(...this.idleArgs);
    // 大きさが変わったら、進行中なら位置を測り直し、完成後なら完成形を描き直す
    this.layoutStrip();
    if (this.stage === 4) this.finish('keep');
    else if (this.stage === 3) {
      this.prepareParticles();
      this.drawn = 0;
    }
  }

  /** まだ何も描いていないときの画面。message があれば準備の様子を、progress(0〜1)があれば進み具合の棒も出す */
  idle(message?: string, progress?: number) {
    this.reading = null;
    cancelAnimationFrame(this.raf);
    this.background(1);
    const ctx = this.ctx;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    const cx = this.W / 2;
    const cy = this.H / 2;
    if (message) {
      // 準備中: 大きな割合の数字と進み具合の棒で、ダウンロード中であることをはっきり見せる
      const pct = progress === undefined ? '' : `${Math.floor(progress * 100)}%`;
      if (pct) {
        ctx.fillStyle = 'rgba(236, 240, 250, 0.92)';
        ctx.font = `600 ${this.W < 480 ? 40 : 56}px ${SANS}`;
        ctx.fillText(pct, cx, cy - 34);
      }
      const bw = Math.min(420, this.W * 0.7);
      ctx.fillStyle = 'rgba(160, 180, 220, 0.18)';
      ctx.fillRect(cx - bw / 2, cy + 8, bw, 6);
      if (progress !== undefined) {
        ctx.fillStyle = '#91a7ff';
        ctx.fillRect(cx - bw / 2, cy + 8, bw * Math.min(1, Math.max(0, progress)), 6);
      }
      ctx.fillStyle = 'rgba(200, 212, 240, 0.75)';
      ctx.font = `${this.W < 480 ? 12 : 14}px ${SANS}`;
      // 長い説明は、最初の文(「。」まで)だけを絵の上に出す
      const line = message.split('。')[0];
      const words = this.W < 480 && line.length > 22 ? [line.slice(0, 22), line.slice(22)] : [line];
      words.forEach((l, i) => ctx.fillText(l, cx, cy + 40 + i * 20));
      ctx.fillStyle = 'rgba(200, 212, 240, 0.45)';
      ctx.font = `${this.W < 480 ? 11 : 12}px ${SANS}`;
      ctx.fillText('終わるまで「絵を創る」は押せません', cx, cy + 44 + words.length * 20);
    } else {
      ctx.fillStyle = 'rgba(200, 212, 240, 0.5)';
      ctx.font = `15px ${SANS}`;
      const lines = this.W < 480 ? ['ここに、AIが文章を読み', '理解していく過程が描かれます'] : ['ここに、AIが文章を読み、理解していく過程が描かれます'];
      lines.forEach((l, i) => ctx.fillText(l, cx, cy + (i - (lines.length - 1) / 2) * 24));
    }
    ctx.textAlign = 'left';
    this.idleArgs = [message, progress];
  }

  play(reading: Reading, seed: number, instant: boolean) {
    cancelAnimationFrame(this.raf);
    this.reading = reading;
    this.instant = instant;
    this.labelsOn = false;
    this.labelAlpha = 0;
    this.labelBase = null;
    this.seed = seed;
    this.tl = timeline(reading.points.length);
    const byShift = reading.points.map((p, i) => [p.shift, i] as const).sort((a, b) => b[0] - a[0] || a[1] - b[1]);
    this.named = new Set(byShift.slice(0, 60).map(([, i]) => i));
    this.glowing = new Set(byShift.slice(0, 300).map(([, i]) => i));
    this.particles = [];
    this.particleSize = '';
    this.viewCache = null;
    this.drawn = 0;
    this.stage = -1;
    this.actx.clearRect(0, 0, this.W, this.H);
    this.layoutStrip();
    if (instant) return this.finish('keep');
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

  /** 毎フレーム計算し直さないよう、絵と画面の大きさが同じあいだは同じ視野を使う */
  private viewCache: { key: string; full: View; traj: View } | null = null;

  private views() {
    const r = this.reading!;
    const key = `${this.W}x${this.H}:${this.stripPos.length}:${this.stripFont}`;
    if (this.viewCache?.key === key) return this.viewCache;
    // 余白は名前を置くために取るが、長い文章(200 トークン以上)では絵を画面いっぱいに広げるため、少しずつ狭くする
    // (完成した絵からは名前が消えるので、余白は要らなくなる)
    const wide = clamp01((r.points.length - 200) / 1800);
    const pad = Math.max(lerp(36, 14, wide), Math.min(this.W, this.H) * lerp(0.09, 0.035, wide));
    // 全体の視野は、絵に見えるものに合わせる: 理解の軌跡、光らせる概念と思い浮かべた概念、いま読んでいる所。
    // いま読んでいる所と理解は、点が多ければ両端の 1% ずつを外れ値として除く(数個の飛び離れた点のために全体が縮まないように)。
    // 理解の読みはじめは数トークンだけの意味なので、落ち着いた先から遠く離れていることが多い(走れメロスの全文で確かめた)。
    // 思い浮かべなかった概念は淡い点なので、画面の外に出てもよい
    const lit = r.top.slice(0, r.lit);
    const shown = r.anchors.filter((_, j) => lit.includes(j) || r.imagined.includes(j)).map((a) => a.pos);
    const local = r.points.map((p) => p.pos);
    const trimmed = (pts: XY[]): XY[] => {
      if (pts.length < 200) return pts;
      const xs = pts.map((p) => p[0]).sort((a, b) => a - b);
      const ys = pts.map((p) => p[1]).sort((a, b) => a - b);
      const at = (s: number[], q: number) => s[Math.floor(q * (s.length - 1))];
      return [[at(xs, 0.01), at(ys, 0.01)], [at(xs, 0.99), at(ys, 0.99)]];
    };
    const understand = trimmed(r.points.map((p) => p.understand));
    const full = this.fit([...trimmed(local), ...understand, ...shown], pad);
    // 「読む」の帯と重ならないよう、帯の高さだけ上を空ける
    const stripBottom = this.stripPos.length ? Math.min(this.stripPos[this.stripPos.length - 1][1], this.stripMax) + this.stripFont : 0;
    const traj = this.fit([...trimmed(local), ...understand], pad * 1.6, stripBottom);
    // 寄りすぎると点の散らばりが誇張されるので、全体表示の3倍までに留める
    if (traj.scale > full.scale * 3) {
      traj.cy -= (stripBottom / 2) * (1 / traj.scale - 1 / (full.scale * 3));
      traj.scale = full.scale * 3;
    }
    this.viewCache = { key, full, traj };
    return this.viewCache;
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
    const pad = this.W < 480 ? 16 : 28;
    this.stripMax = this.H * 0.42;
    // 長い文章は、帯が画面の上 4 割に収まるまで文字を小さくする(8px より小さくはしない)
    ctx.font = `100px ${MONO}`;
    const widths = r.points.map((p) => ctx.measureText(p.token).width / 100);
    const layout = (font: number) => {
      const gap = font * 0.18;
      const lineH = font * 1.7;
      let x = pad;
      let y = pad + font;
      return widths.map((w0) => {
        const w = w0 * font;
        if (x + w > this.W - pad && x > pad) {
          x = pad;
          y += lineH;
        }
        const pos: XY = [x, y];
        x += w + gap;
        return pos;
      });
    };
    let font = this.W < 480 ? 17 : 21;
    let pos = layout(font);
    while (font > 8 && pos[pos.length - 1][1] > this.stripMax) {
      font = Math.max(8, font * 0.88);
      pos = layout(font);
    }
    this.stripFont = font;
    this.stripPos = pos;
  }

  /** 帯を上へ送る量。読んでいる位置(i 番目)が、帯に使える高さに収まるようにする */
  private stripShift(i: number): number {
    const last = this.stripPos.length - 1;
    return Math.max(0, this.stripPos[Math.min(Math.max(i, 0), last)][1] - this.stripMax);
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
      this.finish('fade');
      return false;
    }

    const cam = this.camera(t);
    const screen = r.points.map((p) => this.toScreen(cam, p.pos));
    const shift = this.stripShift(t < tl.d1 ? Math.floor(t / tl.read) : n - 1);
    const strip = (i: number): XY => [this.stripPos[i][0], this.stripPos[i][1] - shift];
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
      const from = strip(i);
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
        ctx.strokeStyle = rgb(c, 0.4 * lerp(1, 0.25, 1 - fadeLate));
        ctx.lineWidth = 1;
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
        if (this.glowing.has(i)) this.glow(cur[i], rad * 3.2, p.color, 0.35 * ease(a) * Math.max(0.3, Math.min(1, Math.sqrt(64 / n))));
        ctx.fillStyle = rgb(p.color, 1, 0.25);
        ctx.beginPath();
        ctx.arc(cur[i][0], cur[i][1], Math.max(0.5, rad * 0.55), 0, Math.PI * 2);
        ctx.fill();
        if (a >= 1 && fadeLate > 0 && this.named.has(i)) {
          ctx.fillStyle = `rgba(214, 224, 246, ${0.75 * fadeLate * (t3 >= 0 ? lerp(1, 0.45, clamp01(t3 / 1200)) : 1)})`;
          ctx.font = `12px ${SANS}`;
          ctx.textBaseline = 'middle';
          ctx.fillText(p.token, cur[i][0] + rad * 0.7 + 4, cur[i][1] - 1);
        }
      }
    }

    // 理解の軌跡: 点が空間に着くたびに、先頭から読んだ文章全体の位置が少しずつ伸びていく(読むほど落ち着いていく)
    if (t2 >= 0) {
      const u = r.points.map((p) => this.toScreen(cam, p.understand));
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      let head = -1;
      for (let i = 0; i < n; i++) {
        if (arrived(i) < 0.6) break;
        head = i;
        if (i === 0) continue;
        ctx.strokeStyle = rgb(r.points[i].uColor, 0.85 * lerp(0.5, 1, fadeLate), 0.35);
        ctx.lineWidth = 2.4;
        ctx.beginPath();
        ctx.moveTo(...u[i - 1]);
        ctx.lineTo(...u[i]);
        ctx.stroke();
      }
      if (head >= 0) {
        this.glow(u[head], 18, r.points[head].uColor, 0.6 * fadeLate);
        this.glow(u[head], 6, [1, 0.96, 0.84], 0.8 * fadeLate);
      }
    }

    // 読む: トークンが1つずつ現れる帯。空間へ飛び立ったものから消えていく
    ctx.font = `${this.stripFont}px ${MONO}`;
    ctx.textBaseline = 'alphabetic';
    for (let i = 0; i < n; i++) {
      const appear = clamp01((t - i * tl.read) / 260);
      if (appear <= 0) break;
      const fly = t2 >= 0 ? arrived(i) : 0;
      if (fly >= 1) continue;
      const [x, y] = fly > 0 ? cur[i] : strip(i);
      if (y < -this.stripFont || y > this.H + this.stripFont) continue;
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

  private background(gridAlpha: number, axisText = true) {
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
    ctx.globalAlpha = 1;
    if (axisText) this.axisText(gridAlpha);
  }

  // 座標軸の名前
  private axisText(alpha: number) {
    const { ctx, W, H } = this;
    ctx.globalAlpha = alpha;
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
    // 置き場所(labelPlacer)は文字の左端を返すので、左揃えで描く
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.lineJoin = 'round';
    ctx.lineWidth = 4;
    ctx.strokeStyle = 'rgba(9, 15, 27, 0.75)';
    ctx.strokeText(text, x, y);
    ctx.fillStyle = fill;
    ctx.fillText(text, x, y);
  }

  /**
   * 文字が重ならないように置き場所を決める。点の右・左・上・下の順に試し、どこも塞がっていれば
   * force のときだけ右に重ねて置き、そうでなければ置かない(null)
   */
  private labelPlacer() {
    const boxes: [number, number, number, number][] = [];
    return (text: string, x: number, y: number, font: string, size: number, gap: number, force: boolean): XY | null => {
      this.ctx.font = font;
      const w = this.ctx.measureText(text).width;
      const h = size * 1.15;
      const tries: XY[] = [
        [x + gap, y],
        [x - gap - w, y],
        [x - w / 2, y - gap - h / 2],
        [x - w / 2, y + gap + h / 2],
      ];
      for (const [lx, ly] of tries) {
        const box: [number, number, number, number] = [lx - 2, ly - h / 2, lx + w + 2, ly + h / 2];
        if (box[0] < 4 || box[2] > this.W - 4 || box[1] < 4 || box[3] > this.H - 4) continue;
        if (boxes.some((b) => b[0] < box[2] && box[0] < b[2] && b[1] < box[3] && box[1] < b[3])) continue;
        boxes.push(box);
        return [lx, ly];
      }
      if (!force) return null;
      const lx = Math.min(x + gap, this.W - w - 6);
      boxes.push([lx - 2, y - h / 2, lx + w + 2, y + h / 2]);
      return [lx, y];
    };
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
    const lit = r.top.slice(0, r.lit);
    const sentence = this.toScreen(cam, r.points[r.points.length - 1].understand);
    const maxDwell = Math.max(1, ...r.anchors.map((a) => a.dwell));
    const place = this.labelPlacer();
    ctx.textBaseline = 'middle';
    // 先に光る概念の名前を置き、残りの場所に思い浮かべた概念の名前を置く
    const order = [...lit, ...r.imagined.filter((j) => !lit.includes(j)), ...r.anchors.map((_, j) => j).filter((j) => !lit.includes(j) && !r.imagined.includes(j))];
    for (const j of order) {
      const a = r.anchors[j];
      const s = this.toScreen(cam, a.pos);
      const rank = lit.indexOf(j);
      const seen = r.imagined.indexOf(j);
      const base = ease(appear) * lerp(1, 0.35, settle);
      if (rank >= 0) {
        const on = ease(light);
        if (on > 0) {
          // 文章全体(理解の軌跡の終点)から、近いと判断した概念へ線を引く
          ctx.setLineDash([3, 5]);
          ctx.strokeStyle = `rgba(255, 244, 214, ${0.45 * on * (1 - settle) * (1 - rank * 0.15)})`;
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(...sentence);
          ctx.lineTo(...s);
          ctx.stroke();
          ctx.setLineDash([]);
          const pulse = 1 + 0.08 * Math.sin(performance.now() / 380 + j);
          this.glow(s, (26 - rank * 4) * on * pulse, a.color, 0.55 * on);
          this.glow(s, 10 * on, [1, 0.96, 0.84], 0.7 * on);
        }
        ctx.fillStyle = `rgba(255, 246, 222, ${Math.max(base * 0.5, on)})`;
        ctx.beginPath();
        ctx.arc(s[0], s[1], lerp(2, 3.5, on), 0, Math.PI * 2);
        ctx.fill();
        const size = Math.round(lerp(12, 16 - rank * 0.6, on));
        const font = `500 ${size}px ${SANS}`;
        const at = place(a.word, s[0], s[1], font, size, lerp(7, 16, on), true)!;
        const alpha = Math.max(base * 0.45, on * lerp(1, 0.85, settle));
        this.label(a.word, at[0], at[1], font, a.mine ? MINE(alpha) : `rgba(255, 246, 222, ${alpha})`);
      } else if (seen >= 0) {
        // 読みながら思い浮かべた概念は、思い浮かべた順に少しずつ灯る。長く思い浮かべたものほど大きく光る
        const on = ease(clamp01(light * 1.6 - (seen / Math.max(1, r.imagined.length)) * 0.6));
        const strength = 0.35 + 0.65 * (a.dwell / maxDwell);
        if (on > 0) this.glow(s, (8 + 12 * strength) * on, a.color, 0.45 * on * strength);
        ctx.fillStyle = `rgba(226, 232, 250, ${Math.max(0.5 * base, 0.85 * on)})`;
        ctx.beginPath();
        ctx.arc(s[0], s[1], lerp(2, 2.6, on), 0, Math.PI * 2);
        ctx.fill();
        const size = Math.round(11 + strength * 2);
        const font = `${size}px ${SANS}`;
        const at = place(a.word, s[0], s[1], font, size, 7, false);
        const alpha = Math.max(0.42 * base, 0.85 * on * lerp(1, 0.8, settle));
        if (at) this.label(a.word, at[0], at[1], font, a.mine ? MINE_SOFT(alpha) : `rgba(214, 224, 246, ${alpha})`);
      } else {
        ctx.fillStyle = `rgba(170, 186, 220, ${0.5 * base})`;
        ctx.beginPath();
        ctx.arc(s[0], s[1], 2, 0, Math.PI * 2);
        ctx.fill();
        // 思い浮かべなかった概念は、場所が空いていれば淡く名前を出す(定着していくと消す)
        if (settle < 1) {
          const font = `11px ${SANS}`;
          const at = place(a.word, s[0], s[1], font, 11, 6, false);
          if (at) {
            ctx.font = font;
            ctx.fillStyle = a.mine ? MINE_SOFT(0.4 * base * (1 - settle)) : `rgba(170, 186, 220, ${0.36 * base * (1 - settle)})`;
            ctx.fillText(a.word, at[0], at[1]);
          }
        }
      }
    }
  }

  // ---- 絵として定着 ----

  // 粒子の流れの場: いま読んでいる所の軌跡に沿って流れ、光った概念と思い浮かべた概念のまわりを巡り、ゆるやかな揺らぎが加わる。
  // 長い文章ほど思い浮かべた概念が増え、軌跡も意味の空間を広く巡るので、流れの形が文章ごとに大きく変わる
  private prepareParticles() {
    const r = this.reading!;
    const { full } = this.views();
    const rand = rng(this.seed);
    const pts = r.points.map((p) => this.toScreen(full, p.pos));
    // 流れの道筋には、点が多ければ間引いたもの(最大約1500点)を使う。道筋の細部は流れにほとんど効かず、
    // 間引かないと長い文章で粒子を作るのに数秒かかる
    const stride = Math.max(1, Math.ceil(pts.length / 1500));
    const keep = pts.map((_, i) => i).filter((i) => i % stride === 0 || i === pts.length - 1);
    const flow = keep.map((i) => pts[i]);
    const main = r.top.slice(0, r.lit);
    const maxDwell = Math.max(1, ...r.anchors.map((a) => a.dwell));
    const attract = (j: number, w: number, reach: number) => ({ s: this.toScreen(full, r.anchors[j].pos), c: r.anchors[j].color, w, reach, dwell: r.anchors[j].dwell });
    const lit = main.map((j, rank) => attract(j, 1 - rank * 0.1, 0.1));
    const seen = r.imagined.filter((j) => !main.includes(j)).map((j) => attract(j, 0.3 + 0.5 * (r.anchors[j].dwell / maxDwell), 0.065));
    const attractors = [...lit, ...seen];
    const seenSum = seen.reduce((a, b) => a + b.dwell, 0);
    const unit = Math.min(this.W, this.H);
    const noise = valueNoise(this.seed ^ 0x9e3779b9);
    const fieldScale = 2.2 / unit;

    // 点が1つしか無いときも流れが作れるように、軌跡を最低2点にする
    const path = flow.length > 1 ? flow : [flow[0], [flow[0][0] + 1, flow[0][1]] as XY];
    const colors = r.points.map((p) => p.color);
    const flowColors = keep.map((i) => colors[i]);
    const segment = (i: number, x: number, y: number) => {
      const [ax, ay] = path[i];
      const [bx, by] = path[i + 1];
      const dx = bx - ax, dy = by - ay;
      const l2 = dx * dx + dy * dy || 1;
      const t = clamp01(((x - ax) * dx + (y - ay) * dy) / l2);
      const px = ax + dx * t - x, py = ay + dy * t - y;
      return { d: px * px + py * py, i, t };
    };
    // 点が多いときは、線分を格子に振り分けておき、近くの升目だけを調べる。
    // 遠くの線分は流れにほとんど効かないので(along が 0 に近づく)、近くに無ければ一番近い点として扱わない
    const cell = unit * 0.06;
    const grid = new Map<number, number[]>();
    const key = (cx: number, cy: number) => cx * 73856093 + cy * 19349663;
    if (path.length > 200) {
      for (let i = 0; i < path.length - 1; i++) {
        const [ax, ay] = path[i];
        const [bx, by] = path[i + 1];
        for (let cx = Math.floor(Math.min(ax, bx) / cell); cx <= Math.floor(Math.max(ax, bx) / cell); cx++)
          for (let cy = Math.floor(Math.min(ay, by) / cell); cy <= Math.floor(Math.max(ay, by) / cell); cy++) {
            const k = key(cx, cy);
            const list = grid.get(k);
            if (list) list.push(i);
            else grid.set(k, [i]);
          }
      }
    }
    let lastNear = { d: Infinity, i: 0, t: 0 };
    const nearestByGrid = (x: number, y: number) => {
      const gx = Math.floor(x / cell), gy = Math.floor(y / cell);
      let best = { d: Infinity, i: lastNear.i, t: lastNear.t };
      for (let ring = 0; ring <= 4; ring++) {
        for (let cx = gx - ring; cx <= gx + ring; cx++)
          for (let cy = gy - ring; cy <= gy + ring; cy++) {
            if (Math.max(Math.abs(cx - gx), Math.abs(cy - gy)) !== ring) continue;
            for (const i of grid.get(key(cx, cy)) ?? []) {
              const s = segment(i, x, y);
              if (s.d < best.d || (s.d === best.d && i < best.i)) best = s;
            }
          }
        // 見つかった升目の1つ外側までは調べる(升目の角の方が近いことがある)
        if (best.d < Infinity && (ring + 1) * cell > Math.sqrt(best.d)) break;
      }
      if (best.d === Infinity) best.d = (5 * cell) ** 2;
      return (lastNear = best);
    };
    const nearestOnPath = (x: number, y: number) => {
      if (path.length > 200) return nearestByGrid(x, y);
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

    // 長い文章ほど粒子を増やして、細かく込み入った絵にする(64トークン以下は従来どおり、最大5倍)
    this.density = Math.min(5, Math.max(1, Math.sqrt(r.points.length / 64)));
    const count = Math.round(lerp(700, 1600, clamp01((this.W * this.H) / (1200 * 800))) * this.density);
    const weights = r.points.map((p) => 0.3 + p.shift);
    const wsum = weights.reduce((a, b) => a + b, 0);
    const cumulative: number[] = [];
    weights.reduce((acc, w, i) => (cumulative[i] = acc + w), 0);
    const gauss = () => Math.sqrt(-2 * Math.log(rand() + 1e-9)) * Math.cos(2 * Math.PI * rand());
    const particles: Particle[] = [];
    for (let k = 0; k < count; k++) {
      let x: number, y: number, color: Vec3, lift = 0;
      const roll = rand();
      if (lit.length && roll < 0.18) {
        const a = lit[Math.floor(rand() * lit.length)];
        x = a.s[0] + gauss() * unit * 0.04;
        y = a.s[1] + gauss() * unit * 0.04;
        color = a.c;
        lift = 0.35;
      } else if (seen.length && roll < 0.4) {
        // 長く思い浮かべた概念ほど多くの粒子を出す
        let pick = rand() * seenSum;
        let a = seen[0];
        for (const s of seen) if ((pick -= s.dwell) <= 0) {
          a = s;
          break;
        }
        x = a.s[0] + gauss() * unit * 0.03;
        y = a.s[1] + gauss() * unit * 0.03;
        color = a.c;
        lift = 0.2;
      } else {
        // 重みの累積和を二分探索して、理解が大きく動いた点ほど多くの粒子を出す
        const pick = rand() * wsum;
        let lo = 0, hi = weights.length - 1;
        while (lo < hi) {
          const mid = (lo + hi) >> 1;
          if (cumulative[mid] < pick) lo = mid + 1;
          else hi = mid;
        }
        const i = lo;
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
        for (const a of attractors) {
          const ox = x - a.s[0], oy = y - a.s[1];
          const od = Math.hypot(ox, oy) || 1;
          const f = a.w * Math.exp(-od / (unit * a.reach));
          vx += (-oy / od) * f * 1.4 - (ox / od) * f * 0.25;
          vy += (ox / od) * f * 1.4 - (oy / od) * f * 0.25;
        }
        const vl = Math.hypot(vx, vy) || 1;
        x += (vx / vl) * unit * 0.004;
        y += (vy / vl) * unit * 0.004;
        pathXY.push([x, y]);
        if (lift === 0) {
          const a = flowColors[near.i], b = flowColors[Math.min(near.i + 1, flowColors.length - 1)];
          c = [lerp(a[0], b[0], near.t), lerp(a[1], b[1], near.t), lerp(a[2], b[2], near.t)];
        }
      }
      particles.push({ path: pathXY, color: c, lift });
    }
    this.particles = particles;
    this.particleSize = `${this.W}x${this.H}`;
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
      // 粒子が多いときは1本ずつを淡くして、重なりで白く飛ばないようにする
      const fade = 1 / Math.sqrt(this.density);
      ctx.strokeStyle = rgb(p.color, (p.lift ? 0.07 : 0.085) * fade, p.lift);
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

  /** 絵が完成しているか(保存できるか) */
  get finished(): boolean {
    return !!this.reading && this.stage === 4;
  }

  /**
   * 完成した絵(文字なし)を、画面に出しているものより細かい PNG にする。見た目は画面と同じで、
   * 長い辺がおよそ 4096 ピクセルになるまで細かくする(大きすぎる Canvas は作れない端末があるので、それ以上にはしない)
   */
  snapshot(): Promise<Blob | null> {
    if (!this.finished) return Promise.resolve(null);
    const scale = Math.max(this.dpr, Math.min(4, 4096 / Math.max(this.W, this.H)));
    const keep = { canvas: this.canvas, ctx: this.ctx, art: this.art, actx: this.actx };
    const out = document.createElement('canvas');
    const art = document.createElement('canvas');
    for (const c of [out, art]) {
      c.width = Math.round(this.W * scale);
      c.height = Math.round(this.H * scale);
    }
    this.canvas = out;
    this.ctx = out.getContext('2d')!;
    this.art = art;
    this.actx = art.getContext('2d')!;
    this.ctx.setTransform(scale, 0, 0, scale, 0, 0);
    this.actx.setTransform(scale, 0, 0, scale, 0, 0);
    this.drawn = 0;
    try {
      this.finish('plain');
    } finally {
      Object.assign(this, keep);
      // 画面の粒子の絵はそのまま残っている。文字が消えている途中なら、消し終えた形に描き直す
      this.drawn = this.particles.length;
      this.finish('keep');
    }
    return new Promise((resolve) => out.toBlob(resolve, 'image/png'));
  }

  /** 文字を出しているか */
  get labelsShown(): boolean {
    return this.labelsOn;
  }

  /** 完成した絵の上に、概念の名前と軸の名前を出す・消す */
  setLabels(on: boolean) {
    if (!this.finished || !this.labelBase) return;
    this.labelsOn = on;
    this.onLabels(on);
    this.fadeLabels(on ? 1 : 0, 0, this.instant ? 0 : 350);
  }

  /**
   * 完成形を描く(アニメーションの最後、画面の大きさが変わったとき、動きを減らす設定のとき)。
   * 完成した絵には文字を残さない。fade のときは、概念の名前と軸の名前をしばらく見せてから消していく。
   * keep のときは、利用者が文字を出していればそのまま出す。plain は保存用で、文字を描かない
   */
  private finish(mode: 'fade' | 'keep' | 'plain' = 'keep') {
    cancelAnimationFrame(this.raf);
    const r = this.reading!;
    this.setStage(4);
    // アニメーションの最後なら、もう作ってある粒子の残りを描き足すだけにする
    if (!this.particles.length || this.particleSize !== `${this.W}x${this.H}`) this.prepareParticles();
    this.paintParticles(this.particles.length);
    const { full } = this.views();
    this.background(0.4, false);
    this.ctx.drawImage(this.art, 0, 0, this.W, this.H);
    const ctx = this.ctx;
    const n = r.points.length;
    // 点が多いと発光が重なって白く飛ぶので、64 点を超えたら点の数の平方根に反比例して淡くする
    const thin = Math.max(0.2, Math.min(1, Math.sqrt(64 / n)));
    const smooth = (pts: XY[], i: number) => {
      const p0 = pts[Math.max(i - 2, 0)], p1 = pts[i - 1], p2 = pts[i], p3 = pts[Math.min(i + 1, pts.length - 1)];
      ctx.beginPath();
      ctx.moveTo(...p1);
      ctx.bezierCurveTo(p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6, p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6, p2[0], p2[1]);
      ctx.stroke();
    };
    ctx.globalCompositeOperation = 'lighter';
    ctx.lineCap = 'round';
    // いま読んでいる所の軌跡: 意味の空間を巡った跡として細く残す
    const local = r.points.map((p) => this.toScreen(full, p.pos));
    for (let i = 1; i < n; i++) {
      // 何万本もの線が重なって白く飛ばないよう、点の数の平方根に反比例して淡くする
      ctx.strokeStyle = rgb(r.points[i].color, 0.22 * Math.max(0.04, Math.min(1, Math.sqrt(64 / n))), 0.1);
      ctx.lineWidth = 1;
      smooth(local, i);
    }
    r.points.forEach((p, i) => {
      // 点が何万もあると重なって白く飛ぶので、1000 点を超えたら点の数の平方根に反比例して淡くする
      ctx.fillStyle = rgb(p.color, 0.6 * Math.max(0.15, Math.min(1, Math.sqrt(1000 / n))), 0.3);
      ctx.fillRect(local[i][0] - 0.8, local[i][1] - 0.8, 1.6, 1.6);
    });
    // 理解の軌跡: なめらかな発光する線として残す
    const u = r.points.map((p) => this.toScreen(full, p.understand));
    // 長い文章の理解はほとんど同じ所に留まり、何千本もの線が重なって白く飛ぶ。そこで線は最大約1500点を
    // 等間隔に選んで結び、点の数に応じて淡くする(理解はなめらかに動くので、間引いても形は変わらない)
    const stride = Math.max(1, Math.ceil(n / 1500));
    const pick = r.points.map((_, i) => i).filter((i) => i % stride === 0 || i === n - 1);
    const us = pick.map((i) => u[i]);
    const ua = Math.max(0.2, Math.min(1, Math.sqrt(64 / pick.length)));
    for (const [w, a] of [[7, 0.07], [3, 0.16], [1.2, 0.6]] as const) {
      for (let k = 1; k < us.length; k++) {
        ctx.strokeStyle = rgb(r.points[pick[k]].uColor, a * ua, 0.25);
        ctx.lineWidth = w;
        smooth(us, k);
      }
    }
    ctx.globalCompositeOperation = 'source-over';
    r.points.forEach((p, i) => {
      if (!this.glowing.has(i)) return;
      this.glow(u[i], 4 + p.shift * 12, p.uColor, 0.45 * thin);
      ctx.fillStyle = rgb(p.uColor, 0.95, 0.35);
      ctx.beginPath();
      ctx.arc(u[i][0], u[i][1], 1.2 + p.shift * 1.8, 0, Math.PI * 2);
      ctx.fill();
    });
    const labels = this.drawAnchorsStatic(full);
    this.drawSeal();
    if (mode === 'plain') return;
    // 文字のない絵を取っておき、文字はその上に重ねて描く(あとから出し入れできるように)
    const base = document.createElement('canvas');
    base.width = this.canvas.width;
    base.height = this.canvas.height;
    base.getContext('2d')!.drawImage(this.canvas, 0, 0);
    this.labelBase = base;
    this.labelDraw = labels;
    if (mode === 'keep') {
      this.labelAlpha = this.labelsOn ? 1 : 0;
      this.renderLabels(this.labelAlpha);
      return;
    }
    // 名前をしばらく見せてから消していく。消し始めたら、文字は「消した」状態とみなす
    this.labelsOn = true;
    this.onLabels(true);
    this.labelAlpha = 1;
    this.fadeLabels(0, LABEL_HOLD, LABEL_FADE, () => {
      this.labelsOn = false;
      this.onLabels(false);
    });
  }

  /** 文字のない絵の上に、濃さ a で文字を重ねる */
  private renderLabels(a: number) {
    const ctx = this.ctx;
    ctx.save();
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.drawImage(this.labelBase!, 0, 0);
    ctx.restore();
    if (a <= 0) return;
    ctx.globalAlpha = a;
    this.labelDraw.forEach((draw) => draw());
    ctx.globalAlpha = 1;
    this.axisText(0.4 * a);
  }

  /** 文字の濃さを、delay ミリ秒待ってから duration ミリ秒かけて target にする。待ち終えたら onStart を呼ぶ */
  private fadeLabels(target: number, delay: number, duration: number, onStart?: () => void) {
    cancelAnimationFrame(this.raf);
    const from = this.labelAlpha;
    const start = performance.now();
    let started = false;
    const step = (now: number) => {
      const t = now - start - delay;
      if (t >= 0 && !started) {
        started = true;
        onStart?.();
      }
      const k = duration > 0 ? ease(clamp01(t / duration)) : t >= 0 ? 1 : 0;
      this.labelAlpha = from + (target - from) * k;
      this.renderLabels(this.labelAlpha);
      if (t < duration) this.raf = requestAnimationFrame(step);
    };
    step(start);
  }

  /**
   * 画家の印を、完成した絵の右上に押す(書の引首印の位置。右下と左下は軸の名前と画面のボタンが使う)。
   * 文字とは別に絵の一部として描くので、文字を消しても、保存する画像にも残る
   */
  private drawSeal() {
    const cells = this.seal;
    if (!cells) return;
    const ctx = this.ctx;
    const k = Math.round(Math.sqrt(cells.length));
    const size = this.W < 480 ? 22 : 28;
    const x = this.W - size - 12;
    const y = 12;
    const pad = size * 0.22;
    const cell = (size - pad * 2) / k;
    ctx.save();
    ctx.fillStyle = 'rgba(4, 5, 7, 0.55)';
    ctx.strokeStyle = MINE(0.7);
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect(x + 0.5, y + 0.5, size - 1, size - 1, size * 0.16);
    ctx.fill();
    ctx.stroke();
    cells.forEach((a, i) => {
      if (!a) return;
      ctx.fillStyle = MINE(0.85 * a);
      ctx.fillRect(x + pad + (i % k) * cell + 0.3, y + pad + Math.floor(i / k) * cell + 0.3, cell - 0.6, cell - 0.6);
    });
    ctx.restore();
  }

  /** 概念の光と点を描き、名前を描く処理を返す(名前は完成後に消すので、光とは分けておく) */
  private drawAnchorsStatic(cam: View): (() => void)[] {
    const labels: (() => void)[] = [];
    const r = this.reading!;
    const ctx = this.ctx;
    const lit = r.top.slice(0, r.lit);
    const maxDwell = Math.max(1, ...r.anchors.map((a) => a.dwell));
    const place = this.labelPlacer();
    ctx.textBaseline = 'middle';
    const order = [...lit, ...r.imagined.filter((j) => !lit.includes(j))];
    r.anchors.forEach((a, j) => {
      if (order.includes(j)) return;
      const s = this.toScreen(cam, a.pos);
      ctx.fillStyle = 'rgba(170, 186, 220, 0.18)';
      ctx.beginPath();
      ctx.arc(s[0], s[1], 1.5, 0, Math.PI * 2);
      ctx.fill();
    });
    for (const j of order) {
      const a = r.anchors[j];
      const s = this.toScreen(cam, a.pos);
      const rank = lit.indexOf(j);
      if (rank >= 0) {
        this.glow(s, 26 - rank * 4, a.color, 0.5);
        this.glow(s, 9, [1, 0.96, 0.84], 0.6);
        const size = Math.round(15 - rank * 0.6);
        const font = `500 ${size}px ${SANS}`;
        const at = place(a.word, s[0], s[1], font, size, 16, true)!;
        labels.push(() => this.label(a.word, at[0], at[1], font, a.mine ? MINE(0.95) : 'rgba(255, 246, 222, 0.95)'));
      } else {
        const strength = 0.35 + 0.65 * (a.dwell / maxDwell);
        this.glow(s, 8 + 12 * strength, a.color, 0.4 * strength);
        ctx.fillStyle = 'rgba(226, 232, 250, 0.8)';
        ctx.beginPath();
        ctx.arc(s[0], s[1], 2.2, 0, Math.PI * 2);
        ctx.fill();
        const size = Math.round(11 + strength * 2);
        const font = `${size}px ${SANS}`;
        const at = place(a.word, s[0], s[1], font, size, 7, false);
        if (at) labels.push(() => this.label(a.word, at[0], at[1], font, a.mine ? MINE_SOFT(0.85) : 'rgba(214, 224, 246, 0.82)'));
      }
    }
    return labels;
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
