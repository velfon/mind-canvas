// モデルが返したベクトルから、絵に必要なもの(2次元の位置・色・解釈)を決定的に計算する。
import { CONCEPTS } from './concepts';

export type Vec3 = [number, number, number];

export interface Point {
  token: string;
  pos: [number, number];
  color: Vec3;
  /** このトークンを読んだことで理解がどれだけ動いたか(0〜1、文章内で正規化) */
  shift: number;
  /** この時点で最も近い概念の番号 */
  nearest: number;
}

export interface Anchor {
  word: string;
  pos: [number, number];
  color: Vec3;
  /** 文章全体との近さ(概念語の平均を引いたコサイン類似度から、参照文との近さの半分を差し引いたもの) */
  score: number;
}

export interface Reading {
  points: Point[];
  anchors: Anchor[];
  /** 文章全体に近い概念の番号(近い順) */
  top: number[];
  /** 読み進める間に、最も近い概念がどう移ったか(連続する重複を除いた順) */
  drift: number[];
}

const dot = (a: Float32Array, b: Float32Array) => {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
};

function normalize(v: Float32Array): Float32Array {
  const n = Math.sqrt(dot(v, v)) || 1;
  return v.map((x) => x / n);
}

// どの文章の埋め込みも互いにかなり似ている(コサイン類似度 0.8 前後)ので、
// 概念語の平均ベクトルを引いてから比べ、違いの部分だけで類似度を測る
function centerer(anchors: Float32Array[]) {
  const D = anchors[0].length;
  const mu = new Float32Array(D);
  for (const a of anchors) for (let k = 0; k < D; k++) mu[k] += a[k] / anchors.length;
  return (v: Float32Array) => normalize(v.map((x, k) => x - mu[k]));
}

// 主成分分析。次元(384)より点の数(100未満)が少ないので、グラム行列の固有ベクトルを冪乗法で求める。
// 初期値を固定し、符号も決まった規則で揃えるので、同じ入力からは必ず同じ結果になる。
function pca(rows: Float32Array[], k: number): number[][] {
  const n = rows.length;
  const D = rows[0].length;
  const mean = new Float32Array(D);
  for (const r of rows) for (let j = 0; j < D; j++) mean[j] += r[j] / n;
  const X = rows.map((r) => r.map((x, j) => x - mean[j]));
  const G = X.map((a) => X.map((b) => dot(a, b)));
  const comps: number[][] = [];
  for (let c = 0; c < k; c++) {
    let v = Array.from({ length: n }, (_, i) => 1 + Math.sin(i * 1.7 + c * 2.3));
    let lambda = 0;
    for (let it = 0; it < 300; it++) {
      const w = G.map((row) => row.reduce((s, g, j) => s + g * v[j], 0));
      // 求め済みの成分を取り除く(デフレーション)
      for (const u of comps) {
        const p = w.reduce((s, x, i) => s + x * u[i], 0);
        for (let i = 0; i < n; i++) w[i] -= p * u[i];
      }
      lambda = Math.sqrt(w.reduce((s, x) => s + x * x, 0)) || 1;
      v = w.map((x) => x / lambda);
    }
    // 符号の向き: 絶対値が最大の成分を正にする
    let big = 0;
    for (let i = 1; i < n; i++) if (Math.abs(v[i]) > Math.abs(v[big])) big = i;
    if (v[big] < 0) v = v.map((x) => -x);
    comps.push(v);
  }
  // 各点の座標 = 固有ベクトル × √固有値。グラム行列から直接求めると点ごとの座標が得られる
  return comps.map((u) => {
    const Gu = G.map((row) => row.reduce((s, g, j) => s + g * u[j], 0));
    const norm = Math.sqrt(u.reduce((s, x, i) => s + x * Gu[i], 0)) || 1;
    return Gu.map((x) => x / norm);
  });
}

// 参照文との近さを差し引く強さ。1 だと字面どおりの概念(『海』『水』)に偏り、0 だと『過去』がどの文章でも上位に来る
const HUB_PENALTY = 0.5;

export function read(tokens: string[], prefixes: Float32Array[], anchorVecs: Float32Array[], refVecs: Float32Array[]): Reading {
  const center = centerer(anchorVecs);
  const P = prefixes.map(center);
  const A = anchorVecs.map(center);
  const R = refVecs.map(center);
  const sentence = P[P.length - 1];
  const hub = A.map((a) => R.reduce((s, r) => s + dot(r, a), 0) / (R.length || 1));
  const closeness = (v: Float32Array, j: number) => dot(v, A[j]) - HUB_PENALTY * hub[j];

  const scores = A.map((_, j) => closeness(sentence, j));
  const top = scores
    .map((s, i) => [s, i] as const)
    .sort((a, b) => b[0] - a[0])
    .map(([, i]) => i);

  const nearestOf = (v: Float32Array) => {
    let best = 0;
    for (let i = 1; i < A.length; i++) if (closeness(v, i) > closeness(v, best)) best = i;
    return best;
  };

  // 2次元の位置は第1・第2主成分、色は第1〜第3主成分を RGB に対応させる
  const [c1, c2, c3] = pca([...P, ...A], 3);
  const range = (c: number[]) => {
    let lo = Infinity;
    let hi = -Infinity;
    for (const x of c) {
      lo = Math.min(lo, x);
      hi = Math.max(hi, x);
    }
    return (x: number) => (x - lo) / (hi - lo || 1);
  };
  const r1 = range(c1);
  const r2 = range(c2);
  const r3 = range(c3);
  const colorAt = (i: number): Vec3 => [r1(c1[i]), r2(c2[i]), r3(c3[i])];

  // 最初のトークンは何も無いところから理解が始まるので、最も大きく動いたものとして扱う
  const shifts = P.map((p, i) => (i === 0 ? 0 : 1 - dot(p, P[i - 1])));
  const maxShift = Math.max(...shifts, 1e-6);
  shifts[0] = maxShift;

  const points: Point[] = P.map((p, i) => ({
    token: tokens[i],
    pos: [c1[i], c2[i]],
    color: colorAt(i),
    shift: shifts[i] / maxShift,
    nearest: nearestOf(p),
  }));
  const anchors: Anchor[] = A.map((_, j) => {
    const i = P.length + j;
    return { word: CONCEPTS[j], pos: [c1[i], c2[i]], color: colorAt(i), score: scores[j] };
  });

  const drift: number[] = [];
  for (const p of points) if (drift[drift.length - 1] !== p.nearest) drift.push(p.nearest);

  return { points, anchors, top, drift };
}

/** 文字列から決まる 32bit の種(FNV-1a) */
export function hash(text: string): number {
  let h = 0x811c9dc5;
  for (let i = 0; i < text.length; i++) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return h >>> 0;
}

/** 種から決まる乱数列(mulberry32) */
export function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
