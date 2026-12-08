// モデルが返したベクトルから、絵に必要なもの(2次元の位置・色・解釈)を決定的に計算する。
import { CONCEPTS } from './concepts';

export type Vec3 = [number, number, number];

export interface Point {
  token: string;
  /** いま読んでいる所(直近のトークン)の位置と色。場面が変わるたびに大きく動く */
  pos: [number, number];
  color: Vec3;
  /** その時点までの理解(先頭から読んだ文章全体)の位置と色。読むほど落ち着いていく */
  understand: [number, number];
  uColor: Vec3;
  /** このトークンを読んだことで理解がどれだけ動いたか(0〜1、文章内で正規化) */
  shift: number;
  /** いま読んでいる所に最も近い概念(このとき思い浮かべたもの) */
  nearest: number;
  /** その時点までの理解に最も近い概念 */
  uNearest: number;
}

export interface Anchor {
  word: string;
  pos: [number, number];
  color: Vec3;
  /** 文章全体との近さ(概念語の平均を引いたコサイン類似度から、参照文との近さの半分を差し引いたもの) */
  score: number;
  /** 読んでいる間に、この概念を最も近く思い浮かべていたトークンの数 */
  dwell: number;
  /** はじめて思い浮かべたトークンの番号(思い浮かべなかったら -1) */
  first: number;
  /** 利用者が画家に教えた言葉か(生まれ持った概念語なら false) */
  mine: boolean;
}

/**
 * 画家の語彙。生まれ持った概念語(CONCEPTS)の後ろに、利用者が教えた言葉を並べる。
 * boost は教えた言葉ごとの馴染み(0〜1)。よく絵に現れた言葉ほど大きい
 */
export interface Vocab {
  words: string[];
  /** 先頭から何語が生まれ持った概念語か */
  base: number;
  boost: number[];
}

/** 文章を読んで気づいた、まだ名前を持っていないもの */
export interface Notice {
  word: string;
  /** これまでの語彙で最も近かった言葉(いまはこの名前でしか呼べない) */
  near: string;
}

/** 同じ概念を思い浮かべながら読んだひと続きの区間 [start, end) */
export interface Segment {
  concept: number;
  start: number;
  end: number;
}

export interface Reading {
  points: Point[];
  anchors: Anchor[];
  /** 文章全体に近い概念の番号(近い順) */
  top: number[];
  /** top のうち、文章全体の理解として光らせる数(3〜5) */
  lit: number;
  /** 読みながら思い浮かべた概念(はじめて思い浮かべた順)。長い文章ほど多い */
  imagined: number[];
  /** 理解に最も近い概念がどう移ったか(連続する重複を除いた順) */
  drift: number[];
  /** いま読んでいる所に最も近い概念の区間 */
  segments: Segment[];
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
// 概念語の平均ベクトルを引いてから比べ、違いの部分だけで類似度を測る。
// 平均は生まれ持った概念語だけでとる(教えた言葉で基準が動くと、近さの尺度が画家ごとに変わってしまう)
export function centerer(anchors: Float32Array[]) {
  const D = anchors[0].length;
  const mu = new Float32Array(D);
  for (const a of anchors) for (let k = 0; k < D; k++) mu[k] += a[k] / anchors.length;
  return (v: Float32Array) => normalize(v.map((x, k) => x - mu[k]));
}

// 主成分分析。fit の点の散らばりから主成分の方向を求め、rows をその方向へ射影した座標を返す。
// 点の数が次元(384)より少なければグラム行列(点×点)、多ければ共分散行列(次元×次元)の固有ベクトルを
// 冪乗法で求める。どちらも同じ主成分になり、計算量の小さい方を使う。
// 初期値を固定し、符号も決まった規則(各点の座標で絶対値が最大のものを正)で揃えるので、同じ入力からは必ず同じ結果になる。
function pca(rows: Float32Array[], k: number, fit: Float32Array[] = rows): number[][] {
  const D = rows[0].length;
  const centered = (set: Float32Array[]) => {
    const mean = new Float32Array(D);
    for (const r of set) for (let j = 0; j < D; j++) mean[j] += r[j] / set.length;
    return set.map((r) => r.map((x, j) => x - mean[j]));
  };
  const F = centered(fit);
  const dirs = F.length > D ? directionsByCovariance(F, k) : directionsByGram(F, k);
  const X = centered(rows);
  return dirs.map((v) => {
    let proj = X.map((x) => x.reduce((s, xi, i) => s + xi * v[i], 0));
    let big = 0;
    for (let i = 1; i < proj.length; i++) if (Math.abs(proj[i]) > Math.abs(proj[big])) big = i;
    if (proj[big] < 0) proj = proj.map((x) => -x);
    return proj;
  });
}

/**
 * 対称行列 M の固有値の大きい順に k 本の固有ベクトルを、べき乗法(求め済みの成分を取り除くデフレーション付き)で求める。
 * 初期ベクトルと反復回数を固定して、同じ入力からは同じ結果になるようにしている
 */
function topEigenvectors(M: Float64Array[], k: number): Float64Array[] {
  const m = M.length;
  const out: Float64Array[] = [];
  const w = new Float64Array(m);
  for (let c = 0; c < k; c++) {
    let v = Float64Array.from({ length: m }, (_, i) => 1 + Math.sin(i * 1.7 + c * 2.3));
    for (let it = 0; it < 300; it++) {
      for (let a = 0; a < m; a++) {
        const row = M[a];
        let s = 0;
        for (let j = 0; j < m; j++) s += row[j] * v[j];
        w[a] = s;
      }
      for (const u of out) {
        let p = 0;
        for (let i = 0; i < m; i++) p += w[i] * u[i];
        for (let i = 0; i < m; i++) w[i] -= p * u[i];
      }
      let len = 0;
      for (let i = 0; i < m; i++) len += w[i] * w[i];
      len = Math.sqrt(len) || 1;
      v = Float64Array.from(w, (x) => x / len);
    }
    out.push(v);
  }
  return out;
}

function directionsByCovariance(X: Float32Array[], k: number): number[][] {
  const D = X[0].length;
  const C = Array.from({ length: D }, () => new Float64Array(D));
  for (const x of X)
    for (let a = 0; a < D; a++) {
      const xa = x[a];
      if (xa === 0) continue;
      const row = C[a];
      for (let b = a; b < D; b++) row[b] += xa * x[b];
    }
  for (let a = 0; a < D; a++) for (let b = 0; b < a; b++) C[a][b] = C[b][a];
  return topEigenvectors(C, k).map((v) => Array.from(v));
}

function directionsByGram(X: Float32Array[], k: number): number[][] {
  const D = X[0].length;
  const G = X.map((a) => Float64Array.from(X, (b) => dot(a, b)));
  const comps = topEigenvectors(G, k);
  // 点の空間での固有ベクトル u から、ベクトルの空間での方向 Xᵀu を作る
  return comps.map((u) => {
    const d = new Array<number>(D).fill(0);
    X.forEach((x, i) => {
      for (let j = 0; j < D; j++) d[j] += u[i] * x[j];
    });
    const len = Math.sqrt(d.reduce((s, x) => s + x * x, 0)) || 1;
    return d.map((x) => x / len);
  });
}

const clamp01 = (x: number) => Math.min(1, Math.max(0, x));

/** 主成分の向きを決めるときの、概念語の重みの合計(何語ぶんとして扱うか) */
const ANCHOR_FIT = 120;

/**
 * 1つの軸の座標を、順序を保ったまま並べ直す。c の並びは [理解 n 個, いま読んでいる所 n 個, 概念]。
 * いま読んでいる所の 1%〜99% を 0〜1 に揃えた線形の位置と、累積分布(その値より小さい点の割合)を beta の割合で混ぜる。
 * 範囲の外の点は、線形の分だけ外へ伸ばす
 */
function spread(c: number[], n: number, beta: number): number[] {
  if (beta <= 0) return c;
  const xs = c.slice(n, 2 * n).sort((a, b) => a - b);
  const at = (q: number) => xs[Math.floor(q * (n - 1))];
  const lo = at(0.01);
  const span = at(0.99) - lo || 1;
  const cdf = (x: number) => {
    if (x <= xs[0]) return 0;
    if (x >= xs[n - 1]) return 1;
    let a = 0;
    let b = n - 1;
    while (b - a > 1) {
      const m = (a + b) >> 1;
      if (xs[m] <= x) a = m;
      else b = m;
    }
    return (a + (x - xs[a]) / (xs[b] - xs[a] || 1)) / (n - 1);
  };
  return c.map((x) => {
    const outside = Math.min(0, x - xs[0]) + Math.max(0, x - xs[n - 1]);
    return (1 - beta) * ((x - lo) / span) + beta * (0.01 + 0.98 * cdf(x) + outside / span);
  });
}

// 参照文との近さを差し引く強さ。1 だと字面どおりの概念(『海』『水』)に偏り、0 だと『過去』がどの文章でも上位に来る
const HUB_PENALTY = 0.5;
// 教えた言葉は選び抜いた語ではないので、もう少し強く差し引く。「深夜のラーメン」「祖母の台所」のような
// 句は文に近く、0.5 ではどの文章にも寄ってくる(84 の文章で、生まれ持った語で最も多いものより多く上位3位に入った)。
// 1.0 では「朝の満員電車で…」の文章からも『満員電車』が出なくなる。0.75 で、関係のある文章にだけ出るようになった
const MINE_HUB_PENALTY = 0.75;
/** よく馴染んだ教えた言葉の近さを、最大でこの割合だけ大きく見る(近さが正のときだけ) */
const MINE_BOOST = 0.12;
/** 気づいたものとして挙げる言葉の、これまでの語彙との近さの上限(これより近ければ、もう名前を持っている) */
const NOTICE_NEW = 0.66;

/**
 * prefixes: 先頭から各時点までを読んだ埋め込み / locals: 各時点の直近のトークンだけの埋め込み
 * whole: 文章全体の埋め込み(省略すると最後まで読んだ時点のもの)
 */
export function read(
  tokens: string[],
  prefixes: Float32Array[],
  locals: Float32Array[],
  anchorVecs: Float32Array[],
  refVecs: Float32Array[],
  whole?: Float32Array,
  vocab: Vocab = { words: [...CONCEPTS], base: anchorVecs.length, boost: [] },
): Reading {
  const n = tokens.length;
  const { center, A, closeness } = space(anchorVecs, refVecs, vocab);
  if (!n) return { points: [], anchors: [], top: [], lit: 0, imagined: [], drift: [], segments: [] };
  const P = prefixes.map(center);
  const Lc = locals.map(center);
  const sentence = whole ? center(whole) : P[n - 1];

  const scores = A.map((_, j) => closeness(sentence, j));
  const top = scores
    .map((s, i) => [s, i] as const)
    .sort((a, b) => b[0] - a[0] || a[1] - b[1])
    .map(([, i]) => i);
  // 1位に十分近い(8割以上)概念は、4位・5位まで文章全体の理解として光らせる
  let lit = 3;
  while (lit < 5 && scores[top[lit]] > 0 && scores[top[lit]] >= scores[top[0]] * 0.8) lit++;

  const nearestOf = (v: Float32Array) => {
    let best = 0;
    let bs = closeness(v, 0);
    for (let i = 1; i < A.length; i++) {
      const c = closeness(v, i);
      if (c > bs) {
        bs = c;
        best = i;
      }
    }
    return best;
  };

  // 2次元の位置は第1・第2主成分、色は第1〜第3主成分を RGB に対応させる。理解・いま読んでいる所・概念を同じ空間に置く。
  // 主成分の方向は、「いま読んでいる所」と概念の、それぞれの組の中での散らばりから求め、理解はその面に射影する。
  // 3つの組をそのまま混ぜると、長い文章では「理解」(長い区間の埋め込み)と「いま読んでいる所」(短い区間の埋め込み)の
  // 組の違いが第1主成分を占め、文章の中身による動きが小さな塊に潰れてしまう(羅生門の全文で確かめた)。
  // 理解の動きも方向に入れると、なめらかに漂う理解の軌跡が主成分を占め、やはり「いま読んでいる所」が塊になる
  const own = (set: Float32Array[]) => {
    const D = set[0].length;
    const mean = new Float32Array(D);
    for (const r of set) for (let j = 0; j < D; j++) mean[j] += r[j] / set.length;
    return set.map((r) => r.map((x, j) => x - mean[j]));
  };
  // 概念語が多いと、短い文章では向きが概念語の散らばりだけで決まってしまう。
  // 概念語の重みの合計を ANCHOR_FIT 語ぶんにそろえて、文章の動きと釣り合わせる
  const wA = Math.sqrt(Math.min(1, ANCHOR_FIT / A.length));
  const [c1, c2, c3] = pca([...P, ...Lc, ...A], 3, [...own(Lc), ...own(A).map((r) => r.map((x) => x * wA))]);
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
  // 位置(色は変えない)。長い文章は点が一部に固まり、画面に大きな空きができるので、軸ごとに順序を保ったまま
  // 混んだ所を広げ、空いた所を詰める(いま読んでいる所の分布の累積を混ぜる)。200 トークンから効き始め、
  // 2000 トークンで最も強くなる。短い文章の形は変えない
  const x1 = spread(c1, n, clamp01((n - 200) / 1800) * 0.8);
  const x2 = spread(c2, n, clamp01((n - 200) / 1800) * 0.8);

  // 最初のトークンは何も無いところから理解が始まるので、最も大きく動いたものとして扱う
  const shifts = P.map((p, i) => (i === 0 ? 0 : 1 - dot(p, P[i - 1])));
  const maxShift = Math.max(...shifts, 1e-6);
  shifts[0] = maxShift;

  const points: Point[] = P.map((p, i) => ({
    token: tokens[i],
    pos: [x1[n + i], x2[n + i]],
    color: colorAt(n + i),
    understand: [x1[i], x2[i]],
    uColor: colorAt(i),
    shift: shifts[i] / maxShift,
    nearest: nearestOf(Lc[i]),
    uNearest: nearestOf(p),
  }));

  const dwell = new Array<number>(A.length).fill(0);
  const first = new Array<number>(A.length).fill(-1);
  points.forEach((p, i) => {
    dwell[p.nearest]++;
    if (first[p.nearest] < 0) first[p.nearest] = i;
  });
  const anchors: Anchor[] = A.map((_, j) => {
    const i = 2 * n + j;
    return { word: vocab.words[j], pos: [x1[i], x2[i]], color: colorAt(i), score: scores[j], dwell: dwell[j], first: first[j], mine: j >= vocab.base };
  });

  // 思い浮かべた概念: 長い文章ほど多く挙げる(18 トークンで約 8、128 で約 16、1000 以上で 28)。
  // ほんの一瞬しか思い浮かべなかったものは除く
  const cap = Math.round(Math.min(28, Math.max(4, 3 + Math.sqrt(n) * 1.2)));
  const minDwell = Math.max(1, Math.round(n * 0.01));
  const imagined = dwell
    .map((d, j) => [d, j] as const)
    .filter(([d]) => d >= minDwell)
    .sort((a, b) => b[0] - a[0] || first[a[1]] - first[b[1]])
    .slice(0, cap)
    .map(([, j]) => j)
    .sort((a, b) => first[a] - first[b]);

  const drift: number[] = [];
  for (const p of points) if (drift[drift.length - 1] !== p.uNearest) drift.push(p.uNearest);

  const segments: Segment[] = [];
  points.forEach((p, i) => {
    const last = segments[segments.length - 1];
    if (last && last.concept === p.nearest) last.end = i + 1;
    else segments.push({ concept: p.nearest, start: i, end: i + 1 });
  });

  return { points, anchors, top, lit, imagined, drift, segments };
}

/** 語彙を意味の空間に置き、文章(中心化したベクトル)と j 番目の言葉の近さを測る関数を作る */
function space(anchorVecs: Float32Array[], refVecs: Float32Array[], vocab: Vocab) {
  const center = centerer(anchorVecs.slice(0, vocab.base));
  const A = anchorVecs.map(center);
  const R = refVecs.map(center);
  const hubOf = (a: Float32Array) => R.reduce((s, r) => s + dot(r, a), 0) / (R.length || 1);
  const pen = A.map((a, j) => (j < vocab.base ? HUB_PENALTY : MINE_HUB_PENALTY) * hubOf(a));
  const gain = A.map((_, j) => (j < vocab.base ? 1 : 1 + MINE_BOOST * (vocab.boost[j - vocab.base] ?? 0)));
  const closeness = (v: Float32Array, j: number) => {
    const s = dot(v, A[j]) - pen[j];
    return s > 0 ? s * gain[j] : s;
  };
  return { center, A, closeness, hubOf };
}

/** ベクトル v(中心化する前)に最も近い語彙の言葉と、その近さ(中心化したコサイン類似度) */
export function nearestWord(v: Float32Array, anchorVecs: Float32Array[], vocab: Vocab): { word: string; sim: number } {
  const center = centerer(anchorVecs.slice(0, vocab.base));
  const x = center(v);
  let best = 0;
  let bs = -Infinity;
  anchorVecs.forEach((a, j) => {
    const s = dot(x, center(a));
    if (s > bs) {
      bs = s;
      best = j;
    }
  });
  return { word: vocab.words[best], sim: bs };
}

/**
 * 文章の中の言葉(candidates とそのベクトル)から、文章全体に近いのに、まだ語彙に近い名前の無いものを選ぶ。
 * 近さは、その言葉を語彙に加えたときと同じ測り方をする。文章の理解の3位の概念の6割以上(少なくとも 0.12)近く、
 * これまでの語彙のどれとも NOTICE_NEW 未満しか似ていないものを、近い順に最大 4 つ挙げる
 */
export function notice(
  candidates: { word: string; count: number }[],
  candVecs: Float32Array[],
  whole: Float32Array,
  anchorVecs: Float32Array[],
  refVecs: Float32Array[],
  vocab: Vocab,
): Notice[] {
  if (!candidates.length || !anchorVecs.length) return [];
  const { center, A, closeness, hubOf } = space(anchorVecs, refVecs, vocab);
  const x = center(whole);
  const third = A.map((_, j) => closeness(x, j)).sort((a, b) => b - a)[2] ?? 0;
  const floor = Math.max(0.12, 0.6 * third);
  const known = new Set(vocab.words);
  const rows = candidates
    .map((c, i) => {
      const a = center(candVecs[i]);
      let near = 0;
      let sim = -Infinity;
      A.forEach((b, j) => {
        const s = dot(a, b);
        if (s > sim) {
          sim = s;
          near = j;
        }
      });
      return { ...c, a, score: dot(x, a) - MINE_HUB_PENALTY * hubOf(a), near: vocab.words[near], sim };
    })
    .filter((r) => !known.has(r.word) && r.sim < NOTICE_NEW && r.score >= floor)
    .sort((p, q) => q.score - p.score || q.count - p.count);
  const out: typeof rows = [];
  for (const r of rows) {
    // 同じものの言い換え(「李徴」と「李徴子」、意味のほとんど同じ言葉)は1つだけ挙げる
    if (out.some((o) => o.word.includes(r.word) || r.word.includes(o.word) || dot(o.a, r.a) > 0.8)) continue;
    out.push(r);
    if (out.length === 4) break;
  }
  return out.map((r) => ({ word: r.word, near: r.near }));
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
