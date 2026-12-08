// ブラウザ内でモデルを動かす Web Worker。推論で描画のアニメーションが止まらないように、主スレッドから切り離す。
import { AutoModel, AutoTokenizer, Tensor, env, type PreTrainedModel, type PreTrainedTokenizer } from '@huggingface/transformers';
import { nearestWord, notice, read, type Vocab } from './analysis';
import { CONCEPTS, REFERENCES } from './concepts';
import { LIMIT_MAX, LIMIT_MIN, LOCAL, MODEL_MAX, OVERHEAD, WINDOW, seqCost } from './cost';
import type { Device, Dtype, FromWorker, Taught, ToWorker } from './protocol';
import { modelCache } from './store';
import { candidates, type Candidate } from './words';

const MODEL_ID = 'Xenova/multilingual-e5-small';
// 1回の推論でまとめる量(系列の数 × いちばん長い系列の長さ)。大きいほど速いが、注意機構の中間結果がメモリを食う。
// スマホ(lite)では、512 トークンの系列で注意機構の中間結果が約100MB → 約25MB になるよう 1/4 にする
const BATCH_BUDGET = 4096;
const LITE_BATCH_BUDGET = 1024;
let budget = BATCH_BUDGET;

env.allowLocalModels = false;
// 大きなモデル(fp32)も保存できるキャッシュを使う(store.ts)
env.useCustomCache = true;
env.customCache = modelCache;

let tokenizer: PreTrainedTokenizer | undefined;
let model: PreTrainedModel | undefined;
let queryIds: number[] = [];
let anchors: Float32Array[] = [];
let references: Float32Array[] = [];
/** 教えた言葉のベクトル(モデルを読み込み直したら作り直す) */
const taughtVecs = new Map<string, Float32Array>();

/** 最後に読んだ文章の読み取り。語彙が変わったときに、文章を読み直さずに絵を描き直すのに使う */
let last: {
  tokens: string[];
  prefixes: Float32Array[];
  locals: Float32Array[];
  whole: Float32Array;
  all: number;
  read: number;
  ms: number;
  cost: number;
  cands: Candidate[];
  candVecs: Float32Array[];
} | null = null;

const post = (msg: FromWorker, transfer: Transferable[] = []) => self.postMessage(msg, { transfer });

// ファイルごとの進捗を合算して、ダウンロード全体の割合として伝える。
// モデル本体はトークナイザの後からダウンロードが始まるので、始まる前から見込みの大きさを合計に入れておく
// (入れないと、トークナイザを落とし終えた時点で一度 100% になり、本体が始まると割合が戻ってしまう)
const files = new Map<string, { loaded: number; total: number }>();
const EXPECTED: Record<Dtype, number> = { q8: 118e6, fp16: 235e6, fp32: 470e6 };
function onProgress(p: { status: string; file?: string; loaded?: number; total?: number }) {
  // モデル本体を落とし終えたら、展開(推論の準備)が始まる。端末によっては数十秒かかるので、止まって見えないよう伝える
  if (p.status === 'done' && p.file?.endsWith('.onnx')) post({ type: 'preparing', step: 'session', done: 0, total: 0 });
  if (p.status !== 'progress' || !p.file || !p.total) return;
  if (p.file.endsWith('.onnx')) files.delete('model');
  files.set(p.file, { loaded: p.loaded ?? 0, total: p.total });
  let loaded = 0;
  let total = 0;
  for (const f of files.values()) {
    loaded += f.loaded;
    total += f.total;
  }
  post({ type: 'progress', loaded, total });
}

// WebGPU が使えるか、使えるなら半精度(f16)の計算ができるか
async function webgpu(): Promise<'none' | 'f32' | 'f16'> {
  const gpu = (navigator as Navigator & { gpu?: { requestAdapter(): Promise<{ features: Set<string> } | null> } }).gpu;
  if (!gpu) return 'none';
  try {
    const adapter = await gpu.requestAdapter();
    if (!adapter) return 'none';
    return adapter.features.has('shader-f16') ? 'f16' : 'f32';
  } catch {
    return 'none';
  }
}

// スマホ(lite)向けの設定。最初のモデルを読み込む前に一度だけ行う(推論エンジンの初期化後は変えられない)
let liteApplied = false;
function applyLite() {
  if (liteApplied) return;
  liteApplied = true;
  budget = LITE_BATCH_BUDGET;
  const wasm = env.backends.onnx.wasm as { numThreads?: number; wasmPaths?: unknown } | undefined;
  const version = (env.backends.onnx as { versions?: { web?: string } }).versions?.web;
  if (!wasm) return;
  // スレッドは使わない(このサイトは cross-origin isolated ではないので、もともと1本で動く。念のため明示する)
  wasm.numThreads = 1;
  // Transformers.js は WebGPU のある端末(iOS 26 の Safari など)で、WebGPU 用の大きな推論エンジン(asyncify 版・約27MB)を選ぶ。
  // WebAssembly だけで動かすなら通常版(約14MB)で足りる(Transformers.js も WebGPU の無い古い Safari ではこちらを使う)。
  // ダウンロードと、ブラウザがそれを機械語に変換する間のメモリを減らせる
  if (version) {
    const base = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${version}/dist/`;
    wasm.wasmPaths = { mjs: `${base}ort-wasm-simd-threaded.mjs`, wasm: `${base}ort-wasm-simd-threaded.wasm` };
  }
}

async function load(dtype: Dtype, lite: boolean) {
  if (lite) applyLite();
  files.clear();
  files.set('model', { loaded: 0, total: EXPECTED[dtype] });
  if (!tokenizer) {
    tokenizer = await AutoTokenizer.from_pretrained(MODEL_ID, { progress_callback: onProgress });
    queryIds = ids(tokenizer('query:', { add_special_tokens: false }).input_ids as Tensor);
    if (queryIds.length + 2 > OVERHEAD) throw new Error(`"query:" が想定より長い(${queryIds.length} トークン)`);
  }
  // スマホでは WebGPU を調べもしない(アダプタを作るだけで GPU 側のメモリを使う)
  const gpu = lite ? 'none' : await webgpu();
  if (dtype === 'fp16' && gpu !== 'f16') throw new Error('この端末の WebGPU は半精度(f16)の計算に対応していないので、fp16 のモデルは使えません');
  await model?.dispose();
  model = undefined;
  anchors = [];
  references = [];
  // WebGPU があれば使う。fp16 は WebGPU 専用。q8 は WebGPU でも WebAssembly でもほぼ同じ速さ(Apple M1 で実測)。
  // スマホは WebGPU を使わない。WebGPU のメモリもタブの上限に数えられ、q8 の 8bit 演算の一部は WebGPU で動かずに CPU と行き来するので、
  // WebAssembly だけより多くのメモリを使う。メモリが尽きるとブラウザはタブごと落とすので、例外を捕まえて切り替えることもできない
  let device: Device = gpu === 'none' ? 'wasm' : 'webgpu';
  // スマホでは推論エンジンのメモリの貯め置き(arena)を切る。WebAssembly のメモリは一度増えると縮まないので、ピークを抑える
  const session_options = lite ? { enableCpuMemArena: false } : undefined;
  try {
    model = await AutoModel.from_pretrained(MODEL_ID, { device, dtype, progress_callback: onProgress, session_options });
    // WebGPU は読み込めても実行で失敗することがあるので、一度動かして確かめる
    await embedFixed();
  } catch (err) {
    if (device !== 'webgpu' || dtype === 'fp16') throw err;
    console.warn('WebGPU で動かせなかったので WASM に切り替える', err);
    device = 'wasm';
    files.clear();
    files.set('model', { loaded: 0, total: EXPECTED[dtype] });
    model = await AutoModel.from_pretrained(MODEL_ID, { device, dtype, progress_callback: onProgress, session_options });
    await embedFixed();
  }
  post({ type: 'ready', device, dtype });
}

// 概念語と参照文は文章によらないので、読み込み時に一度だけ埋め込む。
// スマホ(lite)は遅いうえ、一度にまとめるほど中間結果のメモリが増えるので、64 個ずつ埋め込んで進み具合を伝える。
// パソコンは従来どおり一度に埋め込む(q8 は一緒に推論する系列によって値がわずかに変わるので、絵を変えないように)
async function embedFixed() {
  const step = budget === LITE_BATCH_BUDGET ? 64 : Infinity;
  const embedAll = async (texts: readonly string[], from: number, total: number) => {
    const vecs: Float32Array[] = [];
    for (let i = 0; i < texts.length; i += step) {
      post({ type: 'preparing', step: 'concepts', done: from + i, total });
      vecs.push(...(await embed(texts.slice(i, i + step).map((t) => encode(textIds(t).ids)))));
    }
    return vecs;
  };
  const total = CONCEPTS.length + REFERENCES.length;
  anchors = await embedAll(CONCEPTS, 0, total);
  references = await embedAll(REFERENCES, CONCEPTS.length, total);
  taughtVecs.clear();
  last = null;
}

/** 言葉を概念語と同じ形で埋め込む(短い言葉なので、まとめて1回か数回で済む) */
async function embedWords(words: string[]): Promise<Float32Array[]> {
  const out: Float32Array[] = [];
  for (let i = 0; i < words.length; i += 64) out.push(...(await embed(words.slice(i, i + 64).map((w) => encode(textIds(w, 32).ids)))));
  return out;
}

/** 生まれ持った概念語の後ろに教えた言葉を並べた、画家の語彙とそのベクトル */
async function vocabOf(taught: Taught[]): Promise<{ vecs: Float32Array[]; vocab: Vocab }> {
  const missing = taught.map((t) => t.word).filter((w) => !taughtVecs.has(w));
  if (missing.length) (await embedWords(missing)).forEach((v, i) => taughtVecs.set(missing[i], v));
  return {
    vecs: [...anchors, ...taught.map((t) => taughtVecs.get(t.word)!)],
    vocab: { words: [...CONCEPTS, ...taught.map((t) => t.word)], base: CONCEPTS.length, boost: taught.map((t) => t.boost) },
  };
}

/** 最後に読んだ文章を、いまの語彙で絵にする */
async function paint(taught: Taught[], redraw: boolean) {
  if (!last) throw new Error('描き直す文章がありません。もう一度「絵を創る」を押してください');
  const { vecs, vocab } = await vocabOf(taught);
  const reading = read(last.tokens, last.prefixes, last.locals, vecs, references, last.whole, vocab);
  const found = notice(last.cands, last.candVecs, last.whole, vecs, references, vocab);
  post({ type: 'result', reading, tokens: last.all, read: last.read, ms: last.ms, cost: last.cost, notice: found, redraw });
}

const ids = (t: Tensor) => Array.from(t.data as BigInt64Array, Number);

// Transformers.js のトークナイザは、文章のトークンを一度に配列へ広げて集める(push(...tokens))ので、
// 長い文章(この Worker では約18万字、10万トークンほど)で「Maximum call stack size exceeded」になる。
// そこで文章を PIECE 字ずつに区切ってトークンに分け、つなげる。
const PIECE = 20000;

/**
 * 文章を PIECE 字以下の区間 [start, end) に区切る。続けて分けたときと同じトークンになりやすい所で切る:
 * 行の途中の「。」の直後(次が空白でない所)、無ければ空白の手前(英語など)、それも無ければ PIECE 字ちょうど
 */
function pieces(text: string): [number, number][] {
  const out: [number, number][] = [];
  let at = 0;
  const back = (end: number, ok: (i: number) => boolean) => {
    for (let i = end; i > at + PIECE / 2; i--) if (ok(i)) return i;
    return -1;
  };
  while (text.length - at > PIECE) {
    const end = at + PIECE;
    let cut = back(end, (i) => text[i - 1] === '。' && !/\s/.test(text[i]));
    if (cut < 0) cut = back(end, (i) => /\s/.test(text[i]));
    if (cut < 0) cut = end;
    out.push([at, cut]);
    at = cut;
  }
  out.push([at, text.length]);
  return out;
}

/**
 * 文章をトークンに分ける(先頭から limit 個まで)。2つ目からの区間は、トークナイザが区間の頭に語の区切りの印(▁)を
 * 付けてしまうので、直前の1文字を前に付けて分け、その1文字の分のトークンを捨てる。こうすると、区切りの後ろも
 * 続けて分けたときと同じトークンになる(坊っちゃんの全文・空白を除いた全文・英語の文章で確かめた)
 */
function tokenize(text: string, limit = Infinity): string[] {
  const out: string[] = [];
  for (const [start, end] of pieces(text)) {
    let tokens: string[];
    let skip = 0;
    if (start === 0) tokens = tokenizer!.tokenize(text.slice(start, end));
    else {
      const lead = text[start - 1];
      tokens = tokenizer!.tokenize(lead + text.slice(start, end));
      let seen = '';
      while (skip < tokens.length && seen.length < lead.length) seen += tokens[skip++].replace(/▁/g, '');
      // 前に付けた1文字が後ろの文字とつながって1つのトークンになったときは、付けずに分ける
      if (seen !== lead) {
        tokens = tokenizer!.tokenize(text.slice(start, end));
        skip = tokens[0] === '▁' ? 1 : 0;
      }
    }
    for (let k = skip; k < tokens.length && out.length < limit; k++) out.push(tokens[k]);
    if (out.length >= limit) break;
  }
  return out;
}

function textIds(text: string, limit = MODEL_MAX): { tokens: string[]; ids: number[] } {
  const tokens = tokenize(text, limit);
  // 語彙に無い文字(「𠮷」「彁」などの珍しい漢字)は番号が undefined になるので、
  // トークナイザの通常の変換と同じく「不明な文字」(<unk>)の番号にする
  const unk = tokenizer!.unk_token_id ?? 3;
  const ids = (tokenizer!.convert_tokens_to_ids(tokens) as (number | undefined)[]).map((id) => id ?? unk);
  return { tokens, ids };
}

// e5 の作法どおり "query: " を前に付けて、[CLS] … [SEP] で包む
function encode(body: number[]): number[] {
  return [tokenizer!.bos_token_id!, ...queryIds, ...body, tokenizer!.sep_token_id!];
}

// 複数の系列をまとめて推論し、平均プーリングして長さ1に揃えたベクトルを返す
async function embed(seqs: number[][]): Promise<Float32Array[]> {
  const B = seqs.length;
  const L = Math.max(...seqs.map((s) => s.length));
  const inputIds = new BigInt64Array(B * L).fill(BigInt(tokenizer!.pad_token_id ?? 1));
  const mask = new BigInt64Array(B * L);
  seqs.forEach((s, b) =>
    s.forEach((t, l) => {
      inputIds[b * L + l] = BigInt(t);
      mask[b * L + l] = 1n;
    }),
  );
  const out = await model!({
    input_ids: new Tensor('int64', inputIds, [B, L]),
    attention_mask: new Tensor('int64', mask, [B, L]),
    token_type_ids: new Tensor('int64', new BigInt64Array(B * L), [B, L]),
  });
  const h = out.last_hidden_state as Tensor;
  const D = h.dims[2];
  const data = h.data as Float32Array;
  // 出力は使い終えたらすぐ手放す(WebGPU では GPU のメモリを持っている)
  const release = () => Object.values(out).forEach((t) => (t as Tensor).dispose?.());
  const result: Float32Array[] = [];
  for (let b = 0; b < B; b++) {
    const v = new Float32Array(D);
    let count = 0;
    for (let l = 0; l < L; l++) {
      if (!mask[b * L + l]) continue;
      count++;
      const off = (b * L + l) * D;
      for (let k = 0; k < D; k++) v[k] += data[off + k];
    }
    let norm = 0;
    for (let k = 0; k < D; k++) {
      v[k] /= count;
      norm += v[k] * v[k];
    }
    norm = Math.sqrt(norm) || 1;
    for (let k = 0; k < D; k++) v[k] /= norm;
    result.push(v);
  }
  release();
  return result;
}

const meanOf = (vs: Float32Array[], weights: number[]) => {
  const v = new Float32Array(vs[0].length);
  vs.forEach((u, i) => u.forEach((x, k) => (v[k] += x * weights[i])));
  const n = Math.sqrt(v.reduce((s, x) => s + x * x, 0)) || 1;
  return v.map((x) => x / n);
};

// 読んでいる文章の番号。中止や新しい文章で増やし、古い読み取りは次の区切りで手を止める
let job = 0;

// 文章を1トークンずつ読み進めながら、各時点で2つのベクトルを取り出す。
//   理解(prefix): 先頭からその時点までを読んだ文章全体。読むほど落ち着いていく「理解の軌跡」になる
//   いま読んでいる所(local): 直近 LOCAL トークンだけ。文章の場面が変わるたびに意味の空間を大きく動く
// モデルは一度に WINDOW トークンまでしか読めないので、理解もそれより先は直近の WINDOW トークンを視野にして読む。
async function analyze(text: string, maxTokens: number, taught: Taught[]) {
  const mine = ++job;
  const limit = Math.round(Math.min(LIMIT_MAX, Math.max(LIMIT_MIN, maxTokens)));
  const all = tokenize(text).length;
  const { tokens, ids: body } = textIds(text, limit);
  // 「▁」だけのトークン(語の区切り)は見た目に何も無いので、次のトークンと一緒に読んだことにする
  const steps: { token: string; end: number }[] = [];
  tokens.forEach((t, i) => {
    const shown = t.replace(/▁/g, ' ').trim();
    if (shown) steps.push({ token: shown, end: i + 1 });
  });
  const t0 = performance.now();
  last = null;
  if (!steps.length) return post({ type: 'result', reading: read([], [], [], anchors, references), tokens: all, read: 0, ms: 0, cost: 0, notice: [], redraw: false });

  const n = steps.length;
  const seqs = [
    ...steps.map((s) => encode(body.slice(Math.max(0, s.end - WINDOW), s.end))),
    ...steps.map((s) => encode(body.slice(Math.max(0, s.end - LOCAL), s.end))),
  ];
  const costs = seqs.map((q) => seqCost(q.length));
  const totalCost = costs.reduce((a, b) => a + b, 0);

  // 先頭から順に予算に収まる分ずつまとめて推論する(理解と、いま読んでいる所の系列は混ぜない)。
  // 長さを刻みに揃えて入力の形の種類を減らす方法も試したが、WebGPU でも速くならず、短い文章では詰め物の分だけ遅くなった
  const vecs: Float32Array[] = [];
  let cost = 0;
  for (let i = 0; i < seqs.length; ) {
    let j = i + 1;
    let L = seqs[i].length;
    while (j < seqs.length && j !== n && (j - i + 1) * Math.max(L, seqs[j].length) <= budget) L = Math.max(L, seqs[j++].length);
    vecs.push(...(await embed(seqs.slice(i, j))));
    for (let k = i; k < j; k++) cost += costs[k];
    i = j;
    if (mine !== job) return post({ type: 'cancelled' });
    post({ type: 'reading', done: i, total: seqs.length, cost, totalCost, ms: performance.now() - t0 });
  }
  const prefixes = vecs.slice(0, n);
  const locals = vecs.slice(n);

  // 文章全体の埋め込み: 一度に読める長さなら最後の時点そのもの。長い文章は、重ならない区間ごとに読んで長さで重み付けして平均する
  let whole = prefixes[n - 1];
  if (body.length > WINDOW) {
    const chunks: number[][] = [];
    for (let s = 0; s < body.length; s += WINDOW) chunks.push(body.slice(s, s + WINDOW));
    const vs: Float32Array[] = [];
    for (const c of chunks) vs.push(...(await embed([encode(c)])));
    if (mine !== job) return post({ type: 'cancelled' });
    whole = meanOf(vs, chunks.map((c) => c.length));
  }
  // 文章の中の言葉の候補も埋め込んでおく(読んだ所まで。読み直しのときにも使う)
  const readText = tokens.length < all ? text.slice(0, Math.ceil((text.length * tokens.length) / all)) : text;
  const cands = candidates(readText);
  const candVecs = await embedWords(cands.map((c) => c.word));
  if (mine !== job) return post({ type: 'cancelled' });
  last = { tokens: steps.map((s) => s.token), prefixes, locals, whole, all, read: tokens.length, ms: 0, cost, cands, candVecs };
  const known = await vocabOf(taught);
  const reading = read(last.tokens, prefixes, locals, known.vecs, references, whole, known.vocab);
  const found = notice(cands, candVecs, whole, known.vecs, references, known.vocab);
  // 時間は、全体の埋め込みと配置の計算(主成分分析)まで含めて測る
  last.ms = performance.now() - t0;
  post({ type: 'result', reading, tokens: all, read: tokens.length, ms: last.ms, cost, notice: found, redraw: false });
}

// モデルを使う仕事(読み込み・読む・描き直す・言葉を調べる)は、届いた順に1つずつ行う(同時に推論させない)。
// 中止とトークンの数え直しはモデルを使わないので、すぐに行う
let queue = Promise.resolve();
self.onmessage = (e: MessageEvent<ToWorker>) => {
  const m = e.data;
  if (m.type === 'cancel') job++;
  else if (m.type === 'count') {
    if (tokenizer) post({ type: 'count', text: m.text, tokens: tokenize(m.text).length });
  } else queue = queue.then(() => handle(m));
};

async function handle(m: ToWorker) {
  try {
    if (m.type === 'load') await load(m.dtype, m.lite);
    else if (m.type === 'redraw') await paint(m.taught, true);
    else if (m.type === 'learn') {
      const [v] = await embedWords([m.word]);
      taughtVecs.set(m.word, v);
      const { vecs, vocab } = await vocabOf(m.taught.filter((t) => t.word !== m.word));
      const { word: near, sim } = nearestWord(v, vecs, vocab);
      post({ type: 'learned', word: m.word, near, sim });
    } else if (m.type === 'analyze') await analyze(m.text, m.maxTokens, m.taught);
  } catch (err) {
    post({ type: 'error', message: err instanceof Error ? err.message : String(err), during: m.type === 'load' ? 'load' : 'analyze' });
  }
}
