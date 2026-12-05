// ブラウザ内でモデルを動かす Web Worker。推論で描画のアニメーションが止まらないように、主スレッドから切り離す。
import { AutoModel, AutoTokenizer, Tensor, env, type PreTrainedModel, type PreTrainedTokenizer } from '@huggingface/transformers';
import { read } from './analysis';
import { CONCEPTS, REFERENCES } from './concepts';
import { LIMIT_MAX, LIMIT_MIN, LOCAL, MODEL_MAX, OVERHEAD, WINDOW, seqCost } from './cost';
import type { Device, Dtype, FromWorker, ToWorker } from './protocol';
import { modelCache } from './store';

const MODEL_ID = 'Xenova/multilingual-e5-small';
// 1回の推論でまとめる量(系列の数 × いちばん長い系列の長さ)。大きいほど速いが、注意機構の中間結果がメモリを食う
const BATCH_BUDGET = 4096;

env.allowLocalModels = false;
// 大きなモデル(fp32)も保存できるキャッシュを使う(store.ts)
env.useCustomCache = true;
env.customCache = modelCache;

let tokenizer: PreTrainedTokenizer | undefined;
let model: PreTrainedModel | undefined;
let queryIds: number[] = [];
let anchors: Float32Array[] = [];
let references: Float32Array[] = [];

const post = (msg: FromWorker, transfer: Transferable[] = []) => self.postMessage(msg, { transfer });

// ファイルごとの進捗を合算して、ダウンロード全体の割合として伝える。
// モデル本体はトークナイザの後からダウンロードが始まるので、始まる前から見込みの大きさを合計に入れておく
// (入れないと、トークナイザを落とし終えた時点で一度 100% になり、本体が始まると割合が戻ってしまう)
const files = new Map<string, { loaded: number; total: number }>();
const EXPECTED: Record<Dtype, number> = { q8: 118e6, fp16: 235e6, fp32: 470e6 };
function onProgress(p: { status: string; file?: string; loaded?: number; total?: number }) {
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

async function load(dtype: Dtype) {
  files.clear();
  files.set('model', { loaded: 0, total: EXPECTED[dtype] });
  if (!tokenizer) {
    tokenizer = await AutoTokenizer.from_pretrained(MODEL_ID, { progress_callback: onProgress });
    queryIds = ids(tokenizer('query:', { add_special_tokens: false }).input_ids as Tensor);
    if (queryIds.length + 2 > OVERHEAD) throw new Error(`"query:" が想定より長い(${queryIds.length} トークン)`);
  }
  const gpu = await webgpu();
  if (dtype === 'fp16' && gpu !== 'f16') throw new Error('この端末の WebGPU は半精度(f16)の計算に対応していないので、fp16 のモデルは使えません');
  await model?.dispose();
  model = undefined;
  // WebGPU があれば使う。fp16 は WebGPU 専用。q8 は WebGPU でも WebAssembly でもほぼ同じ速さ(Apple M1 で実測)
  let device: Device = gpu === 'none' ? 'wasm' : 'webgpu';
  try {
    model = await AutoModel.from_pretrained(MODEL_ID, { device, dtype, progress_callback: onProgress });
    // WebGPU は読み込めても実行で失敗することがあるので、一度動かして確かめる
    await embedFixed();
  } catch (err) {
    if (device !== 'webgpu' || dtype === 'fp16') throw err;
    console.warn('WebGPU で動かせなかったので WASM に切り替える', err);
    device = 'wasm';
    files.clear();
    files.set('model', { loaded: 0, total: EXPECTED[dtype] });
    model = await AutoModel.from_pretrained(MODEL_ID, { device, dtype, progress_callback: onProgress });
    await embedFixed();
  }
  post({ type: 'ready', device, dtype });
}

// 概念語と参照文は文章によらないので、読み込み時に一度だけ埋め込む
async function embedFixed() {
  anchors = await embed(CONCEPTS.map((c) => encode(textIds(c).ids)));
  references = await embed(REFERENCES.map((r) => encode(textIds(r).ids)));
}

const ids = (t: Tensor) => Array.from(t.data as BigInt64Array, Number);

function textIds(text: string, limit = MODEL_MAX): { tokens: string[]; ids: number[] } {
  const tokens = tokenizer!.tokenize(text).slice(0, limit);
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
async function analyze(text: string, maxTokens: number) {
  const mine = ++job;
  const limit = Math.round(Math.min(LIMIT_MAX, Math.max(LIMIT_MIN, maxTokens)));
  const all = tokenizer!.tokenize(text).length;
  const { tokens, ids: body } = textIds(text, limit);
  // 「▁」だけのトークン(語の区切り)は見た目に何も無いので、次のトークンと一緒に読んだことにする
  const steps: { token: string; end: number }[] = [];
  tokens.forEach((t, i) => {
    const shown = t.replace(/▁/g, ' ').trim();
    if (shown) steps.push({ token: shown, end: i + 1 });
  });
  const t0 = performance.now();
  if (!steps.length) return post({ type: 'result', reading: read([], [], [], anchors, references), tokens: all, read: 0, ms: 0, cost: 0 });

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
    while (j < seqs.length && j !== n && (j - i + 1) * Math.max(L, seqs[j].length) <= BATCH_BUDGET) L = Math.max(L, seqs[j++].length);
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
  const reading = read(steps.map((s) => s.token), prefixes, locals, anchors, references, whole);
  // 時間は、全体の埋め込みと配置の計算(主成分分析)まで含めて測る
  post({ type: 'result', reading, tokens: all, read: tokens.length, ms: performance.now() - t0, cost });
}

self.onmessage = async (e: MessageEvent<ToWorker>) => {
  const m = e.data;
  try {
    if (m.type === 'load') await load(m.dtype);
    else if (m.type === 'cancel') job++;
    else if (m.type === 'count') {
      if (tokenizer) post({ type: 'count', text: m.text, tokens: tokenizer.tokenize(m.text).length });
    } else await analyze(m.text, m.maxTokens);
  } catch (err) {
    post({ type: 'error', message: err instanceof Error ? err.message : String(err), during: m.type === 'load' ? 'load' : 'analyze' });
  }
};
