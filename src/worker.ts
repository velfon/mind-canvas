// ブラウザ内でモデルを動かす Web Worker。推論で描画のアニメーションが止まらないように、主スレッドから切り離す。
import { AutoModel, AutoTokenizer, Tensor, env, type PreTrainedModel, type PreTrainedTokenizer } from '@huggingface/transformers';
import { CONCEPTS, REFERENCES } from './concepts';
import type { FromWorker, ToWorker } from './protocol';

const MODEL_ID = 'Xenova/multilingual-e5-small';
// 一度に読むトークンの上限。これより長い文章は先頭だけを読む
const MAX_TOKENS = 64;

env.allowLocalModels = false;

let tokenizer: PreTrainedTokenizer;
let model: PreTrainedModel;
let queryIds: number[] = [];
let anchors: Float32Array[] = [];
let references: Float32Array[] = [];

const post = (msg: FromWorker, transfer: Transferable[] = []) => self.postMessage(msg, { transfer });

// ファイルごとの進捗を合算して、ダウンロード全体の割合として伝える
const files = new Map<string, { loaded: number; total: number }>();
function onProgress(p: { status: string; file?: string; loaded?: number; total?: number }) {
  if (p.status !== 'progress' || !p.file || !p.total) return;
  files.set(p.file, { loaded: p.loaded ?? 0, total: p.total });
  let loaded = 0;
  let total = 0;
  for (const f of files.values()) {
    loaded += f.loaded;
    total += f.total;
  }
  post({ type: 'progress', loaded, total });
}

async function hasWebGPU(): Promise<boolean> {
  const gpu = (navigator as Navigator & { gpu?: { requestAdapter(): Promise<unknown> } }).gpu;
  if (!gpu) return false;
  try {
    return (await gpu.requestAdapter()) != null;
  } catch {
    return false;
  }
}

async function load() {
  tokenizer = await AutoTokenizer.from_pretrained(MODEL_ID, { progress_callback: onProgress });
  queryIds = ids(tokenizer('query:', { add_special_tokens: false }).input_ids as Tensor);
  let device: 'webgpu' | 'wasm' = (await hasWebGPU()) ? 'webgpu' : 'wasm';
  try {
    model = await AutoModel.from_pretrained(MODEL_ID, { device, dtype: 'q8', progress_callback: onProgress });
    // WebGPU は読み込めても実行で失敗することがあるので、一度動かして確かめる
    await embedFixed();
  } catch (err) {
    if (device !== 'webgpu') throw err;
    console.warn('WebGPU で動かせなかったので WASM に切り替える', err);
    device = 'wasm';
    model = await AutoModel.from_pretrained(MODEL_ID, { device, dtype: 'q8', progress_callback: onProgress });
    await embedFixed();
  }
  post({ type: 'ready', device });
}

// 概念語と参照文は文章によらないので、読み込み時に一度だけ埋め込む
async function embedFixed() {
  anchors = await embed(CONCEPTS.map((c) => encode(c)));
  references = await embed(REFERENCES.map((r) => encode(r)));
}

const ids = (t: Tensor) => Array.from(t.data as BigInt64Array, Number);

function textIds(text: string): { tokens: string[]; ids: number[] } {
  const tokens = tokenizer.tokenize(text).slice(0, MAX_TOKENS);
  return { tokens, ids: tokenizer.convert_tokens_to_ids(tokens) as number[] };
}

// e5 の作法どおり "query: " を前に付けて、[CLS] … [SEP] で包む
function encode(text: string, body?: number[]): number[] {
  return [tokenizer.bos_token_id!, ...queryIds, ...(body ?? textIds(text).ids), tokenizer.sep_token_id!];
}

// 複数の系列をまとめて推論し、平均プーリングして長さ1に揃えたベクトルを返す
async function embed(seqs: number[][]): Promise<Float32Array[]> {
  const B = seqs.length;
  const L = Math.max(...seqs.map((s) => s.length));
  const inputIds = new BigInt64Array(B * L).fill(BigInt(tokenizer.pad_token_id ?? 1));
  const mask = new BigInt64Array(B * L);
  seqs.forEach((s, b) =>
    s.forEach((t, l) => {
      inputIds[b * L + l] = BigInt(t);
      mask[b * L + l] = 1n;
    }),
  );
  const out = await model({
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

// 文章を読み進める過程を、先頭から i 個目のトークンまでを読んだ時点の埋め込みの列として取り出す。
// 最後の1つは文章全体の埋め込みになる。
async function analyze(text: string) {
  const { tokens, ids: body } = textIds(text);
  // 「▁」だけのトークン(語の区切り)は見た目に何も無いので、次のトークンと一緒に読んだことにする
  const steps: { token: string; end: number }[] = [];
  tokens.forEach((t, i) => {
    const shown = t.replace(/▁/g, ' ').trim();
    if (shown) steps.push({ token: shown, end: i + 1 });
  });
  const prefixes = steps.length ? await embed(steps.map((s) => encode('', body.slice(0, s.end)))) : [];
  post({ type: 'result', tokens: steps.map((s) => s.token), prefixes, anchors, references });
}

self.onmessage = async (e: MessageEvent<ToWorker>) => {
  try {
    if (e.data.type === 'load') await load();
    else await analyze(e.data.text);
  } catch (err) {
    post({ type: 'error', message: err instanceof Error ? err.message : String(err) });
  }
};
