import './style.css';
import { hash, type Reading } from './analysis';
import { CONCEPTS, EXAMPLES } from './concepts';
import { LIMIT_DEFAULT, LIMIT_MAX, LIMIT_MIN, LIMIT_PRESETS, estimateMs } from './cost';
import { explain } from './explain';
import { Painter, type Stage } from './painter';
import type { Device, Dtype, FromWorker } from './protocol';
import { hasFile } from './store';

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const text = $<HTMLTextAreaElement>('text');
const create = $<HTMLButtonElement>('create');
const statusBox = $('status-box');
const status = $('status');
const bar = $('bar');
const barFill = $('bar-fill');
const stages = [...$('stages').children] as HTMLElement[];
const caption = $('caption');
const drift = $('drift');
const canvas = $<HTMLCanvasElement>('canvas');
const cancel = $<HTMLButtonElement>('cancel');
const limitInput = $<HTMLInputElement>('limit');
const limitSummary = $('limit-summary');
const presets = $('presets');
const meter = $('meter');
const estimate = $('estimate');
const guide = $('guide');
const frame = $('frame');
const full = $<HTMLButtonElement>('fullscreen');
const save = $<HTMLButtonElement>('save');
const labels = $<HTMLButtonElement>('labels');
const models = $('models');
const modelAction = $<HTMLButtonElement>('model-action');
const modelNote = $('model-note');
const story = $('story');
const storyLead = $('story-lead');
const storyMore = $<HTMLDetailsElement>('story-more');
const storyRest = $('story-rest');
const examples = $('examples');
const examplesBox = $<HTMLDetailsElement>('examples-box');

const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)');
let pending: { reading: Reading; story: string[] } | null = null;
let played = false;

const painter = new Painter(canvas, (s) => showStage(s));

function showStage(s: Stage) {
  // 保存と文字の出し入れができるのは、絵が完成してから
  save.hidden = s !== 4;
  labels.hidden = s !== 4;
  stages.forEach((li, i) => {
    li.classList.toggle('done', i < s);
    li.classList.toggle('now', i === s);
    if (i === s) li.setAttribute('aria-current', 'step');
    else li.removeAttribute('aria-current');
  });
  // 解釈の言葉は「理解」の段階で出す
  if (s >= 2 && pending) {
    caption.innerHTML = understanding(pending.reading);
    drift.innerHTML = imaginedText(pending.reading);
    showStory(pending.story);
    pending = null;
  }
}

const q = (i: number) => `『${CONCEPTS[i]}』`;

function understanding(r: Reading): string {
  const words = r.top.slice(0, r.lit).map((i) => `<strong>${q(i)}</strong>`).join('');
  return `AIはこの文章を${words}に近いものとして理解しました。`;
}

function imaginedText(r: Reading): string {
  if (!r.imagined.length) return '';
  return `読みながら思い浮かべたもの(${r.imagined.length}): ${r.imagined.map(q).join('')}`;
}

// 解説は最初の2段落だけを見せ、残りは「続きを読む」に畳む
function showStory(paragraphs: string[]) {
  const p = (html: string) => {
    const el = document.createElement('p');
    el.innerHTML = html;
    return el;
  };
  storyLead.replaceChildren(...paragraphs.slice(0, 2).map(p));
  storyRest.replaceChildren(...paragraphs.slice(2).map(p));
  storyMore.hidden = paragraphs.length <= 2;
  storyMore.open = false;
  story.hidden = false;
}

// ---- AIモデル ----

interface ModelInfo {
  dtype: Dtype;
  name: string;
  size: string;
  /** Transformers.js がキャッシュに保存するファイル名 */
  file: string;
  note: string;
}
const MODELS: ModelInfo[] = [
  { dtype: 'q8', name: 'q8(8bit 量子化)', size: '約120MB', file: 'onnx/model_quantized.onnx', note: 'どの端末でも動く、最初に読み込むモデル。軽いかわりに読むのは遅めです。短い文章(〜256 トークン)向き。' },
  { dtype: 'fp16', name: 'fp16(半精度)', size: '約235MB', file: 'onnx/model_fp16.onnx', note: 'WebGPU で半精度の計算ができる端末専用。q8 の約10倍速く、長い文章で細かい絵を描くのに向いています。' },
  { dtype: 'fp32', name: 'fp32(単精度)', size: '約470MB', file: 'onnx/model.onnx', note: '量子化していない元のモデルで、意味の捉え方が最も精確です。WebGPU ならいちばん速く(fp16 よりさらに約2割速い)、WebGPU が無い端末では q8 と同じくらいの速さです。' },
];
const modelOf = (d: Dtype) => MODELS.find((m) => m.dtype === d)!;

const worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
let state: 'loading' | 'ready' | 'busy' | 'failed' = 'loading';
let device: Device = 'gpu' in navigator ? 'webgpu' : 'wasm';
let active: Dtype | null = null;
let loadingDtype: Dtype = 'q8';
let selected: Dtype = 'q8';
let gpu: 'none' | 'f32' | 'f16' = 'none';
let warm = false;
const cached = new Set<Dtype>();

async function detectGpu() {
  const g = (navigator as Navigator & { gpu?: { requestAdapter(): Promise<{ features: Set<string> } | null> } }).gpu;
  if (!g) return 'none';
  try {
    const a = await g.requestAdapter();
    return a ? (a.features.has('shader-f16') ? 'f16' : 'f32') : 'none';
  } catch {
    return 'none';
  }
}

// ダウンロード済みのモデルは、ブラウザのキャッシュかファイル置き場に残っている(store.ts)
async function detectCached() {
  cached.clear();
  const found = await Promise.all(MODELS.map((m) => hasFile(m.file)));
  MODELS.forEach((m, i) => found[i] && cached.add(m.dtype));
}

const usable = (d: Dtype) => d !== 'fp16' || gpu === 'f16';
// WebGPU があれば、どのモデルも WebGPU で動かす(worker と同じ決め方)
const deviceFor = (_d: Dtype): Device => (gpu === 'none' ? 'wasm' : 'webgpu');

function renderModels() {
  models.replaceChildren(
    ...MODELS.map((m) => {
      const label = document.createElement('label');
      label.className = 'model';
      const input = document.createElement('input');
      input.type = 'radio';
      input.name = 'model';
      input.value = m.dtype;
      input.checked = m.dtype === selected;
      input.disabled = !usable(m.dtype) || state === 'busy';
      input.addEventListener('change', () => {
        selected = m.dtype;
        renderModels();
        updateEstimate();
      });
      const body = document.createElement('span');
      body.className = 'model-body';
      const tag = !usable(m.dtype) ? 'この端末では使えません' : m.dtype === active ? '使用中' : state === 'loading' && m.dtype === loadingDtype ? 'ダウンロード中' : cached.has(m.dtype) ? 'ダウンロード済み' : '未ダウンロード';
      const speed = usable(m.dtype) ? `128 トークンで${duration(timeFor(128, m.dtype))}・512 トークンで${duration(timeFor(512, m.dtype))}` : '';
      body.innerHTML = `<span class="model-head"><strong>${m.name}</strong><span class="model-size">${m.size}</span><span class="model-tag" data-tag="${tag}">${tag}</span></span><span class="model-note">${m.note}</span>${speed ? `<span class="model-speed">この端末での目安: ${speed}</span>` : ''}`;
      label.append(input, body);
      return label;
    }),
  );
  const need = selected !== active && state !== 'loading';
  modelAction.hidden = !need;
  if (need) {
    const m = modelOf(selected);
    modelAction.textContent = cached.has(selected) ? `${m.name} に切り替える` : `${m.name} をダウンロードして切り替える(${m.size})`;
    modelAction.disabled = state === 'busy';
  }
  modelNote.textContent = state === 'busy' ? '読んでいる間はモデルを切り替えられません。' : '';
}

function loadModel(d: Dtype) {
  state = 'loading';
  loadingDtype = d;
  busy(false);
  setStatus(`AIモデル ${modelOf(d).name} を準備しています…`, 0, true);
  renderModels();
  worker.postMessage({ type: 'load', dtype: d });
}

modelAction.addEventListener('click', () => loadModel(selected));

// ---- 読むトークン数の上限と、かかる時間の目安 ----

// この端末の速さ。Apple M1 で測った時間に対する倍率として、モデルと動かし方ごとに覚え、読むたびに測り直す
const speedKey = (d: Dtype, dev: Device) => `mind-canvas:speed:${d}:${dev}`;
const speedOf = (d: Dtype, dev: Device) => Number(localStorage.getItem(speedKey(d, dev))) || 1;
const timeFor = (n: number, d: Dtype = selected) => estimateMs(n, d, deviceFor(d)) * speedOf(d, deviceFor(d));

function duration(ms: number): string {
  const s = ms / 1000;
  if (s < 1) return '1秒未満';
  if (s < 60) return `約${Math.round(s)}秒`;
  if (s < 3600) return `約${Math.round(s / 60)}分`;
  const h = Math.floor(s / 3600);
  const m = Math.round((s % 3600) / 60);
  return m ? `約${h}時間${m}分` : `約${h}時間`;
}

const clampLimit = (v: number) => Math.round(Math.min(LIMIT_MAX, Math.max(LIMIT_MIN, v)));
let limit = clampLimit(Number(localStorage.getItem('mind-canvas:limit')) || LIMIT_DEFAULT);
// 入力中の文章のトークン数(モデルの準備ができるまでは文字数からの目安)
let textTokens = 0;
let exact = false;

function setLimit(v: number) {
  limit = clampLimit(v);
  localStorage.setItem('mind-canvas:limit', String(limit));
  limitInput.value = String(limit);
  for (const b of presets.querySelectorAll('button')) b.setAttribute('aria-pressed', String(Number(b.dataset.v) === limit));
  updateEstimate();
}

function updateEstimate() {
  const m = modelOf(active ?? selected);
  const dtype = active ?? selected;
  const measuredHere = localStorage.getItem(speedKey(dtype, deviceFor(dtype))) !== null;
  limitSummary.textContent = `${limit.toLocaleString()} トークンまで・${m.name}(上限いっぱいの長さなら${duration(timeFor(limit, dtype))})`;
  const n = Math.min(textTokens, limit);
  if (!text.value.trim()) {
    meter.textContent = '';
  } else {
    const count = `${exact ? '' : '約'}${textTokens.toLocaleString()} トークン`;
    const over = textTokens > limit ? `。上限を超えた後ろの${exact ? '' : '約'}${(textTokens - limit).toLocaleString()} トークンは読みません` : '';
    meter.textContent = `この文章は${count}。${m.name} で読むと${duration(timeFor(n, dtype))}${over}`;
  }
  estimate.textContent = `上限いっぱい(${limit.toLocaleString()} トークン)の文章を ${m.name} で読むと${duration(timeFor(limit, dtype))}かかります(${measuredHere ? 'この端末で測った速さ' : 'Apple M1 で測った速さ'})。`;
  // 目安の表: 上限ごとに、各モデルで読む時間
  guide.replaceChildren(
    ...LIMIT_PRESETS.map((v) => {
      const tr = document.createElement('tr');
      if (v === limit) tr.className = 'current';
      const cells = [`${v.toLocaleString()}`, `約${Math.round(v * 1.2).toLocaleString()}〜|${Math.round(v * 1.6).toLocaleString()}字`, ...MODELS.map((mm) => (usable(mm.dtype) ? duration(timeFor(v, mm.dtype)) : '—'))];
      cells.forEach((c, i) => {
        const td = document.createElement('td');
        // 字数は「〜」の後ろでだけ折り返せるよう、前後を折り返さない塊にする
        if (i === 1) td.append(...c.split('|').map((part) => Object.assign(document.createElement('span'), { textContent: part })));
        else td.textContent = c;
        if (i >= 2 && MODELS[i - 2].dtype === dtype) td.className = 'mine';
        tr.append(td);
      });
      return tr;
    }),
  );
  if (state !== 'busy' && state !== 'loading') renderModels();
}

for (const v of LIMIT_PRESETS) {
  const b = document.createElement('button');
  b.type = 'button';
  b.className = 'preset';
  b.dataset.v = String(v);
  b.textContent = v.toLocaleString();
  b.addEventListener('click', () => setLimit(v));
  presets.append(b);
}
limitInput.min = String(LIMIT_MIN);
limitInput.max = String(LIMIT_MAX);
limitInput.addEventListener('change', () => setLimit(Number(limitInput.value) || LIMIT_DEFAULT));

// 日本語はおよそ1.4文字で1トークン(実測で1.2〜1.6)。モデルの準備ができたら正確に数え直す
let countTimer = 0;
function recount() {
  const t = text.value;
  if (!exact) textTokens = Math.ceil(t.trim().length / 1.4);
  updateEstimate();
  clearTimeout(countTimer);
  countTimer = window.setTimeout(() => worker.postMessage({ type: 'count', text: t }), 150);
}
text.addEventListener('input', () => {
  exact = false;
  recount();
});

// ---- 状態の表示 ----

const mb = (b: number) => (b / 1024 / 1024).toFixed(0);

function setStatus(msg: string, progress?: number, loading = false) {
  statusBox.hidden = !msg;
  statusBox.classList.toggle('loading', loading);
  status.textContent = msg;
  bar.hidden = progress === undefined;
  if (progress !== undefined) barFill.style.width = `${(progress * 100).toFixed(1)}%`;
  // まだ絵を描いていなければ、絵の場所にも準備の様子を出す
  if (loading && !played) painter.idle(msg, progress);
}

// 「絵を創る」は、AIの準備ができるまで押せない見た目にする
function busy(on: boolean) {
  const ready = state === 'ready';
  create.disabled = !ready;
  create.textContent = state === 'loading' ? 'AIを準備中…' : state === 'busy' ? '読んでいます…' : state === 'failed' ? '準備できませんでした' : '絵を創る';
  create.classList.toggle('waiting', state === 'loading');
  cancel.hidden = !on;
  for (const b of examples.querySelectorAll('button')) b.disabled = !ready;
}

worker.onmessage = (e: MessageEvent<FromWorker>) => {
  const m = e.data;
  if (m.type === 'progress') {
    const name = modelOf(loadingDtype).name;
    // ダウンロード済みのモデルも、ブラウザの保存場所から読み込む間は同じ進み具合が届く
    const verb = cached.has(loadingDtype) ? 'この端末から読み込んでいます' : 'ダウンロードしています';
    setStatus(`AIモデル ${name} を${verb} ${Math.floor((m.loaded / m.total) * 100)}%(${mb(m.loaded)} / ${mb(m.total)} MB)。終わるまで「絵を創る」は押せません。`, m.loaded / m.total, true);
  } else if (m.type === 'ready') {
    state = 'ready';
    device = m.device;
    active = m.dtype;
    warm = false;
    selected = m.dtype;
    cached.add(m.dtype);
    localStorage.setItem('mind-canvas:model', m.dtype);
    busy(false);
    setStatus(`AIの準備ができました(${modelOf(m.dtype).name} を ${m.device === 'webgpu' ? 'WebGPU' : 'WebAssembly'} で動かしています)`);
    if (!played) painter.idle();
    renderModels();
    recount();
  } else if (m.type === 'count') {
    if (m.text !== text.value) return;
    textTokens = m.tokens;
    exact = true;
    updateEstimate();
  } else if (m.type === 'reading') {
    // 残り時間: ここまでの速さで、残りの推論の量を読む
    const left = m.cost > 0 ? ((m.totalCost - m.cost) * m.ms) / m.cost : timeFor(limit);
    setStatus(`AIが読んでいます ${Math.round((m.cost / m.totalCost) * 100)}%(残り${duration(left)})`, m.cost / m.totalCost);
  } else if (m.type === 'cancelled') {
    state = 'ready';
    busy(false);
    renderModels();
    setStatus('読むのを中止しました。');
  } else if (m.type === 'result') {
    state = 'ready';
    busy(false);
    renderModels();
    // 3秒以上かかる量を読んだときだけ、この端末の速さとして覚える(短い文章は誤差が大きい)。
    // モデルを読み込んで最初の1回は GPU の準備の時間が入るので数えない
    const dtype = active!;
    const expected = estimateMs(m.read, dtype, device);
    const firstRun = !warm;
    warm = true;
    if (expected >= 3000 && !firstRun) {
      const key = speedKey(dtype, device);
      const prev = Number(localStorage.getItem(key));
      const now = m.ms / expected;
      localStorage.setItem(key, String(prev ? (prev + now) / 2 : now));
      updateEstimate();
    }
    if (!m.reading.points.length) {
      setStatus('読み取れる文字がありませんでした。言葉を書いてから「絵を創る」を押してください。');
      return;
    }
    const skipped = m.tokens - m.read;
    setStatus(`${m.read.toLocaleString()} トークンを${duration(m.ms)}で読みました${skipped > 0 ? `(上限を超えた後ろの ${skipped.toLocaleString()} トークンは読んでいません)` : ''}。`);
    const reading = m.reading;
    const paragraphs = explain(reading, {
      read: m.read,
      total: m.tokens,
      limit,
      model: modelOf(dtype).name,
      device: device === 'webgpu' ? 'WebGPU' : 'WebAssembly',
      seconds: duration(m.ms),
    });
    pending = { reading, story: paragraphs };
    caption.textContent = '';
    drift.textContent = '';
    story.hidden = true;
    played = true;
    painter.play(reading, hash(lastText), reduceMotion.matches);
  } else {
    if (m.during === 'load') {
      // 切り替えに失敗したら、それまでのモデルに戻す(最初の読み込みの失敗は、再読み込みを促す)
      state = active ? 'ready' : 'failed';
      selected = active ?? selected;
      setStatus(active ? `${modelOf(loadingDtype).name} を準備できませんでした: ${m.message}。${modelOf(active).name} のまま使えます。` : `AIを準備できませんでした: ${m.message}。ページを再読み込みしてもう一度試してください。`);
      if (active) loadModel(active);
    } else {
      state = 'ready';
      setStatus(`AIが読めませんでした: ${m.message}`);
    }
    busy(false);
    renderModels();
  }
};

let lastText = '';
function run(value: string) {
  const t = value.trim();
  if (state !== 'ready') return;
  if (!t) {
    setStatus('文章を書いてから「絵を創る」を押してください。');
    text.focus();
    return;
  }
  state = 'busy';
  lastText = t;
  busy(true);
  renderModels();
  setStatus('AIが読みはじめました…', 0);
  worker.postMessage({ type: 'analyze', text: t, maxTokens: limit });
}

cancel.addEventListener('click', () => worker.postMessage({ type: 'cancel' }));
create.addEventListener('click', () => run(text.value));
text.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) run(text.value);
});

for (const ex of EXAMPLES) {
  const b = document.createElement('button');
  b.type = 'button';
  b.className = 'example';
  b.textContent = ex.length > 26 ? `${ex.slice(0, 24)}…(長い文章)` : ex;
  b.title = ex;
  b.addEventListener('click', () => {
    examplesBox.open = false;
    text.value = ex;
    exact = false;
    recount();
    run(ex);
  });
  // 例文のボタンは、青空文庫の案内の前に並べる
  examples.querySelector('.examples-more')!.before(b);
}

// 例文の一覧は文章の枠に重なるので、外を押したときと Esc で閉じる
document.addEventListener('click', (e) => {
  if (examplesBox.open && !examplesBox.contains(e.target as Node)) examplesBox.open = false;
});
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && examplesBox.open) {
    examplesBox.open = false;
    examplesBox.querySelector('summary')!.focus();
  }
});

// 完成した絵の文字(概念の名前と軸の名前)は最後に消えるが、あとから自由に出し入れできる
painter.onLabels = (shown) => {
  labels.textContent = shown ? '文字を消す' : '文字を表示';
  labels.setAttribute('aria-pressed', String(shown));
};
labels.addEventListener('click', () => painter.setLabels(!painter.labelsShown));

// 完成した絵を PNG で保存する(文字のない完成形を、画面より細かく描き直して保存する)
save.addEventListener('click', async () => {
  save.disabled = true;
  try {
    const blob = await painter.snapshot();
    if (!blob) return;
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `mind-canvas-${hash(lastText).toString(16)}.png`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 10000);
  } finally {
    save.disabled = false;
  }
});

// 全画面: 絵の枠だけを画面いっぱいに広げる(大きさが変わると、同じ絵をその大きさで描き直す)
if (document.fullscreenEnabled) {
  full.hidden = false;
  full.addEventListener('click', () => (document.fullscreenElement ? document.exitFullscreen() : frame.requestFullscreen()));
  document.addEventListener('fullscreenchange', () => {
    const on = document.fullscreenElement === frame;
    full.textContent = on ? '全画面を終える' : '全画面で見る';
    full.setAttribute('aria-pressed', String(on));
  });
}

setLimit(limit);
busy(false);

// 画面を開いたらすぐにモデルのダウンロードを始める。前回選んだモデルがダウンロード済みならそれを、無ければ q8 を使う
(async () => {
  [gpu] = await Promise.all([detectGpu(), detectCached()]);
  device = gpu === 'none' ? 'wasm' : 'webgpu';
  const saved = localStorage.getItem('mind-canvas:model') as Dtype | null;
  const first: Dtype = saved && MODELS.some((m) => m.dtype === saved) && cached.has(saved) && usable(saved) ? saved : 'q8';
  selected = first;
  loadModel(first);
})();

// 文字の形が決まってから描く(Canvas はウェブフォントの読み込みを待たない)
document.fonts.load('20px "Klee One"').then(() => document.fonts.load('12px "Murecho"')).finally(() => {
  if (!played) painter.idle(state === 'loading' ? status.textContent ?? undefined : undefined);
});
