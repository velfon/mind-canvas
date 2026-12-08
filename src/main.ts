import './style.css';
import { hash, type Notice, type Reading } from './analysis';
import { CONCEPTS, EXAMPLES } from './concepts';
import { LIMIT_DEFAULT, LIMIT_MAX, LIMIT_MIN, LIMIT_PRESETS, estimateMs } from './cost';
import { explain } from './explain';
import { Painter, type Stage } from './painter';
import type { Device, Dtype, FromWorker } from './protocol';
import { hasFile } from './store';
import { MAX_LENGTH, MAX_WORDS, Vocabulary, level, sealCells, sealSvg, splitWords, type AddResult } from './vocab';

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
const retry = $<HTMLButtonElement>('retry');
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
const noticeBox = $('notice');
const noticeLede = $('notice-lede');
const noticeList = $('notice-list');
const redraws = [$<HTMLButtonElement>('redraw'), $<HTMLButtonElement>('redraw-2')];
const teachForm = $<HTMLFormElement>('teach');
const teachWord = $<HTMLInputElement>('teach-word');
const teachMsg = $('teach-msg');
const taughtList = $('taught-list');
const taughtCount = $('taught-count');
const taughtEmpty = $('taught-empty');
const painterSeal = $('painter-seal');
const painterStats = $('painter-stats');
const exportButton = $<HTMLButtonElement>('export');
const importButton = $<HTMLButtonElement>('import');
const importFile = $<HTMLInputElement>('import-file');
const forgetButton = $<HTMLButtonElement>('forget');

const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)');
let pending: { reading: Reading; story: string[] } | null = null;
let played = false;

const painter = new Painter(canvas, (s) => showStage(s));

// 画家に教えた言葉(あなたの画家)
const vocab = new Vocabulary();
/** 文章の中で、画家がまだ名前を持っていなかったもの */
let notices: Notice[] = [];
/** いま出している絵を描いたときの語彙(教えた言葉を改行でつないだもの)。描き直せないときは null */
let paintedWith: string | null = null;
/** 読ませた(描き直させた)ときの語彙 */
let requestedWith = '';
/** 最後に教えた言葉(覚えたときの知らせを、その言葉のものだけ出す) */
let lastTaught = '';
const vocabKey = () => vocab.words.map((w) => w.word).join('\n');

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

const esc = (s: string) => s.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]!);

// 教えた言葉は緑で出す(絵の中の名前と同じ色)
function q(r: Reading, i: number, strong = false): string {
  const a = r.anchors[i];
  const w = `『${esc(a.word)}』`;
  if (strong) return `<strong${a.mine ? ' class="mine"' : ''}>${w}</strong>`;
  return a.mine ? `<span class="mine">${w}</span>` : w;
}

function understanding(r: Reading): string {
  const words = r.top.slice(0, r.lit).map((i) => q(r, i, true)).join('');
  return `AIはこの文章を${words}に近いものとして理解しました。`;
}

function imaginedText(r: Reading): string {
  if (!r.imagined.length) return '';
  return `読みながら思い浮かべたもの(${r.imagined.length}): ${r.imagined.map((i) => q(r, i)).join('')}`;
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

// スマホ(iPhone・iPad・Android)とメモリの少ない端末。WebGPU を使わず、WebAssembly だけで省メモリに動かす。
// メモリが尽きるとブラウザはタブごと落とす(例外にならない)ので、落ちやすい動かし方を最初から避ける。
// ?lite=1 / ?lite=0 を付けると、どの端末でも切り替えて試せる
const lite = (() => {
  const q = new URLSearchParams(location.search).get('lite');
  if (q === '1' || q === '0') return q === '1';
  const ua = navigator.userAgent;
  const ipad = /Macintosh/.test(ua) && navigator.maxTouchPoints > 1;
  const memory = (navigator as Navigator & { deviceMemory?: number }).deviceMemory;
  return /iPhone|iPad|iPod|Android/.test(ua) || ipad || (memory !== undefined && memory <= 4);
})();

let worker: Worker;
// 'idle': スマホで、まだモデルを読み込みはじめていない(文章を書きはじめたら読み込む)
let state: 'idle' | 'loading' | 'ready' | 'busy' | 'failed' = lite ? 'idle' : 'loading';
let device: Device = !lite && 'gpu' in navigator ? 'webgpu' : 'wasm';
let active: Dtype | null = null;
let loadingDtype: Dtype = 'q8';
let selected: Dtype = 'q8';
let gpu: 'none' | 'f32' | 'f16' = 'none';
let warm = false;
const cached = new Set<Dtype>();

async function detectGpu() {
  if (lite) return 'none';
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

// fp32(470MB)はスマホのメモリに収まらない
const usable = (d: Dtype) => (d === 'fp16' ? gpu === 'f16' : d !== 'fp32' || !lite);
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
  modelNote.textContent = state === 'busy' ? '読んでいる間はモデルを切り替えられません。' : lite ? 'この端末ではメモリを節約するため、WebGPU を使わず WebAssembly で動かします。fp32 は大きすぎるので使えません。' : '';
}

// 読み込みの途中でタブが落ちると(スマホのメモリ不足など)、ページが開き直されて同じ読み込みを繰り返し、また落ちる。
// 読み込みの間だけ印を残し、次に開いたときに印が残っていたら、自動では読み込まずに知らせる。
// ふつうにページを離れたとき(pagehide)は印を消すので、残るのはタブが落ちたときと、ブラウザごと閉じたときだけ
const LOADING_KEY = 'mind-canvas:loading';
const markLoading = (d: Dtype | null) => (d ? localStorage.setItem(LOADING_KEY, d) : localStorage.removeItem(LOADING_KEY));
addEventListener('pagehide', () => markLoading(null));
addEventListener('pageshow', (e) => e.persisted && state === 'loading' && markLoading(loadingDtype));

// 読み込み中に何も届かない時間が続いたら、再試行できるようにする(ダウンロードが止まったときなど)
let lastHeard = 0;
let phase: 'download' | 'prepare' = 'download';
const STALL_MS = 30000;
setInterval(() => {
  if (state !== 'loading' || phase !== 'download' || !retry.hidden || performance.now() - lastHeard < STALL_MS) return;
  status.textContent += ' — 30秒以上進んでいません。通信が途切れたかもしれません。';
  retry.hidden = false;
}, 5000);

function startWorker() {
  worker?.terminate();
  worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
  worker.onmessage = onMessage;
  // Worker が読み込めない・例外で止まったとき(onmessage の error では届かない失敗)
  worker.onerror = (e) => {
    e.preventDefault();
    fail(`AIの処理が止まりました${e.message ? `(${e.message})` : ''}。`);
  };
  active = null;
}

function loadModel(d: Dtype) {
  state = 'loading';
  loadingDtype = d;
  phase = 'download';
  lastHeard = performance.now();
  retry.hidden = true;
  markLoading(d);
  busy(false);
  setStatus(`AIモデル ${modelOf(d).name} を準備しています…`, 0, true);
  renderModels();
  worker.postMessage({ type: 'load', dtype: d, lite });
}

// 準備できなかったとき。落ちずに理由を出し、「もう一度試す」を出す
function fail(message: string) {
  state = 'failed';
  queued = null;
  markLoading(null);
  const hint = lite ? 'メモリが足りない場合は、ほかのタブやアプリを閉じてから試してください。' : '';
  setStatus(`${message}${hint}`);
  retry.hidden = false;
  busy(false);
  renderModels();
}

// 「もう一度試す」: Worker を作り直して(前の試みのメモリを手放して)、q8 から準備しなおす
retry.addEventListener('click', () => {
  startWorker();
  selected = 'q8';
  loadModel('q8');
});

// スマホでは、モデルの準備を始める前に押された「絵を創る」の文章を覚えておき、準備ができたら読む
let queued: string | null = null;
function prepare() {
  if (state === 'idle') loadModel(selected);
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
// スマホでは、文章の枠に触れたときにモデルの準備を始める
text.addEventListener('focus', prepare);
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
  const ready = state === 'ready' || state === 'idle';
  create.disabled = !ready;
  create.textContent = state === 'loading' ? 'AIを準備中…' : state === 'busy' ? '読んでいます…' : state === 'failed' ? '準備できませんでした' : '絵を創る';
  create.classList.toggle('waiting', state === 'loading');
  cancel.hidden = !on;
  for (const b of examples.querySelectorAll('button')) b.disabled = !ready;
  renderNotice();
}

function onMessage(e: MessageEvent<FromWorker>) {
  const m = e.data;
  lastHeard = performance.now();
  if (m.type === 'progress') {
    if (phase !== 'download') return;
    const name = modelOf(loadingDtype).name;
    // ダウンロード済みのモデルも、ブラウザの保存場所から読み込む間は同じ進み具合が届く
    const verb = cached.has(loadingDtype) ? 'この端末から読み込んでいます' : 'ダウンロードしています';
    setStatus(`AIモデル ${name} を${verb} ${Math.floor((m.loaded / m.total) * 100)}%(${mb(m.loaded)} / ${mb(m.total)} MB)。終わるまで「絵を創る」は押せません。`, m.loaded / m.total, true);
  } else if (m.type === 'preparing') {
    // ダウンロードの後も、展開と概念語の準備に時間がかかる(スマホでは数十秒)。100% のまま止まって見えないように段階を出す
    phase = 'prepare';
    retry.hidden = true;
    if (m.step === 'session') setStatus(`AIモデル ${modelOf(loadingDtype).name} を展開しています…(端末によっては1分ほどかかります)`, 1, true);
    else setStatus(`AIが概念語を覚えています ${m.done} / ${m.total} 語…`, m.done / m.total, true);
  } else if (m.type === 'ready') {
    markLoading(null);
    retry.hidden = true;
    state = 'ready';
    device = m.device;
    active = m.dtype;
    // モデルを読み込み直すと、worker は最後に読んだ文章を忘れるので、描き直しはできない
    paintedWith = null;
    warm = false;
    selected = m.dtype;
    cached.add(m.dtype);
    localStorage.setItem('mind-canvas:model', m.dtype);
    busy(false);
    setStatus(`AIの準備ができました(${modelOf(m.dtype).name} を ${m.device === 'webgpu' ? 'WebGPU' : 'WebAssembly'} で動かしています)`);
    if (!played) painter.idle();
    renderModels();
    recount();
    if (queued) {
      const t = queued;
      queued = null;
      run(t);
    }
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
  } else if (m.type === 'learned') {
    if (vocab.has(m.word) && lastTaught === m.word) {
      const near = m.sim >= 0.9 ? `これまでの『${m.near}』とほとんど同じ意味に受け取っています。` : `これまでの言葉では『${m.near}』がいちばん近いものでした。`;
      teachMsg.textContent = `『${m.word}』を覚えました。${near}${played && paintedWith !== null ? '描き直すと、この言葉でも見た絵になります。' : '次に描く絵から、この言葉でも見ます。'}`;
    }
  } else if (m.type === 'result' && m.redraw) {
    state = 'ready';
    paintedWith = requestedWith;
    notices = m.notice;
    busy(false);
    renderModels();
    setStatus('いまの画家の語彙で描き直しました。');
    show(m.reading, m.ms, m.read, m.tokens);
  } else if (m.type === 'result') {
    state = 'ready';
    paintedWith = requestedWith;
    notices = m.notice;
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
    // 絵に現れた教えた言葉は、そのぶん画家に馴染んでいく(描き直しは数えない)
    const lit = m.reading.top.slice(0, m.reading.lit);
    vocab.record(m.reading.anchors.filter((a, j) => a.mine && (lit.includes(j) || m.reading.imagined.includes(j))).map((a) => a.word));
    show(m.reading, m.ms, m.read, m.tokens);
  } else {
    if (m.during === 'load') {
      // 切り替えに失敗したら、それまでのモデルに戻す(最初の読み込みの失敗は、「もう一度試す」を出す)
      // 通信の失敗は、ブラウザによって「Failed to fetch」(Chrome)・「Load failed」(Safari)などになる
      const network = /fetch|load failed|network/i.test(m.message) ? 'AIモデルをダウンロードできませんでした。通信状態を確かめてください' : '';
      if (!active) return fail(`${network || 'AIを準備できませんでした'}(${m.message})。`);
      state = 'ready';
      selected = active;
      markLoading(null);
      setStatus(`${modelOf(loadingDtype).name} を準備できませんでした: ${m.message}。${modelOf(active).name} のまま使えます。`);
      loadModel(active);
    } else {
      state = 'ready';
      setStatus(`AIが読めませんでした: ${m.message}`);
    }
    busy(false);
    renderModels();
  }
}

function show(reading: Reading, ms: number, read: number, total: number) {
  const paragraphs = explain(reading, {
    read,
    total,
    limit,
    model: modelOf(active!).name,
    device: device === 'webgpu' ? 'WebGPU' : 'WebAssembly',
    seconds: duration(ms),
  });
  pending = { reading, story: paragraphs };
  caption.textContent = '';
  drift.textContent = '';
  story.hidden = true;
  played = true;
  const words = requestedWith ? requestedWith.split('\n') : [];
  painter.seal = words.length ? sealCells(words) : null;
  painter.play(reading, hash(lastText), reduceMotion.matches);
  renderNotice();
}

let lastText = '';
function run(value: string) {
  const t = value.trim();
  if (state !== 'ready' && state !== 'idle') return;
  if (!t) {
    setStatus('文章を書いてから「絵を創る」を押してください。');
    text.focus();
    return;
  }
  if (state === 'idle') {
    queued = t;
    prepare();
    return;
  }
  state = 'busy';
  lastText = t;
  busy(true);
  renderModels();
  setStatus('AIが読みはじめました…', 0);
  requestedWith = vocabKey();
  notices = [];
  worker.postMessage({ type: 'analyze', text: t, maxTokens: limit, taught: vocab.taught() });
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

// ---- あなたの画家(教えた言葉) ----


function renderPainter() {
  const words = vocab.words.map((w) => w.word);
  painterSeal.innerHTML = sealSvg(sealCells(words), 60);
  painterSeal.classList.toggle('blank', !words.length);
  painterSeal.title = words.length ? '画家の印。教えた言葉ごとにマスが灯り、完成した絵の右上に押されます' : '最初の言葉を教えると、画家の印が生まれます';
  const stat = (label: string, n: number) => `<span class="stat"><span class="stat-label">${label}</span><b>${n.toLocaleString()}</b></span>`;
  painterStats.innerHTML = stat('生まれ持った言葉', CONCEPTS.length) + stat('教えた言葉', words.length) + stat('この画家で描いた絵', vocab.paintings);
  taughtCount.textContent = words.length ? `${words.length} / ${MAX_WORDS}` : '';
  taughtEmpty.hidden = words.length > 0;
  taughtList.replaceChildren(
    ...[...vocab.words].reverse().map((w) => {
      const li = document.createElement('li');
      li.className = 'word';
      const name = document.createElement('span');
      name.className = 'word-name';
      name.textContent = w.word;
      const meter = document.createElement('span');
      meter.className = 'word-meter';
      meter.dataset.level = String(level(w.uses));
      meter.title = w.uses ? `${w.uses} 枚の絵に現れ、画家に馴染んできました` : 'まだ絵に現れていません';
      meter.append(...[0, 1, 2, 3].map(() => document.createElement('i')));
      const remove = document.createElement('button');
      remove.type = 'button';
      remove.className = 'word-remove';
      remove.textContent = '×';
      remove.setAttribute('aria-label', `『${w.word}』を忘れさせる`);
      remove.addEventListener('click', () => {
        vocab.remove(w.word);
        teachMsg.textContent = `『${w.word}』を忘れました。`;
      });
      li.append(name, meter, remove);
      return li;
    }),
  );
  renderNotice();
}

// 絵の下に、文章の中で名前を持たなかったものと、語彙が変わったときの「描き直す」を出す
function renderNotice() {
  const dirty = played && paintedWith !== null && paintedWith !== vocabKey();
  noticeBox.hidden = !notices.length && !dirty;
  noticeLede.textContent = notices.length
    ? 'この文章には、画家がまだ名前を持っていないものがありました。教えると、次からその名前でも見ます。'
    : '画家の語彙が変わりました。描き直すと、いまの画家の見え方で描きます。';
  noticeList.replaceChildren(
    ...notices.map((n) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'notice-chip';
      const known = vocab.has(n.word);
      b.disabled = known;
      b.innerHTML = `<span class="nc-word">${known ? '✓' : '＋'} ${esc(n.word)}</span><span class="nc-near">${known ? '覚えました' : `いまは『${esc(n.near)}』`}</span>`;
      b.setAttribute('aria-label', known ? `『${n.word}』は覚えました` : `『${n.word}』を教える(いまは『${n.near}』として見ています)`);
      b.addEventListener('click', () => teach(n.word));
      return b;
    }),
  );
  for (const b of redraws) {
    b.hidden = !dirty;
    b.disabled = state !== 'ready';
  }
}

const refusal: Record<Exclude<AddResult, 'added'>, (w: string) => string> = {
  empty: () => '教える言葉を書いてください。',
  long: () => `一度に教えられるのは${MAX_LENGTH}字までです。`,
  base: (w) => `『${w}』は、画家が生まれ持っている言葉です。`,
  known: (w) => `『${w}』は、もう覚えています。`,
  full: () => `覚えられるのは${MAX_WORDS}語までです。使わない言葉を忘れさせてから教えてください。`,
};

// 「満員電車、祖母の台所」のように区切って書けば、それぞれを別の言葉として覚える
function teach(raw: string): boolean {
  const words = splitWords(raw);
  if (words.length > 1) return teachMany(words);
  const w = words[0] ?? '';
  const result = vocab.add(w);
  if (result !== 'added') {
    teachMsg.textContent = refusal[result](w);
    return false;
  }
  lastTaught = w;
  teachMsg.textContent = `『${w}』を覚えました。`;
  // これまでの語彙のどれに近いかを調べて知らせる(読んでいる間は、モデルが空くまで調べない)
  if (state === 'ready') worker.postMessage({ type: 'learn', word: w, taught: vocab.taught() });
  return true;
}

function teachMany(words: string[]): boolean {
  const added: string[] = [];
  const refused = new Set<string>();
  for (const w of words) {
    const result = vocab.add(w);
    if (result === 'added') added.push(w);
    else refused.add(refusal[result](w));
  }
  const learned = added.length ? `${added.map((w) => `『${w}』`).join('')}を覚えました。${played && paintedWith !== null ? '描き直すと、これらの言葉でも見た絵になります。' : ''}` : '';
  teachMsg.textContent = learned + [...refused].join('');
  return added.length > 0;
}

teachForm.addEventListener('submit', (e) => {
  e.preventDefault();
  if (teach(teachWord.value)) teachWord.value = '';
});

function redraw() {
  if (state !== 'ready' || !played) return;
  state = 'busy';
  busy(false);
  renderModels();
  setStatus('いまの画家の語彙で描き直しています…');
  requestedWith = vocabKey();
  worker.postMessage({ type: 'redraw', taught: vocab.taught() });
  frame.scrollIntoView({ behavior: reduceMotion.matches ? 'auto' : 'smooth', block: 'nearest' });
}
for (const b of redraws) b.addEventListener('click', redraw);

exportButton.addEventListener('click', () => {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([vocab.serialize()], { type: 'application/json' }));
  a.download = 'mind-canvas-painter.json';
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 10000);
});
importButton.addEventListener('click', () => importFile.click());
importFile.addEventListener('change', async () => {
  const file = importFile.files?.[0];
  importFile.value = '';
  if (!file) return;
  const added = vocab.merge(await file.text());
  teachMsg.textContent = added ? `${added} 語を読み込みました。` : '新しく覚える言葉はありませんでした。';
});
forgetButton.addEventListener('click', () => {
  if (!vocab.words.length && !vocab.paintings) return;
  if (!confirm('教えた言葉をすべて忘れさせ、生まれたときの画家に戻しますか?元には戻せません(書き出しておけば、あとで読み込めます)。')) return;
  vocab.clear();
  teachMsg.textContent = '教えた言葉をすべて忘れました。';
});

vocab.onChange = renderPainter;
renderPainter();

startWorker();
setLimit(limit);
busy(false);

// パソコンでは、画面を開いたらすぐにモデルのダウンロードを始める。前回選んだモデルがダウンロード済みならそれを、無ければ q8 を使う。
// スマホでは、文章の枠に触れるか「絵を創る」・例文を押すまで待つ(開いただけで約120MBを落としてメモリを使わないように)。
// 前回の読み込みの途中でタブが落ちていたら、自動では始めずに知らせる
(async () => {
  [gpu] = await Promise.all([detectGpu(), detectCached()]);
  device = gpu === 'none' ? 'wasm' : 'webgpu';
  const saved = localStorage.getItem('mind-canvas:model') as Dtype | null;
  const crashed = localStorage.getItem(LOADING_KEY);
  markLoading(null);
  const first: Dtype = !crashed && saved && MODELS.some((m) => m.dtype === saved) && cached.has(saved) && usable(saved) ? saved : 'q8';
  selected = first;
  if (crashed) {
    state = 'idle';
    busy(false);
    renderModels();
    setStatus(`前回はAIモデル(${modelOf(crashed as Dtype)?.name ?? crashed})の準備の途中でページが閉じられました。メモリが足りずにブラウザに閉じられた可能性があります。${lite ? 'ほかのタブやアプリを閉じてから、' : ''}文章を書くか「絵を創る」を押すと、${modelOf(first).name} で準備しなおします。`);
  } else if (lite) {
    renderModels();
    setStatus(`この端末ではメモリを節約するため、文章の枠に触れたときにAIモデル(${modelOf(first).name}・${modelOf(first).size})を準備します。`);
  } else loadModel(first);
})();

// 文字の形が決まってから描く(Canvas はウェブフォントの読み込みを待たない)
document.fonts.load('20px "Klee One"').then(() => document.fonts.load('12px "Murecho"')).finally(() => {
  if (!played) painter.idle(state === 'loading' ? status.textContent ?? undefined : undefined);
});
