import './style.css';
import { hash, read, type Reading } from './analysis';
import { CONCEPTS, EXAMPLES } from './concepts';
import { LIT, Painter, type Stage } from './painter';
import type { FromWorker } from './protocol';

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

const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)');
let pending: Reading | null = null;
let played = false;

const painter = new Painter(canvas, (s) => showStage(s));

function showStage(s: Stage) {
  stages.forEach((li, i) => {
    li.classList.toggle('done', i < s);
    li.classList.toggle('now', i === s);
    if (i === s) li.setAttribute('aria-current', 'step');
    else li.removeAttribute('aria-current');
  });
  // 解釈の言葉は「理解」の段階で出す
  if (s >= 2 && pending) {
    caption.innerHTML = understanding(pending);
    drift.textContent = driftText(pending);
    pending = null;
  }
}

const q = (i: number) => `『${CONCEPTS[i]}』`;

function understanding(r: Reading): string {
  const [a, b, c] = r.top.slice(0, LIT).map((i) => r.anchors[i].score);
  // 3番目が2番目に十分近いときだけ3つ挙げる
  const n = c > 0 && b - c < (a - b) * 0.6 + 0.01 ? 3 : 2;
  const words = r.top.slice(0, n).map((i) => `<strong>${q(i)}</strong>`).join('');
  return `AIはこの文章を${words}に近いものとして理解しました。`;
}

function driftText(r: Reading): string {
  const d = r.drift;
  if (d.length === 1) return `読みはじめから読み終えるまで、ずっと${q(d[0])}の近くを進みました。`;
  // 途中で立ち寄った概念は、最初と最後に出てくるものを除いて2つまで挙げる
  const mid = [...new Set(d.slice(1, -1))].filter((i) => i !== d[0] && i !== d[d.length - 1]).slice(0, 2);
  const via = mid.length ? `${mid.map(q).join('、')}を経て、` : '';
  return `読みはじめは${q(d[0])}を思い浮かべ、${via}読み終えるころには${q(d[d.length - 1])}へ移りました。`;
}

// ---- モデル(Worker) ----

const worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
let state: 'idle' | 'loading' | 'ready' | 'busy' = 'idle';
let queued: string | null = null;

const mb = (b: number) => (b / 1024 / 1024).toFixed(0);

function setStatus(msg: string, progress?: number) {
  statusBox.hidden = !msg;
  status.textContent = msg;
  bar.hidden = progress === undefined;
  if (progress !== undefined) barFill.style.width = `${(progress * 100).toFixed(1)}%`;
}

worker.onmessage = (e: MessageEvent<FromWorker>) => {
  const m = e.data;
  if (m.type === 'progress') {
    setStatus(`AIモデルをダウンロードしています ${Math.floor((m.loaded / m.total) * 100)}%(${mb(m.loaded)} / ${mb(m.total)} MB)`, m.loaded / m.total);
  } else if (m.type === 'ready') {
    state = 'ready';
    setStatus(`AIの準備ができました(${m.device === 'webgpu' ? 'WebGPU' : 'WebAssembly'} で動いています)`);
    if (queued !== null) run(queued);
  } else if (m.type === 'result') {
    state = 'ready';
    create.disabled = false;
    if (!m.prefixes.length) {
      setStatus('読み取れる文字がありませんでした。言葉を書いてから「絵を創る」を押してください。');
      return;
    }
    const reading = read(m.tokens, m.prefixes, m.anchors, m.references);
    pending = reading;
    caption.textContent = '';
    drift.textContent = '';
    played = true;
    painter.play(reading, hash(lastText), reduceMotion.matches);
  } else {
    state = state === 'loading' ? 'idle' : 'ready';
    create.disabled = false;
    setStatus(`AIを動かせませんでした: ${m.message}。ページを再読み込みしてもう一度試してください。`);
  }
};

function ensureLoaded() {
  if (state !== 'idle') return;
  state = 'loading';
  setStatus('AIモデルを準備しています…', 0);
  worker.postMessage({ type: 'load' });
}

let lastText = '';
function run(value: string) {
  const t = value.trim();
  if (!t) {
    setStatus('文章を書いてから「絵を創る」を押してください。');
    text.focus();
    return;
  }
  if (state !== 'ready') {
    queued = t;
    ensureLoaded();
    return;
  }
  queued = null;
  state = 'busy';
  lastText = t;
  create.disabled = true;
  worker.postMessage({ type: 'analyze', text: t });
}

// 最初に触れたときにモデルの読み込みを始める(ページを開いただけでは約120MBを落とさない)
text.addEventListener('focus', ensureLoaded, { once: true });
create.addEventListener('click', () => run(text.value));
text.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) run(text.value);
});

const examples = $('examples');
for (const ex of EXAMPLES) {
  const b = document.createElement('button');
  b.type = 'button';
  b.className = 'example';
  b.textContent = ex;
  b.addEventListener('click', () => {
    text.value = ex;
    run(ex);
  });
  examples.append(b);
}

// 文字の形が決まってから描く(Canvas はウェブフォントの読み込みを待たない)
document.fonts.load('20px "Klee One"').then(() => document.fonts.load('12px "Murecho"')).finally(() => {
  if (!played) painter.idle();
});
