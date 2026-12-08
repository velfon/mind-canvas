// 画家に教えた言葉を、この端末のブラウザ(localStorage)に保存する。どこにも送らない。
// 生まれ持った概念語(CONCEPTS)はどの画家も同じで、教えた言葉だけがその人の画家の個性になる。
import { hash } from './analysis';
import { CONCEPTS } from './concepts';
import type { Taught } from './protocol';

export interface Word {
  word: string;
  /** 教えた時刻(ミリ秒) */
  at: number;
  /** 絵の理解か、読みながら思い浮かべたものとして現れた回数 */
  uses: number;
}

/** 覚えられる言葉の数。語彙が増えるほど、長い文章を読むときの計算が増える */
export const MAX_WORDS = 200;
export const MAX_LENGTH = 20;
/** 何回絵に現れたら、いちばん馴染んだとみなすか */
export const FAMILIAR = 10;

const KEY = 'mind-canvas:painter';
const BASE = new Set<string>(CONCEPTS);

export type AddResult = 'added' | 'empty' | 'long' | 'base' | 'known' | 'full';

/** 入力をそろえる(全角英数を半角に、半角カナを全角に、空白を1つに) */
export const clean = (s: string) => s.normalize('NFKC').replace(/\s+/g, ' ').trim();

/** 読点・カンマ・セミコロン・改行で区切って、いくつかの言葉に分ける(全角の「,」「;」もそろえてから区切る) */
export const splitWords = (raw: string) => raw.normalize('NFKC').split(/[、,;\n]/).map(clean).filter(Boolean);

/** 馴染みの段階(0〜4)。絵に現れるほど上がる */
export const level = (uses: number) => (uses <= 0 ? 0 : uses < 3 ? 1 : uses < 6 ? 2 : uses < FAMILIAR ? 3 : 4);

export class Vocabulary {
  words: Word[] = [];
  /** この画家で描いた絵の数(描き直しは数えない) */
  paintings = 0;
  onChange: () => void = () => {};

  constructor() {
    try {
      const d = JSON.parse(localStorage.getItem(KEY) ?? 'null');
      if (d && Array.isArray(d.words)) {
        this.words = d.words
          .filter((w: Partial<Word>) => typeof w?.word === 'string' && clean(w.word) && !BASE.has(clean(w.word)))
          .map((w: Partial<Word>) => ({ word: clean(w.word!), at: Number(w.at) || Date.now(), uses: Math.max(0, Number(w.uses) || 0) }))
          .slice(0, MAX_WORDS);
        this.paintings = Math.max(0, Number(d.paintings) || 0);
      }
    } catch {
      // 壊れた保存内容は読まない(新しい画家として始める)
    }
  }

  private save() {
    try {
      localStorage.setItem(KEY, JSON.stringify({ version: 1, paintings: this.paintings, words: this.words }));
    } catch {
      // 保存できなくても、開いている間は覚えている
    }
    this.onChange();
  }

  has(word: string): boolean {
    return this.words.some((w) => w.word === word);
  }

  /** 教えられるかを確かめる(教えはしない) */
  check(raw: string): AddResult {
    const word = clean(raw);
    if (!word) return 'empty';
    if ([...word].length > MAX_LENGTH) return 'long';
    if (BASE.has(word)) return 'base';
    if (this.has(word)) return 'known';
    if (this.words.length >= MAX_WORDS) return 'full';
    return 'added';
  }

  add(raw: string, uses = 0): AddResult {
    const result = this.check(raw);
    if (result !== 'added') return result;
    this.words.push({ word: clean(raw), at: Date.now(), uses });
    this.save();
    return result;
  }

  remove(word: string) {
    this.words = this.words.filter((w) => w.word !== word);
    this.save();
  }

  clear() {
    this.words = [];
    this.paintings = 0;
    this.save();
  }

  /** 読ませるときに worker へ渡す形 */
  taught(): Taught[] {
    return this.words.map((w) => ({ word: w.word, boost: Math.min(1, w.uses / FAMILIAR) }));
  }

  /** 新しく描いた絵に現れた教えた言葉を数える */
  record(used: string[]) {
    this.paintings++;
    for (const w of this.words) if (used.includes(w.word)) w.uses++;
    this.save();
  }

  /** 別の端末へ持ち運ぶための書き出し(JSON) */
  serialize(): string {
    return JSON.stringify({ app: 'mind-canvas', kind: 'painter', version: 1, exported: new Date().toISOString(), paintings: this.paintings, words: this.words }, null, 2);
  }

  /** 書き出したもの(JSON)か、1行に1語のテキストを読み込み、まだ知らない言葉だけを足す。足した数を返す */
  merge(text: string): number {
    let list: { word: string; uses?: number }[];
    try {
      const d = JSON.parse(text);
      list = Array.isArray(d?.words) ? d.words.filter((w: { word?: unknown }) => typeof w?.word === 'string') : [];
    } catch {
      list = splitWords(text).map((word) => ({ word }));
    }
    let added = 0;
    for (const w of list) {
      if (this.check(w.word) !== 'added') continue;
      this.words.push({ word: clean(w.word), at: Date.now(), uses: Math.max(0, Number(w.uses) || 0) });
      added++;
    }
    if (added) this.save();
    return added;
  }
}

/** 印の大きさ(7×7 のマス。左右対称で、左の4列を言葉が埋める) */
export const SEAL = 7;

/**
 * 画家の印。教えた言葉ごとに、言葉から決まるマスが1つ灯る(左右対称に写す)。
 * 同じマスに言葉が重なるほど濃くなるので、印は語彙とともに少しずつ育ち、語彙が違えば別の印になる。
 * 返すのは 7×7 のマスの濃さ(0 は空き)
 */
export function sealCells(words: string[]): number[] {
  const half = Math.ceil(SEAL / 2);
  const count = new Array<number>(SEAL * half).fill(0);
  for (const w of words) {
    const h = hash(w);
    count[(h % SEAL) * half + ((h >>> 8) % half)]++;
  }
  const cells = new Array<number>(SEAL * SEAL).fill(0);
  for (let r = 0; r < SEAL; r++)
    for (let c = 0; c < half; c++) {
      const k = count[r * half + c];
      const a = k ? Math.min(1, 0.42 + 0.2 * (k - 1)) : 0;
      cells[r * SEAL + c] = a;
      cells[r * SEAL + (SEAL - 1 - c)] = a;
    }
  return cells;
}

/** 画面に出す印(SVG)。絵の右上に押す印と同じ形 */
export function sealSvg(cells: number[], size: number): string {
  const pad = 2.2;
  const cell = (10 - pad * 2) / SEAL;
  const rects = cells
    .map((a, i) => (a ? `<rect x="${(pad + (i % SEAL) * cell + 0.08).toFixed(2)}" y="${(pad + Math.floor(i / SEAL) * cell + 0.08).toFixed(2)}" width="${(cell - 0.16).toFixed(2)}" height="${(cell - 0.16).toFixed(2)}" fill-opacity="${a.toFixed(2)}"/>` : ''))
    .join('');
  return `<svg class="seal" viewBox="0 0 10 10" width="${size}" height="${size}" aria-hidden="true"><rect class="seal-frame" x="0.5" y="0.5" width="9" height="9" rx="1.6"/><g class="seal-cells">${rects}</g></svg>`;
}
