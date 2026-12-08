// 主スレッドと Worker の間でやり取りするメッセージ
import type { Notice, Reading } from './analysis';

/** 画家に教えた言葉と、その馴染み(0〜1) */
export interface Taught {
  word: string;
  boost: number;
}

/** 使えるモデルの精度。q8 = 8bit 量子化(最初に読み込む)、fp16 = 半精度、fp32 = 単精度 */
export type Dtype = 'q8' | 'fp16' | 'fp32';
export type Device = 'webgpu' | 'wasm';

export type ToWorker =
  /** lite: メモリの少ない端末(スマホ)向けに、WebGPU を使わず WebAssembly だけで省メモリに動かす */
  | { type: 'load'; dtype: Dtype; lite: boolean }
  | { type: 'analyze'; text: string; maxTokens: number; taught: Taught[] }
  /** 最後に読んだ文章を、いまの語彙で読み直す(文章はもう一度読まない) */
  | { type: 'redraw'; taught: Taught[] }
  /** 新しく教えた言葉が、これまでの語彙のどれに最も近いかを調べる */
  | { type: 'learn'; word: string; taught: Taught[] }
  | { type: 'cancel' }
  | { type: 'count'; text: string };

export type FromWorker =
  | { type: 'progress'; loaded: number; total: number }
  /** ダウンロードの後の準備。session: モデルを展開している、concepts: 概念語を埋め込んでいる(done / total 語) */
  | { type: 'preparing'; step: 'session' | 'concepts'; done: number; total: number }
  | { type: 'ready'; device: Device; dtype: Dtype }
  /** 読んでいる途中。cost は推論した量(トークン数の和)で、残り時間の見積もりに使う */
  | { type: 'reading'; done: number; total: number; cost: number; totalCost: number; ms: number }
  /** redraw: 読み直し(文章は読み直していない)なら true。notice: 文章の中の、まだ名前を持っていないもの */
  | { type: 'result'; reading: Reading; tokens: number; read: number; ms: number; cost: number; notice: Notice[]; redraw: boolean }
  | { type: 'learned'; word: string; near: string; sim: number }
  | { type: 'cancelled' }
  | { type: 'count'; text: string; tokens: number }
  | { type: 'error'; message: string; during: 'load' | 'analyze' };
