// 主スレッドと Worker の間でやり取りするメッセージ
import type { Reading } from './analysis';

/** 使えるモデルの精度。q8 = 8bit 量子化(最初に読み込む)、fp16 = 半精度、fp32 = 単精度 */
export type Dtype = 'q8' | 'fp16' | 'fp32';
export type Device = 'webgpu' | 'wasm';

export type ToWorker =
  | { type: 'load'; dtype: Dtype }
  | { type: 'analyze'; text: string; maxTokens: number }
  | { type: 'cancel' }
  | { type: 'count'; text: string };

export type FromWorker =
  | { type: 'progress'; loaded: number; total: number }
  | { type: 'ready'; device: Device; dtype: Dtype }
  /** 読んでいる途中。cost は推論した量(トークン数の和)で、残り時間の見積もりに使う */
  | { type: 'reading'; done: number; total: number; cost: number; totalCost: number; ms: number }
  | { type: 'result'; reading: Reading; tokens: number; read: number; ms: number; cost: number }
  | { type: 'cancelled' }
  | { type: 'count'; text: string; tokens: number }
  | { type: 'error'; message: string; during: 'load' | 'analyze' };
