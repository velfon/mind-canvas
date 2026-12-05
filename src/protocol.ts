// 主スレッドと Worker の間でやり取りするメッセージ
export type ToWorker = { type: 'load' } | { type: 'analyze'; text: string };

export type FromWorker =
  | { type: 'progress'; loaded: number; total: number }
  | { type: 'ready'; device: 'webgpu' | 'wasm' }
  | { type: 'result'; tokens: string[]; prefixes: Float32Array[]; anchors: Float32Array[]; references: Float32Array[] }
  | { type: 'error'; message: string };
