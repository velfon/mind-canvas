// 読む時間の見積もり。主スレッド(設定の目安表示)と Worker(進み具合)の両方で同じ式を使う。
import type { Device, Dtype } from './protocol';
//
// 読み進める過程を描くために、先頭から 1, 2, …, N トークンまでを読んだ時点の文章をそれぞれ推論する。
// 系列の長さの和はおよそ N²/2 なので、512 トークンまでは N² の勢いで重くなる。モデルが一度に読めるのは
// 512 トークンまでなので、それより長い文章は直近の WINDOW トークンだけを見て読み進め、そこから先は N にほぼ比例する。

/** モデル(multilingual-e5-small)が一度に受け取れる系列の長さ */
export const MODEL_MAX = 512;
/** 系列のうち本文以外に使う分([CLS] "query:" … [SEP]) */
export const OVERHEAD = 5;
/** 本文として一度に読めるトークン数 */
export const WINDOW = MODEL_MAX - OVERHEAD;
/** 「いま読んでいる所」として見る直近のトークン数。文章の場面ごとの意味を取り出す(12 で場面の移り変わりが最もよく追えた) */
export const LOCAL = 12;

/** 長さ L の系列1本の推論の重さ(読んでいる途中の進み具合と、残り時間の割合に使う) */
export const seqCost = (L: number) => L;

// 上限いっぱいの文章を読み終えるまでの時間(ミリ秒)を、Apple M1 の Chrome で実測した値。
// [トークン数, ミリ秒]。WINDOW を超えた先は、1トークン進むごとに perToken ミリ秒ずつ増える(実測でほぼ一定)。
// local は「いま読んでいる所」(直近 LOCAL トークン)を読む分で、1トークンあたりの時間。
type Measured = { points: [number, number][]; perToken: number; local: number };
const Q8: Measured = { points: [[16, 900], [32, 2100], [64, 5464], [128, 15084], [256, 49062], [512, 196672]], perToken: 670, local: 24 };
const FP16: Measured = { points: [[16, 150], [32, 280], [64, 506], [128, 1214], [256, 4370], [512, 19690]], perToken: 54, local: 1.8 };
// WebGPU の fp32 は、同じ推論で fp16 の 0.77 倍の時間だった(64本×69トークンで 0.64秒 → 0.49秒)
const FP32_GPU: Measured = { points: FP16.points.map(([n, ms]) => [n, ms * 0.77]), perToken: FP16.perToken * 0.77, local: FP16.local * 0.77 };

/** モデルと動かし方ごとの実測。q8 は WebGPU でも WebAssembly でもほぼ同じ速さ、fp32 の WebAssembly も q8 とほぼ同じ */
export function measured(dtype: Dtype, device: Device): Measured {
  if (dtype === 'fp16') return FP16;
  if (dtype === 'fp32' && device === 'webgpu') return FP32_GPU;
  return Q8;
}

/** n トークンを読む時間の目安(ミリ秒)。実測点の間は両対数で補間する */
export function estimateMs(n: number, dtype: Dtype, device: Device): number {
  const { points, perToken, local } = measured(dtype, device);
  const [lastN, lastMs] = points[points.length - 1];
  let ms: number;
  if (n >= lastN) ms = lastMs + (n - lastN) * perToken;
  else if (n <= points[0][0]) ms = points[0][1];
  else {
    let i = 1;
    while (points[i][0] < n) i++;
    const [n0, t0] = points[i - 1];
    const [n1, t1] = points[i];
    const u = Math.log(n / n0) / Math.log(n1 / n0);
    ms = Math.exp(Math.log(t0) + u * Math.log(t1 / t0));
  }
  return ms + n * local;
}

export const LIMIT_MIN = 16;
export const LIMIT_MAX = 32768;
export const LIMIT_DEFAULT = 128;
export const LIMIT_PRESETS = [64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768];
