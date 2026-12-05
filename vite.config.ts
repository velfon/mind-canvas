import { defaultClientConditions, defineConfig } from 'vite';

export default defineConfig({
  resolve: {
    // 推論エンジン(onnxruntime-web)の wasm は実行時に jsDelivr から読む(Transformers.js の既定)。
    // 同梱すると 27MB になり Cloudflare の静的ファイルの上限(25MiB)を超えるので、wasm を含まない版を使う
    conditions: ['onnxruntime-web-use-extern-wasm', ...defaultClientConditions],
  },
  // Worker の中でもモジュールを import するので ES モジュールとして出力する
  worker: { format: 'es' },
});
