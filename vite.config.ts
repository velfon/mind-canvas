import { defaultClientConditions, defineConfig } from 'vite';

export default defineConfig({
  resolve: {
    // 推論エンジン(onnxruntime-web)の wasm は実行時に jsDelivr から読む(Transformers.js の既定)。
    // 同梱すると 27MB になり Cloudflare の静的ファイルの上限(25MiB)を超えるので、wasm を含まない版を使う
    conditions: ['onnxruntime-web-use-extern-wasm', ...defaultClientConditions],
  },
  // 「このサイトについて」(about.html)も別のページとして出力する
  build: {
    rolldownOptions: {
      input: { main: 'index.html', about: 'about.html' },
    },
  },
  // Worker の中でもモジュールを import するので ES モジュールとして出力する
  // Worker はページと別に CSP を受け取る(Worker スクリプト自身のレスポンスヘッダが効く)。
  // /assets/* と同じ1年キャッシュにすると CSP を変えても古いヘッダのまま動き続けるので、
  // 別ディレクトリ(/worker/)に出して _headers で毎回再検証させる
  worker: {
    format: 'es',
    rolldownOptions: {
      output: { entryFileNames: 'worker/[name]-[hash].js', chunkFileNames: 'worker/[name]-[hash].js' },
    },
  },
});
