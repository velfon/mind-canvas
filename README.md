# mind-canvas

書いた文章をブラウザの中のAIが読み、その「読み方」と「理解のしかた」を一枚の絵にするウェブアプリ。
描くのは書かれた物の姿ではなく、AIの内部で起きていること(トークンへの分割、意味の空間での位置の移り変わり、近いと判断した概念)。

- 公開先: https://mind-canvas.lovenf.workers.dev (Cloudflare Workers の静的配信)
- 構成: Vite + TypeScript の静的サイト。サーバ側の処理は無い

## 開発

```bash
npm install
npm run dev      # http://localhost:5173
npm run build    # 型チェック + dist/ へのビルド
npm run deploy   # ビルドして Cloudflare Workers へデプロイ(wrangler)
```

## AI(ブラウザ内推論)

- モデル: [Xenova/multilingual-e5-small](https://huggingface.co/Xenova/multilingual-e5-small) の量子化版(`q8`、約118MB)。
  Transformers.js(`@huggingface/transformers`)で Web Worker の中で動かす(`src/worker.ts`)。
- モデルは Hugging Face の CDN から、推論エンジン(onnxruntime-web)の wasm は jsDelivr から実行時に読む。
  wasm を同梱すると 27MB になり Cloudflare の静的ファイルの上限(25MiB)を超えるので、`vite.config.ts` で wasm を含まない版を選んでいる。
- WebGPU が使えれば WebGPU、使えないか実行に失敗したら WebAssembly で動かす。
- スマホ(iPhone・iPad・Android)とメモリ4GB以下の端末は省メモリで動かす: WebGPU を使わず WebAssembly だけ(推論エンジンも小さい通常版)、
  一度にまとめて推論する量を 1/4、fp32 は選べない、モデルは文章の枠に触れたときに読み込む。`?lite=1` / `?lite=0` で切り替えて試せる。
- 読み込みの途中でタブが落ちたら(メモリ不足でブラウザに閉じられたとき)、次に開いたときは自動で読み込まずに知らせる(落ちて開き直すのを繰り返さないため)。
- モデルの読み込みは、入力欄に触れるか「絵を創る」を押したときに始まる(ページを開いただけではダウンロードしない)。

## 視覚化の仕組み

1. **読む** — モデルのトークナイザで文章をトークンに分ける。「▁」だけのトークン(語の区切り)は次のトークンと一緒に扱う。
2. **意味の空間へ** — 先頭から i 個目のトークンまでを読んだ時点の文章をそれぞれ埋め込む(e5 の作法どおり `query: ` を付け、平均プーリング)。
   最後の1つが文章全体の埋め込み。これと概念語の埋め込みをまとめて主成分分析し、第1・第2主成分を位置、第1〜第3主成分を RGB にする。
   点の大きさは、そのトークンを読んで埋め込みがどれだけ動いたか。
3. **理解** — 40の概念語(`src/concepts.ts`)と文章全体の近さを比べ、上位3つを光らせる。
   どの文章の埋め込みも互いに似ているので、概念語の平均ベクトルを引いてからコサイン類似度を取る。
   さらに、ありふれた参照文12文との近さの半分を差し引く(差し引かないと、過去形の文ならどれも『過去』が上位に来る)。
   読み進める途中で最も近かった概念の移り変わりも文章で示す。
4. **絵として定着** — 軌跡に沿って流れ、照らされた概念のまわりを巡る粒子の線で仕上げる。
   乱数は文章のハッシュを種にしているので、同じ文章・同じ画面の大きさなら毎回同じ絵になる。

計算は `src/analysis.ts`、描画は `src/painter.ts`。

## ロリポップ！デプロイナウ(写しの公開)

- 公開先: https://mind-canvas.lolipop-now.app (プロジェクト ID `01M93B7C8M57TRXEJ4CJ31XDXQ`、`.lolipop/project.json`)
- ビルド設定は「静的サイト・ビルドなし・出力 `.`」。手元でビルドした `dist/` をそのまま上げる。

```bash
npm run deploy:lolipop
```

- `lolipop deploy --dir dist` は `.gitignore` の `dist` を見て「deploy 対象のファイルがありません」になる(2026-12-06 に確認)。
  そのため `dist/` をリポジトリの外(`$TMPDIR/mind-canvas-dist`)に写してから上げている。
- デプロイナウは `public/_headers` を読まないので、セキュリティヘッダ(CSP など)は Cloudflare 側にだけ付く。

## 注意

- Hugging Face は Referer が `*.workers.dev` のモデル取得に 404 を返す(2026-12-05 に確認)。
  `public/_headers` の `Referrer-Policy: no-referrer` はそのため。外すと Cloudflare 版でモデルが読めなくなる。
- CSP の `script-src` の `blob:` は、Transformers.js が推論エンジンのローダを blob URL にして読むために要る。
