// ダウンロードしたモデルをブラウザに残す仕組み。
// Transformers.js は既定で Cache Storage に保存するが、Chrome では 470MB の fp32 のモデルの保存が
// 「Unexpected internal error」で失敗する(235MB の fp16 は保存できる)。そこで、大きなファイルは
// ブラウザの中のファイル置き場(Origin Private File System)に書き、小さなファイルは従来どおり Cache Storage に置く。
// 読むときは両方を探すので、以前の版で Cache Storage に保存したモデルもそのまま使える。

export const CACHE_NAME = 'transformers-cache';
const DIR = 'mind-canvas-models';
/** これより大きいファイルはファイル置き場に書く */
const LARGE = 250e6;

// URL からファイル名を作る(URL の記号をそのまま名前に使えないので、短い要約値と元のファイル名をつなぐ)
function fileName(url: string): string {
  let h = 0x811c9dc5;
  for (let i = 0; i < url.length; i++) {
    h ^= url.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return `${(h >>> 0).toString(16)}-${url.split('/').pop()}`;
}

async function dir(): Promise<FileSystemDirectoryHandle> {
  return (await navigator.storage.getDirectory()).getDirectoryHandle(DIR, { create: true });
}

const keyOf = (k: RequestInfo | URL) => (typeof k === 'string' ? k : k instanceof URL ? k.href : k.url);

/** Transformers.js の env.customCache に渡す、Cache Storage と同じ形(match と put)のキャッシュ */
export const modelCache = {
  async match(key: RequestInfo | URL): Promise<Response | undefined> {
    const url = keyOf(key);
    try {
      const hit = await (await caches.open(CACHE_NAME)).match(url);
      if (hit) return hit;
    } catch {
      // Cache Storage が使えなければ、ファイル置き場だけを探す
    }
    try {
      const d = await dir();
      // 書き終えた印(.ok)があるものだけを使う。途中で閉じられたファイルは使わない
      await d.getFileHandle(`${fileName(url)}.ok`);
      const file = await (await d.getFileHandle(fileName(url))).getFile();
      return new Response(file, { headers: { 'content-length': String(file.size) } });
    } catch {
      return undefined;
    }
  },

  async put(key: RequestInfo | URL, response: Response): Promise<void> {
    const url = keyOf(key);
    const size = Number(response.headers.get('content-length')) || 0;
    if (size < LARGE) {
      try {
        await (await caches.open(CACHE_NAME)).put(url, response.clone());
        return;
      } catch {
        // 入らなければファイル置き場に書く
      }
    }
    const d = await dir();
    const name = fileName(url);
    await d.removeEntry(`${name}.ok`).catch(() => undefined);
    const handle = await d.getFileHandle(name, { create: true });
    // Worker の中なので、同期アクセスで少しずつ書く(大きなファイルを一度にメモリへ写さない)
    const access = await (handle as FileSystemFileHandle & { createSyncAccessHandle(): Promise<SyncAccess> }).createSyncAccessHandle();
    try {
      access.truncate(0);
      const reader = response.body!.getReader();
      let at = 0;
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        access.write(value, { at });
        at += value.byteLength;
      }
      access.flush();
    } finally {
      access.close();
    }
    await d.getFileHandle(`${name}.ok`, { create: true });
  },
};

interface SyncAccess {
  write(data: BufferSource, opts: { at: number }): number;
  truncate(size: number): void;
  flush(): void;
  close(): void;
}

/** そのファイル(URL の末尾)がダウンロード済みか。画面でモデルの状態を出すのに使う */
export async function hasFile(urlSuffix: string): Promise<boolean> {
  try {
    const keys = await (await caches.open(CACHE_NAME)).keys();
    if (keys.some((k) => k.url.includes('multilingual-e5-small') && k.url.endsWith(urlSuffix))) return true;
  } catch {
    // 続けてファイル置き場を探す
  }
  try {
    const d = await dir();
    const want = `-${urlSuffix.split('/').pop()}.ok`;
    for await (const name of (d as FileSystemDirectoryHandle & { keys(): AsyncIterable<string> }).keys()) if (name.endsWith(want)) return true;
  } catch {
    // ファイル置き場も使えない
  }
  return false;
}
