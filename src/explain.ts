// 1枚の絵について、AIが文章をどう読み、何を思い浮かべ、どう理解したから、この絵になったのかを文章で説明する。
// すべて読み取りの結果(Reading)から決まるので、同じ文章・同じ上限・同じモデルなら同じ説明になる。
import type { Reading } from './analysis';
import { LOCAL } from './cost';

export interface Context {
  /** 実際に読んだトークン数と、文章全体のトークン数 */
  read: number;
  total: number;
  limit: number;
  model: string;
  device: string;
  seconds: string;
}

const esc = (s: string) => s.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]!);
// 教えた言葉は、生まれ持った概念語と見分けられるように印を付ける(画面では緑で出す)
const word = (w: string, mine: boolean) => `<strong${mine ? ' class="mine"' : ''}>『${esc(w)}』</strong>`;
const quote = (s: string, max = 22) => `「${esc(s.length > max ? s.slice(0, max) + '…' : s)}」`;
const score = (x: number) => x.toFixed(2);

// トークンを並べ直して、文章の一部として読める形にする
const span = (r: Reading, a: number, b: number) => r.points.slice(Math.max(0, a), Math.min(r.points.length, b)).map((p) => p.token).join('');

// 2次元の位置を、絵の中の大まかな場所の言葉にする(第2主成分は上向き)
function region(r: Reading, [x, y]: [number, number]): string {
  const xs = [...r.points.flatMap((p) => [p.pos[0], p.understand[0]]), ...r.anchors.map((a) => a.pos[0])];
  const ys = [...r.points.flatMap((p) => [p.pos[1], p.understand[1]]), ...r.anchors.map((a) => a.pos[1])];
  const fx = (x - Math.min(...xs)) / (Math.max(...xs) - Math.min(...xs) || 1);
  const fy = (y - Math.min(...ys)) / (Math.max(...ys) - Math.min(...ys) || 1);
  const h = fx < 0.36 ? '左' : fx > 0.64 ? '右' : '';
  const v = fy > 0.64 ? '上' : fy < 0.36 ? '下' : '';
  return `${h}${v}` || '中央';
}

/** 説明の段落(HTML)。最初の2段落を見せ、残りは折りたたむ想定 */
export function explain(r: Reading, ctx: Context): string[] {
  const n = r.points.length;
  const out: string[] = [];
  const lit = r.top.slice(0, r.lit);
  const q = (j: number) => word(r.anchors[j].word, r.anchors[j].mine);
  const list = (js: number[]) => js.map(q).join('');
  const taught = r.anchors.filter((a) => a.mine).length;
  const litMine = lit.filter((j) => r.anchors[j].mine);

  // 1. 読む
  const head = r.points.slice(0, 6).map((p) => `「${esc(p.token)}」`).join('');
  const skipped = ctx.total - ctx.read;
  out.push(
    `AIはまず、この文章を ${ctx.read.toLocaleString()} 個のトークン(AIが文章を区切る単位)に分けました。はじめの区切りは ${head}${n > 6 ? '…' : ''} です。` +
      (skipped > 0 ? `上限(${ctx.limit.toLocaleString()} トークン)を超えた後ろの ${skipped.toLocaleString()} トークンは読んでいません。` : '') +
      `そして先頭から1トークンずつ読み進めながら、そのたびに2つの意味を計算しました。一つは先頭からそこまでを読んだ文章全体の意味(理解)、もう一つは直近 ${LOCAL} トークンだけの意味(いま読んでいる所)です。どちらも 384 個の数値の並び(ベクトル)で、これを「意味の空間」の位置として扱います。`,
  );

  // 2. 全体の理解(結論)
  const s0 = r.anchors[lit[0]].score;
  const far = r.top.slice(-3).reverse();
  out.push(
    `読み終えたとき、AIはこの文章全体を、${taught ? `生まれ持った ${r.anchors.length - taught} の言葉とあなたが教えた ${taught} の言葉、あわせて ${r.anchors.length} の概念語` : `${r.anchors.length} の概念語`}のうち ${list(lit)} に最も近いものとして理解しました(近さ ${lit.map((j) => score(r.anchors[j].score)).join('、')})。` +
      (litMine.length ? `このうち ${list(litMine)} は、あなたが教えた言葉です。この画家は、あなたの言葉でこの文章を見ています。` : '') +
      `逆に最も遠かったのは ${list(far)} です。` +
      (r.imagined.length ? `その途中では、${list(r.imagined.slice(0, 8))}${r.imagined.length > 8 ? ` など ${r.imagined.length} の概念` : ''}を思い浮かべながら読んでいました。` : '') +
      (s0 < 0.12 ? 'ただし1位の近さも小さく、どの概念にもはっきりとは寄らない文章だと受け取っています。' : ''),
  );

  // 3. 読みはじめと、理解が大きく動いたところ
  const first = r.points[0];
  // 読みはじめの数トークンは、何を読んでも理解が大きく動くので除いて、途中で理解を塗り替えたところを探す
  const skip = Math.max(3, Math.round(n * 0.05));
  const big = r.points
    .map((p, i) => [p.shift, i] as const)
    .slice(n > skip + 3 ? skip : 1)
    .sort((a, b) => b[0] - a[0] || a[1] - b[1])
    .slice(0, 3)
    .map(([, i]) => i)
    .sort((a, b) => a - b);
  if (n > 1) {
    out.push(
      `読みはじめ、最初の「${esc(first.token)}」を読んだ時点で、理解は ${q(first.uNearest)} の近くから始まりました。` +
        (big.length
          ? `その後、理解が特に大きく動いたのは、${big.map((i) => `${quote(span(r, i - 6, i + 1), 16)}の「${esc(r.points[i].token)}」`).join('、')}を読んだときです。新しい言葉が、それまでの文章の意味を塗り替えたところで、絵では理解の軌跡の上で大きな光の粒になっています。`
          : ''),
    );
  }

  // 4. 理解の移り変わり
  const d = r.drift;
  if (d.length > 1) {
    const last = d[d.length - 1];
    const stable = r.points.filter((p) => p.uNearest === last).length / n;
    const path = d.length <= 8 ? d.map(q).join(' → ') : `${d.slice(0, 4).map(q).join(' → ')} → …(${d.length - 6} 回の移り変わり)… → ${d.slice(-2).map(q).join(' → ')}`;
    out.push(
      `文章全体としての理解は ${path} と移り、最後は ${q(last)} に落ち着きました。読んでいた時間のうち約 ${Math.round(stable * 100)}% は、この最後の解釈の近くにいたことになります。` +
        (lit.includes(last) ? '' : `なお、最後の時点の理解に最も近い概念と、文章全体として最も近い概念(${q(lit[0])})が違うのは、長い文章では全体を区間ごとに読んで平均しているためです。`),
    );
  } else if (d.length === 1) {
    out.push(`文章全体としての理解は、読みはじめから読み終えるまで、ずっと ${q(d[0])} の近くにありました。`);
  }

  // 5. 思い浮かべたもの(場面ごと)
  const minLen = Math.max(2, Math.round(n * 0.02));
  const scenes: { concept: number; start: number; end: number }[] = [];
  for (const s of r.segments) {
    if (s.end - s.start < minLen) continue;
    const last = scenes[scenes.length - 1];
    if (last && last.concept === s.concept) last.end = s.end;
    else scenes.push({ ...s });
  }
  if (scenes.length) {
    const shown = scenes.length > 14 ? [...scenes.slice(0, 7), ...scenes.slice(-7)] : scenes;
    const parts = shown.map((s, k) => {
      const gap = scenes.length > 14 && k === 7 ? '(中略)' : '';
      return `${gap}${quote(span(r, s.start, s.end))}のあたりでは ${q(s.concept)}`;
    });
    out.push(
      `いま読んでいる所(直近 ${LOCAL} トークン)の意味は、文章の場面が変わるたびに意味の空間を動き回りました。${parts.join('、')}を思い浮かべています。` +
        `絵の中で細い線でつながった小さな点が、この「いま読んでいる所」の跡です。`,
    );
  }

  // 6. 思い浮かべたが、全体の理解には残らなかったもの
  const longest = [...r.imagined].sort((a, b) => r.anchors[b].dwell - r.anchors[a].dwell || a - b);
  const dropped = longest.filter((j) => !lit.includes(j)).slice(0, 3);
  if (longest.length) {
    const top1 = longest[0];
    out.push(
      `最も長く思い浮かべていたのは ${q(top1)} で、全体の約 ${Math.round((r.anchors[top1].dwell / n) * 100)}% のトークンを読むあいだ、いま読んでいる所に最も近い概念でした。` +
        (dropped.length
          ? `${list(dropped)} は途中で思い浮かべたものの、文章全体の理解としては上位に入りませんでした。一つひとつの場面の印象と、全体を通した意味とは、必ずしも同じではありません。`
          : '思い浮かべた概念は、そのまま全体の理解にもつながっています。'),
    );
  }

  // 7. 絵の組み立て
  const u0 = r.points[0].understand;
  const u1 = r.points[n - 1].understand;
  const xsL = r.points.map((p) => p.pos[0]);
  const ysL = r.points.map((p) => p.pos[1]);
  const xsA = [...xsL, ...r.anchors.map((a) => a.pos[0])];
  const ysA = [...ysL, ...r.anchors.map((a) => a.pos[1])];
  const area = ((Math.max(...xsL) - Math.min(...xsL)) * (Math.max(...ysL) - Math.min(...ysL))) / ((Math.max(...xsA) - Math.min(...xsA)) * (Math.max(...ysA) - Math.min(...ysA)) || 1);
  const spread = area > 0.35 ? '画面の広い範囲に散らばり、文章がいくつもの場面を行き来したことを示しています' : area > 0.12 ? '画面のある程度の範囲に広がっています' : '画面の一部に固まっていて、文章が一つの場面にとどまっていたことを示しています';
  out.push(
    `絵の位置と色は、意味の空間を主成分分析で2次元に縮めたものです。縮める向きは、いま読んでいる所と概念の散らばりが最もよく見える向きで、理解の軌跡はその面に映した影です。横が第1主成分、縦が第2主成分で、色は第1〜第3主成分を赤・緑・青に当てています。近い色の点は、意味の空間でも近い場所にあります。` +
      `太く光る線が理解の軌跡で、画面の${region(r, u0)}から${region(r, u1)}へ伸びています。いま読んでいる所の点は${spread}。` +
      `大きく光る概念(${list(lit)})は全体の理解、小さく灯る概念は読みながら思い浮かべたもので、長く思い浮かべたものほど強く光り、多くの粒子がまわりを巡っています。` +
      (longest.length ? `粒子の流れが特に濃いのは ${q(lit[0])} と ${q(longest[0])} のまわりです。` : ''),
  );

  // 8. 再現性
  out.push(
    `この絵は ${esc(ctx.model)} のモデルを ${esc(ctx.device)} で動かし、${esc(ctx.seconds)}で読み取りました。粒子の動きは文章から決まる乱数で作るので、同じ文章・同じ上限・同じモデル・同じ語彙の画家からは、毎回同じ絵が生まれます。` +
      (taught ? `語彙が違えば、意味の空間の向き(絵の構図と色)も名前の付き方も変わるので、同じ文章でも、教えた言葉の違う画家からは別の絵が生まれます。` : ''),
  );
  return out;
}
