// 文章の中から、画家がまだ名前を持っていないかもしれない言葉の候補を拾う。
// 日本語には語の区切りが無いので、漢字のまとまりとカタカナのまとまり(「満員電車」「カムパネルラ」)を拾い、
// 送り仮名の付いた語(「夏休み」「夕焼け」)はブラウザの単語の区切り(Intl.Segmenter)で拾う。
// 区切りだけに頼らないのは、Intl.Segmenter が辞書に無いカタカナ語を「カム|パネル|ラ」のように細かく割るから。

const HAN = /[\p{Script=Han}々〆ヶ]{2,8}/gu;
const KATA = /[\p{Script=Katakana}ー]{2,12}/gu;
const NUMBER = /^[〇一二三四五六七八九十百千万億兆零]+$/u;
/** 漢字2字以上に送り仮名が1〜2字付いた語 */
const OKURI = /^[\p{Script=Han}々]{2,6}[ぁ-ゖ]{1,2}$/u;

export interface Candidate {
  word: string;
  count: number;
}

/** 文章に出てくる回数の多い順(同じなら先に出てきた順)に、最大 max 個 */
export function candidates(text: string, max = 60): Candidate[] {
  const found = new Map<string, { count: number; first: number }>();
  const add = (word: string, at: number) => {
    if (NUMBER.test(word) || word.startsWith('ー')) return;
    const f = found.get(word);
    if (f) f.count++;
    else found.set(word, { count: 1, first: at });
  };
  for (const m of text.matchAll(HAN)) add(m[0], m.index);
  for (const m of text.matchAll(KATA)) add(m[0], m.index);
  if ('Segmenter' in Intl) {
    const stems = new Set<string>();
    for (const s of new Intl.Segmenter('ja', { granularity: 'word' }).segment(text)) {
      if (!s.isWordLike || !OKURI.test(s.segment)) continue;
      add(s.segment, s.index);
      stems.add(s.segment.replace(/[ぁ-ゖ]+$/u, ''));
    }
    // 送り仮名の付いた形が見つかった語は、送り仮名の取れた形(「夏休」)を候補から外す
    for (const stem of stems) found.delete(stem);
  }
  const list = [...found].map(([word, f]) => ({ word, ...f }));
  // 「友李徴」のように、もっと多く出てくる語(「李徴」)を含むだけの語は外す
  const kept = list.filter((c) => !list.some((o) => o.word !== c.word && c.word.includes(o.word) && o.count > c.count));
  return kept
    .sort((a, b) => b.count - a.count || a.first - b.first)
    .slice(0, max)
    .map(({ word, count }) => ({ word, count }));
}
