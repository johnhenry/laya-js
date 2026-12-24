/** Cosine ranking of passages against a query. No DOM, no model. */
export interface Ranked {
  index: number;
  score: number;
}

/** One passage per non-blank line. */
export const passagesOf = (text: string): string[] => text.split("\n").map((l) => l.trim()).filter(Boolean);

function cosine(a: Float32Array, b: Float32Array): number {
  let dot = 0;
  let aa = 0;
  let bb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i]! * b[i]!;
    aa += a[i]! ** 2;
    bb += b[i]! ** 2;
  }
  return aa && bb ? dot / Math.sqrt(aa * bb) : 0; // embed() returns the zero vector for a text with no tokens
}

/** Best match first; ties keep the passage order. */
export function rank(query: Float32Array, passages: readonly Float32Array[]): Ranked[] {
  return passages.map((v, index) => ({ index, score: cosine(query, v) })).sort((x, y) => y.score - x.score || x.index - y.index);
}
