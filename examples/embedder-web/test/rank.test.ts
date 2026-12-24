import assert from "node:assert/strict";
import { test } from "node:test";
import { passagesOf, rank } from "../src/lib/rank.ts";

const v = (...xs: number[]) => Float32Array.from(xs);

test("passagesOf: one per non-blank line", () => {
  assert.deepEqual(passagesOf(" a\r\n\n  b \n"), ["a", "b"]);
});

test("rank: by cosine (length does not matter), stable, zero vectors score 0", () => {
  const r = rank(v(1, 0), [v(0, 5), v(100, 0), v(-1, 0), v(0, 0), v(2, 0)]);
  assert.deepEqual(r.map((x) => x.index), [1, 4, 0, 3, 2]);
  assert.deepEqual(r.map((x) => x.score), [1, 1, 0, 0, -1]);
});
