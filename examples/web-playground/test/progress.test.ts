import assert from "node:assert/strict";
import { test } from "node:test";
import { cachedPartBytes, createProgressTotals } from "../src/lib/progress.ts";

test("progress sums files, and counts every byte of a fresh download", () => {
  const t = createProgressTotals();
  t.update({ file: "a", loaded: 0, total: 10 });
  t.update({ file: "b", loaded: 0, total: 5 });
  t.update({ file: "a", loaded: 10, total: 10 });
  assert.deepEqual(t.update({ file: "b", loaded: 5, total: 5 }), { loaded: 15, total: 15, file: "b", files: 2 });
  assert.equal(t.downloaded(), 15);
});

test("a resumed file starts at its offset: loaded, but not downloaded again", () => {
  const t = createProgressTotals();
  assert.equal(t.update({ file: "a", loaded: 8, total: 10 }).loaded, 8);
  t.update({ file: "a", loaded: 10, total: 10 });
  assert.equal(t.downloaded(), 2);
});

test("cachedPartBytes reads the part size from hf-cache's part keys only", () => {
  const key = `https://huggingface.co/o/m/resolve/${"a".repeat(40)}/model.safetensors`;
  assert.equal(cachedPartBytes(`${key}?hf-cache-part=33554432-3`), 33554432);
  assert.equal(cachedPartBytes(key), undefined);
});
