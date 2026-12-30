/**
 * Browser store (Cache API) with an injected in-memory CacheStorage and a
 * mocked Hub — same signatures as the Node store.
 */
import { makeTest } from "./harness.ts";
// @ts-ignore -- bun types are not installed
const test = makeTest((globalThis as { Bun?: unknown }).Bun ? await import("bun:test") : null);
import assert from "node:assert/strict";
import { HfCacheError, clearParts, fetchFile, resolveFile, snapshot, type CacheStorageLike } from "../src/browser.ts";

const C1 = "a".repeat(40);
const C2 = "b".repeat(40);
const ENDPOINT = "https://hub.test";
const FILES: Record<string, string> = { "config.json": '{"x":1}', "tok/vocab.txt": "a\nb", "model.safetensors": "WEIGHTS" };

function memoryCaches(): CacheStorageLike & { entries: Map<string, Map<string, Response>> } {
  const entries = new Map<string, Map<string, Response>>();
  return {
    entries,
    async open(name) {
      const m = entries.get(name) ?? new Map<string, Response>();
      entries.set(name, m);
      return {
        async match(key) { return m.get(new URL(key).href)?.clone(); },
        async put(key, res) { m.set(new URL(key).href, new Response(await res.blob(), { headers: res.headers })); },
        async delete(key) { return m.delete(new URL(key).href); },
        // Like the real Cache: entries come back as requests, and `ignoreSearch` finds a URL with any query.
        async keys(key, options) {
          const bare = (u: string) => (options?.ignoreSearch ? u.split("?")[0] : u);
          return [...m.keys()].filter((k) => key === undefined || bare(k) === bare(key)).map((k) => new Request(k));
        },
      };
    },
  };
}

function hub() {
  const state = { main: C1, calls: [] as string[] };
  const fetchImpl = (async (input: string | URL | Request, init: RequestInit = {}) => {
    const url = new URL(String(input));
    state.calls.push(url.pathname);
    if (new Headers(init.headers).get("authorization") !== "Bearer t") return new Response(null, { status: 401 });
    const api = /^\/api\/models\/org\/m\/revision\/([^/]+)$/.exec(url.pathname);
    if (api) return Response.json({ sha: api[1] === "main" ? state.main : decodeURIComponent(api[1]!), siblings: Object.keys(FILES).map((rfilename) => ({ rfilename })) });
    const r = /^\/org\/m\/resolve\/([0-9a-f]{40})\/(.+)$/.exec(url.pathname);
    const body = r ? FILES[decodeURIComponent(r[2]!)] : undefined;
    if (!body) return new Response(null, { status: 404, headers: { "X-Error-Code": "EntryNotFound" } });
    return new Response(body, { headers: { "Content-Length": String(new TextEncoder().encode(body).byteLength) } });
  }) as typeof fetch;
  return { fetch: fetchImpl, state };
}

test("resolveFile/fetchFile: commit-pinned keys, refs entry, offline reuse", async () => {
  const caches = memoryCaches();
  const h = hub();
  const opts = { caches, fetch: h.fetch, endpoint: ENDPOINT, token: "t" };
  const key = await resolveFile("org/m", "tok/vocab.txt", opts);
  assert.equal(key, `${ENDPOINT}/org/m/resolve/${C1}/tok/vocab.txt`);
  assert.equal(await (await fetchFile("org/m", "tok/vocab.txt", opts)).text(), "a\nb");
  const buf = await fetchFile("org/m", "config.json", { ...opts, as: "arraybuffer" });
  assert.equal(new TextDecoder().decode(buf), '{"x":1}');
  assert.ok(caches.entries.get("hf-cache")!.has(`${ENDPOINT}/org/m/refs/main`));
  // offline: no network at all, "main" resolved through the cached ref
  const noNet = (() => { throw new Error("network used"); }) as unknown as typeof fetch;
  assert.equal(await resolveFile("org/m", "tok/vocab.txt", { ...opts, fetch: noNet, offline: true }), key);
  await assert.rejects(resolveFile("org/m", "model.safetensors", { ...opts, fetch: noNet, offline: true }), (e: unknown) => e instanceof HfCacheError && e.code === "OfflineCacheMiss");
  // unreachable Hub also falls back to the cached ref
  const down = (async () => { throw new TypeError("Failed to fetch"); }) as unknown as typeof fetch;
  assert.equal(await resolveFile("org/m", "tok/vocab.txt", { ...opts, fetch: down }), key);
});

test("branch moves: new commit key; errors map to codes; custom cache name", async () => {
  const caches = memoryCaches();
  const h = hub();
  const opts = { caches, fetch: h.fetch, endpoint: ENDPOINT, token: "t", cacheDir: "laya" };
  await resolveFile("org/m", "config.json", opts);
  h.state.main = C2;
  assert.equal(await resolveFile("org/m", "config.json", opts), `${ENDPOINT}/org/m/resolve/${C2}/config.json`);
  assert.ok(caches.entries.has("laya"));
  await assert.rejects(resolveFile("org/m", "nope.bin", opts), (e: unknown) => e instanceof HfCacheError && e.code === "EntryNotFound");
  await assert.rejects(resolveFile("org/m", "config.json", { ...opts, token: "x", revision: "main" }), (e: unknown) => e instanceof HfCacheError && e.code === "Unauthorized");
});

test("snapshot: patterns, progress, dir is the commit-pinned base URL", async () => {
  const caches = memoryCaches();
  const h = hub();
  const seen: string[] = [];
  const snap = await snapshot("org/m", { caches, fetch: h.fetch, endpoint: ENDPOINT, token: "t", allowPatterns: ["*.json", "tok/"], onProgress: (e) => seen.push(e.file) });
  assert.equal(snap.commit, C1);
  assert.deepEqual(snap.files, ["config.json", "tok/vocab.txt"]);
  assert.equal(snap.dir, `${ENDPOINT}/org/m/resolve/${C1}/`);
  assert.ok(seen.includes("config.json") && seen.includes("tok/vocab.txt"));
  assert.ok(!h.state.calls.some((p) => p.endsWith("model.safetensors")));
});

/** A Hub serving one 10-byte file, honouring `Range` unless told not to; `drop` breaks the stream after that many bytes. */
function rangeHub(data = "0123456789") {
  const state = { drop: undefined as number | undefined, ignoreRange: false, ranges: [] as (string | null)[] };
  const fetchImpl = (async (input: string | URL | Request, init: RequestInit = {}) => {
    if (new URL(String(input)).pathname.startsWith("/api/")) return Response.json({ sha: C1, siblings: [{ rfilename: "w.bin" }] });
    const range = new Headers(init.headers).get("range");
    state.ranges.push(range);
    const from = range && !state.ignoreRange ? Number(/^bytes=(\d+)-$/.exec(range)![1]) : 0;
    if (from >= data.length) return new Response(null, { status: 416 });
    const rest = new TextEncoder().encode(data.slice(from));
    const limit = state.drop === undefined ? rest.length : state.drop;
    let sent = 0;
    const body = new ReadableStream<Uint8Array>({
      pull(c) {
        if (sent >= rest.length) return c.close();
        if (sent >= limit) return c.error(new TypeError("connection lost"));
        const next = rest.subarray(sent, Math.min(sent + 3, limit, rest.length));
        sent += next.length;
        c.enqueue(next);
      },
    });
    const headers: Record<string, string> = { "Content-Length": String(rest.length) };
    if (from) headers["Content-Range"] = `bytes ${from}-${data.length - 1}/${data.length}`;
    return new Response(body, { status: from ? 206 : 200, headers });
  }) as typeof fetch;
  return { fetch: fetchImpl, state };
}

test("resume: a dropped download continues from the last complete part and leaves no parts behind", async () => {
  const caches = memoryCaches();
  const h = rangeHub();
  const loaded: number[] = [];
  const totals = new Set<number | undefined>();
  const opts = { caches, fetch: h.fetch, endpoint: ENDPOINT, resume: true, partSize: 4, onProgress: (e: { loaded: number; total: number | undefined }) => { loaded.push(e.loaded); totals.add(e.total); } };
  h.state.drop = 9;
  await assert.rejects(resolveFile("org/m", "w.bin", opts));
  const key = `${ENDPOINT}/org/m/resolve/${C1}/w.bin`;
  assert.ok(!caches.entries.get("hf-cache")!.has(key));
  h.state.drop = undefined;
  loaded.length = 0;
  assert.equal(await (await fetchFile("org/m", "w.bin", opts)).text(), "0123456789");
  assert.deepEqual(h.state.ranges, [null, "bytes=8-"]);
  assert.equal(loaded[0], 8);
  assert.equal(loaded.at(-1), 10);
  assert.deepEqual([...totals], [10]);
  assert.deepEqual([...caches.entries.get("hf-cache")!.keys()].filter((k) => k.includes("w.bin")), [key]);
});

test("resume: a server that ignores Range, or rejects it, restarts from zero", async () => {
  for (const mode of ["ignore", "416"] as const) {
    const caches = memoryCaches();
    const h = rangeHub();
    const opts = { caches, fetch: h.fetch, endpoint: ENDPOINT, resume: true, partSize: 5 };
    h.state.drop = 9;
    await assert.rejects(resolveFile("org/m", "w.bin", opts));
    h.state.drop = undefined;
    // "416": the file is now shorter than the stored offset.
    const next = mode === "ignore" ? h : rangeHub("abcd");
    if (mode === "ignore") h.state.ignoreRange = true;
    assert.equal(await (await fetchFile("org/m", "w.bin", { ...opts, fetch: next.fetch })).text(), mode === "ignore" ? "0123456789" : "abcd");
    assert.equal([...caches.entries.get("hf-cache")!.keys()].filter((k) => k.includes("hf-cache-part")).length, 0);
  }
});

test("resume: an HTTP error on the Range request is thrown and keeps the parts", async () => {
  for (const status of [503, 429, 401, 500]) {
    const caches = memoryCaches();
    const h = rangeHub();
    const opts = { caches, fetch: h.fetch, endpoint: ENDPOINT, resume: true, partSize: 4 };
    const parts = () => [...caches.entries.get("hf-cache")!.keys()].filter((k) => k.includes("hf-cache-part")).length;
    h.state.drop = 9;
    await assert.rejects(resolveFile("org/m", "w.bin", opts));
    h.state.drop = undefined;
    assert.equal(parts(), 2);

    const asked: (string | null)[] = [];
    const failing = (async (url: string | URL | Request, init?: RequestInit) => {
      if (!String(url).includes("/resolve/")) return h.fetch(url, init);
      asked.push(new Headers(init?.headers).get("range"));
      return new Response("no", { status });
    }) as typeof fetch;
    await assert.rejects(resolveFile("org/m", "w.bin", { ...opts, fetch: failing }), (e: Error) => e.name === "HfCacheError" && e.message.includes(String(status)), `status ${status}`);
    assert.deepEqual(asked, ["bytes=8-"], `status ${status}: one request, not a restart`);
    assert.equal(parts(), 2, `status ${status}: parts kept`);

    assert.equal(await (await fetchFile("org/m", "w.bin", opts)).text(), "0123456789");
    assert.deepEqual(h.state.ranges, [null, "bytes=8-"]);
    assert.equal(parts(), 0);
  }
});

test("resume: an answer for another range restarts from zero", async () => {
  const caches = memoryCaches();
  const h = rangeHub();
  const opts = { caches, fetch: h.fetch, endpoint: ENDPOINT, resume: true, partSize: 4 };
  h.state.drop = 9;
  await assert.rejects(resolveFile("org/m", "w.bin", opts));
  h.state.drop = undefined;
  const asked: (string | null)[] = [];
  const wrong = (async (url: string | URL | Request, init?: RequestInit) => {
    const range = new Headers(init?.headers).get("range");
    if (String(url).includes("/resolve/")) asked.push(range);
    if (range) return new Response("456789", { status: 206, headers: { "content-range": "bytes 4-9/10", "content-length": "6" } });
    return h.fetch(url, init);
  }) as typeof fetch;
  assert.equal(await (await fetchFile("org/m", "w.bin", { ...opts, fetch: wrong })).text(), "0123456789");
  assert.deepEqual(asked, ["bytes=8-", null]);
  assert.ok(![...caches.entries.get("hf-cache")!.keys()].some((k) => k.includes("hf-cache-part")));
});

test("parts left by an earlier try are deleted once the file is stored without resume or with another partSize", async () => {
  for (const later of [{ resume: false }, { partSize: 3 }]) {
    const caches = memoryCaches();
    const h = rangeHub();
    const opts = { caches, fetch: h.fetch, endpoint: ENDPOINT, resume: true, partSize: 4 };
    const keys = () => [...caches.entries.get("hf-cache")!.keys()].filter((k) => k.includes("/resolve/"));
    h.state.drop = 9;
    // A name that is the start of another one, and one that the URL has to escape.
    for (const f of ["w.bin", "w.bin2", "ü b.bin"]) await assert.rejects(resolveFile("org/m", f, opts));
    assert.equal(keys().length, 6);
    h.state.drop = undefined;
    const key = await resolveFile("org/m", "w.bin", { ...opts, ...later });
    assert.deepEqual(keys().filter((k) => k.includes("/w.bin") && !k.includes("w.bin2")), [key]);
    assert.equal(keys().length, 5, "the parts of the other files stay");
    const escaped = await resolveFile("org/m", "ü b.bin", { ...opts, ...later });
    assert.deepEqual(keys().filter((k) => !k.includes("w.bin")), [escaped]);
  }
});

test("clearParts deletes the parts of one repo at every commit and keeps finished files", async () => {
  const caches = memoryCaches();
  const h = rangeHub();
  const opts = { caches, fetch: h.fetch, endpoint: ENDPOINT, resume: true, partSize: 4 };
  const keys = () => [...caches.entries.get("hf-cache")!.keys()].filter((k) => k.includes("/resolve/"));
  const done = await resolveFile("org/m", "done.bin", opts);
  h.state.drop = 9;
  for (const revision of [C1, C2]) await assert.rejects(resolveFile("org/m", "w.bin", { ...opts, revision }));
  await assert.rejects(resolveFile("org/m2", "w.bin", opts));
  assert.equal(keys().length, 7);
  assert.equal(await clearParts("org/m", opts), 4);
  assert.deepEqual(keys().filter((k) => k.includes("/org/m/")), [done]);
  assert.equal(keys().length, 3, "the parts of org/m2 stay");
  assert.equal(await clearParts("org/m", opts), 0);
});

test("resume: an injected cache without keys() still deletes the parts it used; clearParts says what it needs", async () => {
  const inner = memoryCaches();
  const caches: CacheStorageLike = { async open(name) { const { keys: _, ...rest } = await inner.open(name); return rest; } };
  const h = rangeHub();
  const opts = { caches, fetch: h.fetch, endpoint: ENDPOINT, resume: true, partSize: 4 };
  h.state.drop = 9;
  await assert.rejects(resolveFile("org/m", "w.bin", opts));
  h.state.drop = undefined;
  await resolveFile("org/m", "w.bin", opts);
  assert.ok(![...inner.entries.get("hf-cache")!.keys()].some((k) => k.includes("hf-cache-part")));
  await assert.rejects(clearParts("org/m", opts), /needs a cache with `keys` and `delete`/);
});

test("resume is opt-in: by default nothing partial is stored and no Range is sent", async () => {
  const caches = memoryCaches();
  const h = rangeHub();
  const opts = { caches, fetch: h.fetch, endpoint: ENDPOINT, partSize: 4 };
  h.state.drop = 9;
  await assert.rejects(resolveFile("org/m", "w.bin", opts));
  assert.ok(![...caches.entries.get("hf-cache")!.keys()].some((k) => k.includes("w.bin")));
  h.state.drop = undefined;
  await resolveFile("org/m", "w.bin", opts);
  assert.deepEqual(h.state.ranges, [null, null]);
});
