/**
 * The browser side of load(): io-browser.ts reading the tiny checkpoint from
 * a base URL (served over HTTP here, as a web app would), and a Bun browser
 * bundle of the package that must not contain node-only modules.
 */
// @ts-ignore -- bun types are not installed
const bun = (globalThis as { Bun?: unknown }).Bun ? await import("bun:test") : null;
import { makeTest } from "./harness.ts";
const test = makeTest(bun);
import assert from "node:assert/strict";
import { createServer } from "node:http";
import { readFile, mkdtemp, readdir } from "node:fs/promises";
import { spawnSync } from "node:child_process";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { fixturePath, loadJson } from "@johnhenry/laya-fixtures";
import { createCpuBackend } from "@johnhenry/backend-cpu";
import type { PredictResult, Questions } from "@johnhenry/laya-core";
import { readCheckpoint } from "../src/io-browser.ts";
import { createAgent } from "../src/index.ts";

test("io-browser: checkpoint from a base URL (Range reads for the weights) predicts like Python", async () => {
  const fx = await loadJson<{ state: any; questions: Questions; result: PredictResult }>("tiny", "predict.json");
  const ranges: string[] = [];
  const server = createServer(async (req, res) => {
    try {
      const body = await readFile(fixturePath("tiny", decodeURIComponent(req.url!.replace(/^\/models\/tiny\//, ""))));
      const range = req.headers.range?.match(/bytes=(\d+)-(\d*)/);
      if (range) {
        ranges.push(req.headers.range!);
        const start = Number(range[1]), end = range[2] ? Math.min(Number(range[2]), body.length - 1) : body.length - 1;
        res.writeHead(206, { "Content-Range": `bytes ${start}-${end}/${body.length}`, "Content-Length": end - start + 1, "Accept-Ranges": "bytes" });
        res.end(body.subarray(start, end + 1));
      } else {
        res.writeHead(200, { "Content-Length": body.length });
        res.end(body);
      }
    } catch {
      res.writeHead(404).end();
    }
  });
  await new Promise<void>((r) => server.listen(0, "127.0.0.1", r));
  const port = (server.address() as { port: number }).port;
  try {
    const ckpt = await readCheckpoint(`http://127.0.0.1:${port}/models/tiny`);
    assert.equal(ckpt.location, `http://127.0.0.1:${port}/models/tiny/`);
    const weights = await ckpt.weights();
    const agent = await createAgent({ backend: createCpuBackend(), encoderConfig: ckpt.encoderConfig, agentConfig: ckpt.agentConfig, weights: weights.get, tokenizer: ckpt.tokenizer, batchSize: 2, warn: () => {} });
    assert.deepEqual(weights.remaining(), ["temperature"]);
    assert.deepEqual(await agent.predict(fx.state, fx.questions), fx.result);
    assert.ok(ranges.length >= 1, "weights were read with Range requests");
    agent.dispose();
    await assert.rejects(readCheckpoint(`http://127.0.0.1:${port}/models/nope`), /Not a complete Laya checkpoint/);
  } finally {
    server.close();
  }
});

/** In-memory `caches` (the Cache API surface hf-cache uses). */
function memoryCaches() {
  const m = new Map<string, Response>();
  const cache = {
    match: async (key: string) => m.get(key)?.clone(),
    put: async (key: string, res: Response) => void m.set(key, new Response(await res.blob(), { headers: res.headers })),
    delete: async (key: string) => m.delete(key),
  };
  return { keys: m, open: async () => cache };
}

test("io-browser: `resume` is forwarded for Hub repos, and is off by default", async () => {
  const PART = 32 * 1024 * 1024; // hf-cache's default partSize
  const header = new TextEncoder().encode(JSON.stringify({ t: { dtype: "U8", shape: [PART + 4096], data_offsets: [0, PART + 4096] } }).padEnd(120));
  const weights = new Uint8Array(8 + header.length + PART + 4096);
  new DataView(weights.buffer).setBigUint64(0, BigInt(header.length), true);
  weights.set(header, 8);
  weights.fill(7, weights.length - 4096);
  const commit = "a".repeat(40);
  const g = globalThis as { caches?: unknown };
  const before = Object.getOwnPropertyDescriptor(globalThis, "caches");
  try {
    for (const resume of [undefined, true]) {
      const store = memoryCaches();
      Object.defineProperty(g, "caches", { value: store, configurable: true, writable: true });
      const ranges: (string | null)[] = [];
      let drop = true;
      const fetchImpl = (async (input: string | URL | Request, init: RequestInit = {}) => {
        const { pathname } = new URL(String(input));
        if (pathname.startsWith("/api/")) return Response.json({ sha: commit, siblings: [] });
        const file = pathname.split(`/resolve/${commit}/`)[1]!;
        if (file !== "model.safetensors") {
          const body = await readFile(fixturePath("tiny", file));
          return new Response(new Uint8Array(body), { headers: { "Content-Length": String(body.length) } });
        }
        const range = new Headers(init.headers).get("range");
        ranges.push(range);
        const from = range ? Number(/^bytes=(\d+)-$/.exec(range)![1]) : 0;
        const rest = weights.subarray(from);
        let sent = 0;
        const body = new ReadableStream<Uint8Array>({
          pull(c) {
            if (sent >= rest.length) return c.close();
            if (drop && sent > PART) return c.error(new TypeError("connection lost"));
            const next = rest.slice(sent, Math.min(sent + PART + 1, rest.length));
            sent += next.length;
            c.enqueue(next);
          },
        });
        return new Response(body, {
          status: from ? 206 : 200,
          headers: { "Content-Length": String(rest.length), ...(from ? { "Content-Range": `bytes ${from}-${weights.length - 1}/${weights.length}` } : {}) },
        });
      }) as typeof fetch;
      const opts = { fetch: fetchImpl, ...(resume !== undefined ? { resume } : {}) };
      await assert.rejects(readCheckpoint("org/m", opts));
      assert.equal([...store.keys.keys()].filter((k) => k.includes("model.safetensors")).length, resume ? 1 : 0, "stored parts");
      drop = false;
      const ckpt = await readCheckpoint("org/m", opts);
      assert.deepEqual(ranges, [null, resume ? `bytes=${PART}-` : null]);
      const url = `https://huggingface.co/org/m/resolve/${commit}/model.safetensors`;
      assert.deepEqual([...store.keys.keys()].filter((k) => k.includes("model.safetensors")), [url]);
      const got = new Uint8Array(await store.keys.get(url)!.clone().arrayBuffer());
      assert.equal(Buffer.compare(got, weights), 0, "assembled file is byte-identical");
      assert.equal(ckpt.location, `https://huggingface.co/org/m/resolve/${commit}/`);
    }
  } finally {
    if (before) Object.defineProperty(globalThis, "caches", before);
    else delete g.caches;
  }
});

const bunBin = spawnSync("bun", ["--version"], { encoding: "utf8" }).status === 0;
test("browser bundle (browser condition) pulls in io-browser and no node-only modules", async () => {
  const out = await mkdtemp(join(tmpdir(), "laya-bundle-"));
  const entry = fileURLToPath(new URL("../src/index.ts", import.meta.url));
  const r = spawnSync("bun", ["build", entry, "--target=browser", "--conditions=browser", "--conditions=source", "--outdir", out, "--splitting"], {
    encoding: "utf8",
    cwd: fileURLToPath(new URL("../../../", import.meta.url)), // bundle comments carry repo-relative paths
  });
  assert.equal(r.status, 0, r.stderr);
  let code = "";
  for (const f of await readdir(out)) code += await readFile(join(out, f), "utf8");
  assert.match(code, /packages\/laya\/src\/io-browser\.ts/);
  assert.match(code, /packages\/hf-cache\/src\/browser\.ts/);
  for (const bad of ["io-node.ts", "backend-mlx", "koffi", "laya-core/src/node.ts", "hf-cache/src/node.ts"]) assert.ok(!code.includes(bad), `bundle contains ${bad}`);
  assert.ok(!/from\s*["']node:/.test(code), "static node: import in the browser bundle");
}, { skip: bunBin ? false : "bun not on PATH" });
