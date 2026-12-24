# Laya Embedder (browser)

Ranks passages against a query with text embeddings computed in the browser.
The vectors come from the ModernBERT (or mmBERT) encoder inside a published
Laya checkpoint, which also carries the tokenizer, so the whole model side is
`load()` and `agent.embed(texts)` from
[`@johnhenry/laya`](../../packages/laya).

- Runs on WebGPU, or on the much slower CPU backend when there is no adapter.
- A download interrupted by a reload or a dropped connection continues where
  it stopped (`resume: true`); afterwards the files come from the Cache API.
- "Save vectors" writes `{ model, texts, vectors }` as JSON (the query first).

## Run

```bash
npm run dev -w @johnhenry/example-embedder-web   # http://localhost:5179/
npm test -w @johnhenry/example-embedder-web      # typecheck, then the ranking tests
```

The build, static server, loader and checkpoint list are the
[web playground](../web-playground)'s.

## Verified

Headless Chromium on Linux (WebGPU on SwiftShader, f32), 2026-12-23, with the
multilingual checkpoint: the vectors of three fixture texts are within 5.3e-5
of the Python MLX fp32 fixture
(`packages/laya-fixtures/data/real/multilingual.json`, `embeddings`).

## Limits

- The first load downloads 678 MB (multilingual) or 846 MB (the others).
- The encoder was tuned for Laya's decisions. How well its vectors rank text
  in general has not been measured.
- Plain ModernBERT repositories from the Hub are not supported here: there is
  no Python fixture to check them against yet.
- Not deployed to GitHub Pages.
