/**
 * Load a `@johnhenry/laya` agent in the browser (WebGPU by default, or the
 * pure-TS CPU reference backend for compare mode), with aggregated download
 * progress. Weights come from https://huggingface.co/<repo>/resolve/… through
 * hf-cache's browser store (Cache API), so a reload is served locally, and an
 * interrupted download continues where it stopped (`resume`).
 */
import { load, type LayaAgent } from "@johnhenry/laya";
import { createProgressTotals, type LoadProgress } from "./progress.ts";

export type { LoadProgress } from "./progress.ts";
export type BrowserAgent = LayaAgent;

export async function loadBrowserAgent(
  repo: string,
  { onProgress, dtype = "f16", backend = "webgpu" }: { onProgress?: (p: LoadProgress) => void; dtype?: "f16" | "f32"; backend?: "webgpu" | "cpu" } = {},
): Promise<{ agent: BrowserAgent; seconds: number; downloaded: number }> {
  const totals = createProgressTotals();
  const started = performance.now();
  const agent = await load(repo, {
    backend,
    dtype,
    resume: true,
    onProgress: (e) => {
      const p = totals.update(e);
      onProgress?.(p);
    },
  });
  return { agent, seconds: (performance.now() - started) / 1000, downloaded: totals.downloaded() };
}
