/**
 * Embedder: rank passages against a query with the ModernBERT encoder that
 * ships inside a Laya checkpoint. `load()` + `agent.embed()` is all it takes;
 * the checkpoint also carries the tokenizer.
 */
import { detectWebGpu } from "../../web-playground/src/lib/gpu.ts";
import { loadBrowserAgent, type BrowserAgent } from "../../web-playground/src/lib/loader.ts";
import { CHECKPOINTS, formatBytes } from "../../web-playground/src/lib/models.ts";
import { passagesOf, rank } from "./lib/rank.ts";

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const select = $<HTMLSelectElement>("checkpoint");
const loadBtn = $<HTMLButtonElement>("load");
const runBtn = $<HTMLButtonElement>("run");
const saveBtn = $<HTMLButtonElement>("save");
const bar = $<HTMLProgressElement>("progress");
const status = $("status");
const error = $("error");

let agent: BrowserAgent | undefined;
let loadedRepo = "";
let backend: "webgpu" | "cpu" = "cpu";
let last: { model: string; texts: string[]; vectors: number[][] } | undefined;

const busy = (on: boolean) => {
  select.disabled = on;
  loadBtn.disabled = on || loadedRepo === select.value;
  runBtn.disabled = on || !agent;
  saveBtn.disabled = on || !last;
};

/** Runs one task at a time with the controls locked, showing any error in the page. */
async function task(fn: () => Promise<void>): Promise<void> {
  error.hidden = true;
  busy(true);
  try {
    await fn();
  } catch (e) {
    console.error(e);
    status.textContent = "";
    error.textContent = (e as Error).message;
    error.hidden = false;
  } finally {
    bar.hidden = true;
    busy(false);
  }
}

async function loadModel(): Promise<void> {
  const repo = select.value;
  agent?.dispose();
  agent = undefined;
  loadedRepo = "";
  bar.hidden = false;
  bar.removeAttribute("value");
  status.textContent = "Resolving files on huggingface.co…";
  const approx = CHECKPOINTS.find((c) => c.repo === repo)?.approxBytes ?? 0;
  const res = await loadBrowserAgent(repo, {
    backend,
    onProgress: (p) => {
      const total = Math.max(p.total, approx);
      bar.max = total;
      bar.value = p.loaded;
      status.textContent = `${formatBytes(p.loaded)} of ${formatBytes(total)}`;
    },
  });
  agent = res.agent;
  loadedRepo = repo;
  status.textContent = `Ready in ${res.seconds.toFixed(1)} s on ${agent.backend.name} ${agent.dtype} (downloaded ${formatBytes(res.downloaded)})`;
}

async function run(): Promise<void> {
  const texts = [$<HTMLInputElement>("query").value.trim(), ...passagesOf($<HTMLTextAreaElement>("passages").value)];
  if (!texts[0] || texts.length < 2) throw new Error("Enter a query and at least one passage.");
  status.textContent = `Embedding ${texts.length} texts…`;
  const started = performance.now();
  const vectors = await agent!.embed(texts);
  const ms = performance.now() - started;
  last = { model: loadedRepo, texts, vectors: vectors.map((v) => Array.from(v)) };
  $("results").replaceChildren(
    ...rank(vectors[0]!, vectors.slice(1)).map(({ index, score }) => {
      const li = document.createElement("li");
      const value = document.createElement("span");
      value.className = "score";
      value.textContent = score.toFixed(4);
      li.append(value, " ", texts[index + 1]!);
      return li;
    }),
  );
  status.textContent = `${texts.length} vectors of ${vectors[0]!.length} dimensions in ${ms.toFixed(0)} ms`;
}

function save(): void {
  const url = URL.createObjectURL(new Blob([JSON.stringify(last)], { type: "application/json" }));
  const a = document.createElement("a");
  a.href = url;
  a.download = "embeddings.json";
  a.click();
  URL.revokeObjectURL(url);
}

select.replaceChildren(...CHECKPOINTS.map((c) => new Option(`${c.label} · ${c.encoder} · ${formatBytes(c.approxBytes)}`, c.repo)));
select.addEventListener("change", () => busy(false));
loadBtn.addEventListener("click", () => void task(loadModel));
runBtn.addEventListener("click", () => void task(run));
saveBtn.addEventListener("click", save);

const gpu = await detectWebGpu();
backend = gpu.ok ? "webgpu" : "cpu";
$("backend").textContent = gpu.ok ? `WebGPU · ${gpu.f16 ? "f16" : "f32"}` : `CPU (slow). ${gpu.reason ?? ""}`;
busy(false);
