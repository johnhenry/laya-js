#!/usr/bin/env node
/**
 * Browser code size of the packages a web app bundles, as the table in
 * packages/laya/README.md (between the `code-size` markers).
 *
 *   node scripts/code-size.mjs            print the table
 *   node scripts/code-size.mjs --write    and update the README
 *
 * Each entry is bundled from source with `bun build --target=browser --minify`
 * into one file per entry (dynamic imports included). Sizes depend a little
 * on the Bun version, so the table names it and CI does not compare it.
 */
import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { brotliCompressSync, gzipSync } from "node:zlib";

const ROOT = fileURLToPath(new URL("..", import.meta.url));
const README = join(ROOT, "packages/laya/README.md");

/** label -> entry module. Named imports, so unused exports are tree-shaken as in an app. */
const ENTRIES = [
  ["`modernbert`", `export { loadModernBert, parseModernBertConfig, safetensorsWeights } from "@johnhenry/modernbert";`],
  ["`modernbert` + `backend-cpu` + `hf-cache/browser`", `export { loadModernBert, parseModernBertConfig, safetensorsWeights } from "@johnhenry/modernbert";
export { createCpuBackend } from "@johnhenry/backend-cpu";
export { fetchFile } from "@johnhenry/hf-cache/browser";`],
  ["`modernbert` + `backend-webgpu` + `hf-cache/browser`", `export { loadModernBert, parseModernBertConfig, safetensorsWeights } from "@johnhenry/modernbert";
export { createWebGpuBackend } from "@johnhenry/backend-webgpu";
export { fetchFile } from "@johnhenry/hf-cache/browser";`],
  ["`laya` `load()` (tokenizer, `backend-cpu` and `backend-webgpu` included)", `export { load } from "@johnhenry/laya";`],
];

const kb = (n) => `${(n / 1000).toFixed(1)} kB`;

export function codeSizeTable() {
  // Inside the laya workspace, so that every entry's packages resolve.
  const dir = mkdtempSync(join(ROOT, "packages/laya/.code-size-"));
  try {
    const rows = ENTRIES.map(([label, code], i) => {
      const entry = join(dir, `entry${i}.ts`);
      const outfile = join(dir, `out${i}.js`);
      writeFileSync(entry, code);
      execFileSync("bun", ["build", entry, "--target=browser", "--conditions=browser", "--conditions=source", "--minify", "--external=webgpu", `--outfile=${outfile}`], { cwd: ROOT, stdio: ["ignore", "ignore", "inherit"] });
      const js = readFileSync(outfile);
      return `| ${label} | ${kb(js.length)} | ${kb(gzipSync(js, { level: 9 }).length)} | ${kb(brotliCompressSync(js).length)} |`;
    });
    const bun = execFileSync("bun", ["--version"], { encoding: "utf8" }).trim();
    return ["| bundle | minified | gzip | brotli |", "|---|---:|---:|---:|", ...rows, "", `Bundled from source with Bun ${bun}; regenerate with \`npm run code-size -- --write\`.`].join("\n");
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

const table = codeSizeTable();
console.log(table);
if (process.argv.includes("--write")) {
  const text = readFileSync(README, "utf8");
  const next = text.replace(/(<!-- code-size:start -->\n)[\s\S]*?(<!-- code-size:end -->)/, (_, a, b) => `${a}${table}\n${b}`);
  if (!next.includes(table)) throw new Error(`no code-size markers in ${README}`);
  writeFileSync(README, next);
}
