/**
 * Browser store: the same `resolveFile` / `snapshot` / `fetchFile`
 * signatures, backed by the Cache API (`caches.open(cacheDir ?? "hf-cache")`).
 *
 * Keys are commit-pinned resolve URLs
 * (`{endpoint}/{repo}/resolve/{commit}/{file}`), which are immutable, so a
 * hit never needs revalidation. Revision -> commit mappings are stored as
 * tiny synthetic entries under `{endpoint}/{repo}/refs/{revision}`, which
 * is what makes offline resolution of "main" possible.
 *
 * `resolveFile` returns the key URL; read it with `fetchFile` (or
 * `(await caches.open(name)).match(url)`).
 */
import {
  COMMIT_RE,
  HfCacheError,
  authHeaders,
  endpointOf,
  fetchRevisionInfo,
  filterFiles,
  httpError,
  isNetworkError,
  isOffline,
  mapLimit,
  readBody,
  resolveUrl,
  validateFilename,
  validateRepo,
  type HubOptions,
  type ProgressEvent,
  type SnapshotOptions,
  type SnapshotResult,
} from "./common.ts";

/** Minimal CacheStorage surface used here (lets tests and non-window workers inject one). */
export interface CacheLike {
  match(request: string): Promise<Response | undefined>;
  put(request: string, response: Response): Promise<void>;
  /** Needed by `resume` to clean up its parts (the real `Cache` has it). */
  delete?(request: string): Promise<boolean>;
  /** Needed to find parts that a later download can no longer use (the real `Cache` has it). */
  keys?(request?: string, options?: { ignoreSearch?: boolean }): Promise<readonly { url: string }[]>;
}
export interface CacheStorageLike {
  open(name: string): Promise<CacheLike>;
}

export interface BrowserHubOptions extends HubOptions {
  /** CacheStorage to use (default globalThis.caches). */
  caches?: CacheStorageLike;
  /**
   * Keep completed parts of a download in the cache, so that a later call
   * (also after a page reload) continues with a `Range` request instead of
   * starting over. Default false. Ignored if the cache has no `delete`.
   */
  resume?: boolean;
  /** Part size in bytes for `resume` (default 32 MiB). */
  partSize?: number;
}

const DEFAULT_PART_SIZE = 32 * 1024 * 1024;

async function openCache(options: BrowserHubOptions): Promise<CacheLike> {
  const storage = options.caches ?? (globalThis as { caches?: CacheStorageLike }).caches;
  if (!storage) throw new HfCacheError("OfflineCacheMiss", "no Cache API in this runtime (pass options.caches)");
  return storage.open(options.cacheDir ?? "hf-cache");
}

function base(options: HubOptions, repo: string): string {
  const type = options.repoType ?? "model";
  return `${endpointOf(options)}/${type === "model" ? "" : `${type}s/`}${repo}`;
}

function refKey(options: HubOptions, repo: string, revision: string): string {
  return `${base(options, repo)}/refs/${encodeURIComponent(revision)}`;
}

async function cachedCommit(cache: CacheLike, options: HubOptions, repo: string, revision: string): Promise<string | undefined> {
  if (COMMIT_RE.test(revision)) return revision;
  const hit = await cache.match(refKey(options, repo, revision));
  const commit = hit ? (await hit.text()).trim() : undefined;
  return commit && COMMIT_RE.test(commit) ? commit : undefined;
}

async function rememberCommit(cache: CacheLike, options: HubOptions, repo: string, revision: string, commit: string): Promise<void> {
  if (revision !== commit) await cache.put(refKey(options, repo, revision), new Response(commit, { headers: { "Content-Type": "text/plain" } }));
}

async function pinCommit(cache: CacheLike, repo: string, options: BrowserHubOptions): Promise<{ commit: string; files?: string[] }> {
  const revision = options.revision ?? "main";
  if (COMMIT_RE.test(revision)) return { commit: revision };
  if (isOffline(options)) {
    const commit = await cachedCommit(cache, options, repo, revision);
    if (!commit) throw new HfCacheError("OfflineCacheMiss", `${repo}@${revision}: no cached revision (offline mode)`);
    return { commit };
  }
  try {
    const info = await fetchRevisionInfo(repo, options);
    await rememberCommit(cache, options, repo, revision, info.commit);
    return info;
  } catch (e) {
    if (!isNetworkError(e)) throw e;
    const commit = await cachedCommit(cache, options, repo, revision);
    if (!commit) throw new HfCacheError("OfflineCacheMiss", `${repo}@${revision}: Hub unreachable and no cached revision`, { cause: e });
    return { commit };
  }
}

const PART_QUERY = "?hf-cache-part=";

/** Delete every part entry whose URL starts with `prefix`, whatever its part size; returns how many. */
async function deleteParts(cache: CacheLike, prefix: string, entries: readonly { url: string }[]): Promise<number> {
  // The cache normalizes the URLs of its entries, so compare with a normalized prefix.
  const start = new URL(prefix).href;
  let count = 0;
  for (const { url } of entries) {
    if (url.startsWith(start) && url.includes(PART_QUERY) && (await cache.delete!(url))) count++;
  }
  return count;
}

async function ensureCached(cache: CacheLike, repo: string, file: string, commit: string, options: BrowserHubOptions): Promise<string> {
  const key = resolveUrl(endpointOf(options), repo, options.repoType ?? "model", commit, file);
  if (await cache.match(key)) return key;
  if (isOffline(options)) throw new HfCacheError("OfflineCacheMiss", `${repo}@${commit}:${file} is not cached (offline mode)`);
  const what = `${repo}@${commit}:${file}`;
  const request = async (from: number): Promise<Response> => {
    try {
      return await (options.fetch ?? globalThis.fetch)(key, {
        headers: { ...authHeaders(options.token), ...(from ? { Range: `bytes=${from}-` } : {}) },
        ...(options.signal ? { signal: options.signal } : {}),
      });
    } catch (e) {
      if (isNetworkError(e)) throw new HfCacheError("OfflineCacheMiss", `${what} is not cached and the Hub is unreachable`, { cause: e });
      throw e;
    }
  };

  const partSize = options.resume && cache.delete ? (options.partSize ?? DEFAULT_PART_SIZE) : 0;
  if (!Number.isInteger(partSize) || partSize < 0) throw new RangeError(`hf-cache: partSize must be a positive integer, got ${partSize}`);
  // Part entries hold exactly `partSize` bytes each, so their count is the resume offset.
  const partKey = (i: number) => `${key}${PART_QUERY}${partSize}-${i}`;
  const parts: Blob[] = [];
  if (partSize) {
    for (let hit; (hit = await cache.match(partKey(parts.length))); ) {
      const part = await hit.blob();
      if (part.size !== partSize) break;
      parts.push(part);
    }
  }
  const dropParts = async (count: number) => {
    for (let i = 0; i < count; i++) await cache.delete!(partKey(i));
  };

  let offset = parts.length * partSize;
  let res = await request(offset);
  // The server ignored the range (200) or rejects it (416), or answered with another one: start over.
  // Any other error says nothing about the parts, so they stay for the next call.
  const range = res.headers.get("content-range");
  if (offset && (res.status === 200 || res.status === 416 || (res.status === 206 && range !== null && !range.startsWith(`bytes ${offset}-`)))) {
    await dropParts(parts.length);
    parts.length = 0;
    offset = 0;
    if (res.status !== 200) {
      await res.body?.cancel();
      res = await request(0);
    }
  }
  if (!res.ok) {
    await res.body?.cancel();
    throw httpError(res, what);
  }
  const len = res.headers.get("content-length");
  const total = len === null ? undefined : offset + Number(len);
  const onProgress = options.onProgress && ((e: ProgressEvent) => options.onProgress!({ ...e, loaded: offset + e.loaded }));
  let pending: Uint8Array[] = [];
  let pendingSize = 0;
  for await (let chunk of readBody(res, file, total, onProgress)) {
    while (partSize && pendingSize + chunk.byteLength >= partSize) {
      const head = partSize - pendingSize;
      const part = new Blob([...pending, chunk.subarray(0, head)] as BlobPart[]);
      await cache.put(partKey(parts.length), new Response(part));
      parts.push(part);
      chunk = chunk.subarray(head);
      pending = [];
      pendingSize = 0;
    }
    pending.push(chunk);
    pendingSize += chunk.byteLength;
  }
  const body = new Blob([...parts, ...pending] as BlobPart[]);
  if (total !== undefined && body.size !== total) {
    // Too long means the parts are unusable; too short keeps them for the next try.
    if (body.size > total) await dropParts(parts.length);
    throw new HfCacheError("HttpError", `${file}: downloaded ${body.size} bytes, expected ${total}`);
  }
  // Only a complete body is ever put under `key`, so a failed download never looks cached.
  await cache.put(key, new Response(body, { headers: { "Content-Type": res.headers.get("content-type") ?? "application/octet-stream", "Content-Length": String(body.size) } }));
  // No part of this file is of use any more, also not one from an earlier try with another `partSize`.
  if (cache.delete && cache.keys) await deleteParts(cache, `${key}${PART_QUERY}`, await cache.keys(key, { ignoreSearch: true }));
  else await dropParts(parts.length);
  return key;
}

/** Cache key URL (commit-pinned resolve URL) of `file`, downloading it into the cache if needed. */
export async function resolveFile(repo: string, file: string, options: BrowserHubOptions = {}): Promise<string> {
  validateRepo(repo);
  validateFilename(file);
  const cache = await openCache(options);
  // Online, a branch/tag is re-pinned (one small API call); offline or with
  // the Hub unreachable the cached mapping is used. Commit hashes skip it.
  const { commit } = await pinCommit(cache, repo, options);
  return ensureCached(cache, repo, file, commit, options);
}

/** Same contract as the Node version; `dir` is the commit-pinned base URL `{endpoint}/{repo}/resolve/{commit}/`. */
export async function snapshot(repo: string, options: SnapshotOptions & BrowserHubOptions = {}): Promise<SnapshotResult> {
  validateRepo(repo);
  for (const f of options.files ?? []) validateFilename(f);
  const cache = await openCache(options);
  const pinned = await pinCommit(cache, repo, options);
  let files: string[];
  if (options.files) files = [...options.files];
  else if (pinned.files) files = filterFiles(pinned.files, options.allowPatterns, options.ignorePatterns);
  else if (!isOffline(options)) files = filterFiles((await fetchRevisionInfo(repo, { ...options, revision: pinned.commit })).files, options.allowPatterns, options.ignorePatterns);
  else throw new HfCacheError("OfflineCacheMiss", `${repo}: offline snapshot in the browser needs an explicit \`files\` list (the Cache API has no directory listing)`);
  await mapLimit(files, options.concurrency ?? 4, (f) => ensureCached(cache, repo, f, pinned.commit, options));
  const dir = resolveUrl(endpointOf(options), repo, options.repoType ?? "model", pinned.commit, "x").replace(/x$/, "");
  return { dir, files: files.sort(), commit: pinned.commit };
}

/**
 * Delete the parts that unfinished `resume` downloads of `repo` left in the
 * cache, at every commit, and return how many there were. Finished files stay.
 * Parts of a commit that the branch has moved away from are never used again,
 * so call this once a download has finished. Parts of a download that you
 * still want to continue are deleted too.
 */
export async function clearParts(repo: string, options: BrowserHubOptions = {}): Promise<number> {
  validateRepo(repo);
  const cache = await openCache(options);
  if (!cache.delete || !cache.keys) throw new TypeError("hf-cache: clearParts needs a cache with `keys` and `delete`");
  return deleteParts(cache, `${base(options, repo)}/resolve/`, await cache.keys());
}

/** The file's content from the cache (downloading first if needed). Default: a Blob. */
export async function fetchFile(repo: string, file: string, options: BrowserHubOptions & { as: "arraybuffer" }): Promise<ArrayBuffer>;
export async function fetchFile(repo: string, file: string, options?: BrowserHubOptions & { as?: "blob" }): Promise<Blob>;
export async function fetchFile(repo: string, file: string, options: BrowserHubOptions & { as?: "blob" | "arraybuffer" } = {}): Promise<Blob | ArrayBuffer> {
  const key = await resolveFile(repo, file, options);
  const hit = await (await openCache(options)).match(key);
  if (!hit) throw new HfCacheError("OfflineCacheMiss", `${key} vanished from the cache`);
  return options.as === "arraybuffer" ? hit.arrayBuffer() : hit.blob();
}

export {
  HfCacheError,
  filterFiles,
  globToRegExp,
  type HfCacheErrorCode,
  type HubOptions,
  type ProgressEvent,
  type RepoType,
  type SnapshotOptions,
  type SnapshotResult,
} from "./common.ts";
