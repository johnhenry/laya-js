/** Aggregates `load()`'s per-file `onProgress` events. No DOM. */
export interface LoadProgress {
  loaded: number;
  total: number;
  file?: string;
  /** Files seen so far with a known size. */
  files: number;
}

export interface FileProgress {
  file: string;
  loaded: number;
  total?: number;
}

/**
 * `update` takes one event and returns the totals over all files;
 * `downloaded()` is the bytes received in this session. hf-cache's first
 * event for a file has `loaded` = what an earlier, interrupted download left
 * in the cache, so that part counts as loaded but not as downloaded.
 */
export function createProgressTotals(): { update(e: FileProgress): LoadProgress; downloaded(): number } {
  const perFile = new Map<string, { loaded: number; total: number }>();
  let downloaded = 0;
  return {
    update(e) {
      const prev = perFile.get(e.file);
      downloaded += prev ? e.loaded - prev.loaded : 0;
      perFile.set(e.file, { loaded: e.loaded, total: e.total ?? Math.max(e.loaded, prev?.total ?? 0) });
      let loaded = 0;
      let total = 0;
      for (const v of perFile.values()) {
        loaded += v.loaded;
        total += v.total;
      }
      return { loaded, total, file: e.file, files: perFile.size };
    },
    downloaded: () => downloaded,
  };
}

/** Bytes of a `resume` part entry in hf-cache's browser store (`…?hf-cache-part=<size>-<index>`), else undefined. */
export function cachedPartBytes(url: string): number | undefined {
  const m = /[?&]hf-cache-part=(\d+)-\d+$/.exec(url);
  return m ? Number(m[1]) : undefined;
}
