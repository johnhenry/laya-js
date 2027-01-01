# Changelog

## 0.2.0

### Minor Changes

- cd18a20: Needs Node 26 or newer.

### Patch Changes

- Updated dependencies [cd18a20]
  - @johnhenry/pyjson@0.2.0

## 0.1.1

### Patch Changes

- 1adc4c7: Republish with an npm provenance attestation (built and published by GitHub Actions). The earlier versions were published from a local machine without provenance. No code changes.
- Updated dependencies [1adc4c7]
  - @johnhenry/pyjson@0.1.2

## 0.1.0

### Minor Changes

- 7fecf44: Initial release: the laya-js package family (0.1.0). See each package's CHANGELOG.md for what ships, and the root README for parity results.

### Patch Changes

- Updated dependencies [7fecf44]
  - @johnhenry/pyjson@0.1.0

First npm distribution of `@johnhenry/laya-core` (never published under any other name). Part of the initial laya-js release; see the [root README](https://github.com/johnhenry/laya-js#readme) for the family and its parity results.

- **Tensor-free Laya logic ported from laya-mlx** (`common.py`, `agent.py`, `prepared.py`, `tokenizer.py`): validation, prompts, tokenization, collation, calibration and result formatting; exact item and result parity on all three checkpoints. [855f699](https://github.com/johnhenry/laya-js/commit/855f699).
