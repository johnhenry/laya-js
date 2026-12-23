---
"@johnhenry/hf-cache": patch
---

Browser store: opt-in resumable downloads (`resume: true`, `partSize`). Completed parts are kept in the cache and a later call continues with a `Range` request.
