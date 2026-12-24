---
"@johnhenry/laya": patch
---

`load()` takes `resume: true` in browsers: an interrupted Hub download keeps its completed parts in the Cache API, and the next `load()` continues it. Off by default. The README gains a table of browser code sizes.
