---
"@johnhenry/hf-cache": patch
---

Browser store: parts of a resumable download no longer stay in the cache for good. Storing a file now deletes all of its parts, also when the download was finished without `resume` or with another `partSize`. The new `clearParts(repo)` deletes the parts of downloads that were never finished, for example because the branch moved to another commit.
