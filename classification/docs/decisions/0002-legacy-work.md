# 0002 - Legacy branches and classification work

- Date: 2026-12-11
- Status: accepted

## Context

Earlier project work exists on several branches. The classification workstream is starting from a clean orphan branch, but the old branches must remain available for inspection and comparison.

## Existing branches

| Branch | Commit | Role |
|---|---|---|
| `main` | `65a7a92e973f00a878798ebe498befa857fd9946` | Shared integration branch |
| `Regression` | `42b5f82d78ac7daea9876d07cd9839c5c88f509c` | Regression workstream |
| `feature/clustering` | `745f6c48fe43649f7f4bd172318013df2a09844d` | Clustering workstream |
| `phase1-classification` | `bd78eef3b9ec975e64877aed282da5a39e75b8fa` | Earlier classification work |

## Decision

Leave all existing branches unchanged. Do not migrate old classification files into the orphan branch automatically. If a specific old model is needed, inspect it on its original branch or add only the selected code under `classification/archive/legacy/` with a short README describing its origin and status.

## How to inspect old work

```powershell
git show origin/phase1-classification:<path>
```

or select the branch in GitHub and browse the file tree.

## Consequences

- Old work remains tracked by GitHub without polluting the clean classification branch.
- The classification branch does not inherit abandoned pipelines or unrelated task files.
- Any later migration of legacy code is explicit and documented.
