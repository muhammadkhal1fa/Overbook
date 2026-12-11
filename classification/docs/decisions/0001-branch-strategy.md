# 0001 - Orphan classification branch

- Date: 2026-12-11
- Status: accepted

## Context

The repository contains several independent task branches, including regression and clustering work. The classification work needs a clean, self-contained history that does not interfere with those branches.

## Decision

Create a new orphan branch named `classification` in the same repository. All classification code, configuration, experiments, decisions, and reports live under the `classification/` directory.

Existing branches are not modified, renamed, deleted, or force-pushed. Their history remains available for reference.

## Consequences

- The `classification` branch has no parent commit and shares no history with `main`.
- Integration with the shared project must be done deliberately later, through a dedicated integration branch or a reviewed merge.
- A pull request from this branch to `main` would show files as new because the histories are unrelated.
- The branch remains isolated from ongoing regression and clustering work.
