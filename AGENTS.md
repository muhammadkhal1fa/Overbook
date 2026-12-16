<!-- COMMANDER-DOCTRINE:BEGIN -->
## Commander doctrine (vault-wide, applies to every agent in this worktree)

- **Orca is the truth.** What exists, who owns it, is it running, how far did it get — check live Orca state
  (`orca worktree ps --json`, `orca worktree show`, `orca terminal list`, `orca orchestration worker-list/show`),
  not memory and not only a Markdown file.
- **The whole vault is visible.** `F:/Notes/` is readable in full: every project, business, holding, agency and
  library. Read the target's own `AGENTS.md`, `_ZONE.md`, `CONTEXT.md`, `INVENTORY.md`, `sources/manifest.md` first.
- **Three indexes, never memory.**
  - Capabilities — what we already have (skills, tools, agents, managers, MCPs): `commander capability-find "<need>"`.
    The capability text says what each thing actually does. Use it; do not rebuild what exists.
  - Places — where work lives (200 Orca worktrees with purpose): `commander place-find "<need>"`.
    Do not create a new worktree when a place already fits.
  - Goals/tasks — why and what is done: `commander brief`, `commander work-next`.
- **One research home.** All research lands in `C:/Users/Adham/orca/workspaces/01-Note-Management/tool-harvester`. Never create a new research worktree.
- **Nothing is done without a report.** Write your report to `C:/Users/Adham/orca/workspaces/01-Note-Management/commander/reports/<goal>/<work-item>__<cli>__<date>.md`
  with absolute paths, byte sizes, commands with exit codes, and explicit NOT-done. A missing deliverable is BLOCKED,
  never done.
- **Outcome gate.** Work is evidence; a goal finishes only when the stated outcome actually happens.
<!-- COMMANDER-DOCTRINE:END -->

