# Contributing to gabbro-wave

Updated 2026-11-09 13:06 MST

Everything in the core's `CONTRIBUTING.md` and `CLEANROOM.md`
applies here unchanged; this file only states what is specific to
the sibling.

- **DCO sign-off** (`git commit -s`) on every commit, merge commits
  included (`git merge --signoff`), checked by ci on every commit a
  push or a pull request adds. No AI tool is ever named as a commit's
  author, committer, or co-author (no `Co-Authored-By` trailer names
  one), and ci refuses a commit that does (the core's
  `CONTRIBUTING.md` sect. 1a). There is no CLA (the core's
  `CONTRIBUTING.md` sect. 1b).
- **The clean room**: `CLEANROOM.md` here binds the core's policy
  at the pin and adds the sibling's own rules (the literature first,
  the CWP_CTEAM audit as the provenance record, flagged files
  unread). Every external source consulted goes in `PROVENANCE.md`
  here, in the same PR as the work that consulted it.
- **The core pin** (`meta/CORE_PIN`) is bumped deliberately, in its
  own commit, with the reason in the message. A tooling fix in the
  core reaches this repo only through a bump, which is what keeps
  the gates and the library versioned together (ADR 0014). The file
  is one line, the tag and the full sha it resolves to; a bump
  writes both, the sha from `git rev-parse <tag>^{commit}` in the
  core, and `make core-pin CORE=<the core at that sha>` passes
  before the commit, as it must in every ci job. `pyproject.toml`'s
  `gabbro` dependency takes the same sha (a tag can move, a sha
  cannot). The build takes the core as a checkout,
  `CORE=<path to gabbro>`; core sources are never vendored here.
- **Spec before code.** A kernel lands after its spec: the analytic
  or reference case, the tolerance, and, for a tool with a card
  backend, the cpu/gpu agreement gate, written first. A tool without
  an executable example does not merge.
- **The device story** (core `docs/design/gpu-device-story.md`)
  shapes every device-capable tool here: one `tool.toml` with a
  `[device]` table, one shared core, a cpu backend that is the
  reference, dispatch and memory movement in the backends and
  nothing else.
- **The style** is the core's (`CONTRIBUTING.md` sect. 6).
- If you have read Madagascar source code in the last 12 months, do
  not contribute kernel code here. Say so in your PR.
