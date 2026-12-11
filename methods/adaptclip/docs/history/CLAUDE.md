# CLAUDE.md — Claude-only additions (v1.0, 2026-11-22)

@AGENTS.md

Loaded automatically by Claude Code in this folder. The shared rules are in `AGENTS.md` (imported above).

## Claude-only items
- **Attribution off:** `.claude/settings.json` sets `attribution` to empty strings. Never add a
  `Co-Authored-By` trailer or a "Generated with" line.
- **Usage pacing (Pro plan):** check usage before every batch of heavy work and stop at about 85% of the 5-hour
  limit. Start a fresh session when the context passes about 300k tokens; work resumes from `STATE.md`.
- **No parallel Claude agents** (they exhaust the plan's usage); one unit at a time. Read material yourself.
- **Questions:** use AskUserQuestion, at most 4 questions per round, recommended option first.
- **Hooks** (`.claude/settings.json`; scripts in `.claude/hooks/`; tests:
  `uv run --no-project --python 3.12 --with pytest pytest tests/hooks -q`):
  - SessionStart prints `STATE.md` and warns if the guard's self-test fails.
  - PreToolUse (Bash, Read) runs `guard.py` (copied unchanged from the owner's DefectLens project on
    2026-11-22). It **blocks** commands that discard work or history, force-pushes, disk wipes, system-setting
    changes and commits with AI attribution; it **asks the owner** before recursive deletes outside temporary
    folders, global installs, publication (this includes `kaggle kernels/datasets/models` commands), paid cloud
    jobs, schedules and secrets files. It is a safety net, not a security boundary.
