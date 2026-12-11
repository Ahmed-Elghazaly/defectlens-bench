#!/usr/bin/env bash
# The one way this project calls the Kaggle CLI (KNOWLEDGE §5; owner decision 2026-11-22).
# Why main at a pinned commit instead of release 2.2.5: 2.2.5 crashes without `six` and exits 0 when Kaggle
# rejects a push/upload; both are fixed on main (#1239, #1243) but not released yet. kagglesdk is pinned too,
# so the CLI cannot change underneath us. Nothing is installed globally (uvx keeps a cached, isolated env).
# Even with correct exit codes, every push is confirmed afterwards with a status command.
set -euo pipefail
KAGGLE_CLI_SHA=ad776d4dddb30467523e64d245c795e4c7fbe394  # Kaggle/kaggle-api main, 2026-11-18
exec uvx --from "git+https://github.com/Kaggle/kaggle-api@${KAGGLE_CLI_SHA}" --with kagglesdk==0.1.38 kaggle "$@"
