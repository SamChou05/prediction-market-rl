#!/bin/bash
# Double-click from Finder to start or reopen the local paper desk.
set -eu
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
address="http://127.0.0.1:8765/"
if curl -q -fs --noproxy '*' --max-time 2 "$address" | grep -Fq '<title>Market desk · Paper research</title>'; then
    exec open "$address"
fi
if [ -x .venv/bin/pmrl ]; then
    exec .venv/bin/pmrl desk --open
fi
if command -v uv >/dev/null 2>&1; then
    exec uv run --locked pmrl desk --open
fi
echo "Install uv from https://docs.astral.sh/uv/ and open this file again."
read -r -p "Press Return to close."
