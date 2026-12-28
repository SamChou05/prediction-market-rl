#!/bin/bash
# Double-click to launch the local scanner or resume it in an existing desk.
set -eu
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
address="http://127.0.0.1:8765"
if curl -q -fs --noproxy '*' --max-time 2 "$address/scanner" | grep -Fq '<title>Paper scanner · Market desk</title>'; then
    curl -q -fsS --noproxy '*' --max-time 10 "$address/api/scanner" \
        -H "Origin: $address" -H "X-PMRL: desk" -H "Content-Type: application/json" \
        --data '{"enabled":true}' >/dev/null
    exec open "$address/scanner"
fi
echo "Starting the paper scanner. Keep this window open while collecting data."
if [ -x .venv/bin/pmrl ]; then
    exec .venv/bin/pmrl desk --scan --open
fi
if command -v uv >/dev/null 2>&1; then
    exec uv run --locked pmrl desk --scan --open
fi
echo "Install uv from https://docs.astral.sh/uv/ and open this file again."
read -r -p "Press Return to close."
