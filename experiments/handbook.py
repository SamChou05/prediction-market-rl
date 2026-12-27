"""Build an offline teaching copy with guided labs, source and browsable notes."""

import argparse
import html
import os
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from pmrl.agents import load
from pmrl.cli import main as cli
from pmrl.page import export_episode
from pmrl.spec import MarketConfig

ROOT = Path(__file__).resolve().parents[1]
INTRO = """
<p class="eyebrow">A practical introduction to reinforcement learning</p>
<h1>Can a market maker learn when to trade?</h1>
<p class="lead">A YES share pays $1 if an event happens and $0 otherwise.
Offer to buy at 48¢ and sell at 52¢. What happens when only the buy fills?</p>
<h2>Three experiments to open first</h2>
<p>Each runs in your browser without an installation. Use Back to return here.</p>
<div class="labs">
<a href="labs/episode.html"><b>01</b><span><strong>Follow one order</strong>
Choose Fixed and find the first fill. Would a rising price help your position?</span></a>
<a href="labs/compare.html"><b>02</b><span><strong>Compare two trained agents</strong>
Stop at decision 59. Predict which policy wins, then advance to settlement.</span></a>
<a href="results/risk-lab.html"><b>03</b><span><strong>Find the break-even fee</strong>
Increase the cost of trading until staying idle earns the highest reward.</span></a>
</div>
<h2>Learn the mechanics</h2>
<ol>
<li><a href="docs/learn/README.html">Calculate a fill and update a Q-value by hand.</a>
Open the answers only after making a prediction.</li>
<li><a href="docs/learn/first-hour.html">Spend an hour in the lab.</a>
The <a href="README.html">project guide</a> includes the Python setup and training commands.</li>
<li><a href="docs/algorithms.html">Compare Q-learning, DQN and PPO.</a>
Inspect how each algorithm chooses among seven actions.</li>
</ol>
<h2>Read the evidence</h2>
<p>Start with the <a href="results/README.html">first comparison</a>, then see
<a href="results/rewards.html">what changed with a less noisy reward</a>.
The <a href="results/replication.html">fresh-seed test</a> showed a trade-off
between average reward and large losses. Check the
<a href="results/stream.html">public trade replay</a> and
<a href="results/field.html">interrupted recordings</a> to see how data quality affects conclusions.</p>
<p class="note">All trades are simulated. Public market data was used for observation only.
The source code, lessons and aggregate results are included. Raw recordings stay local.
The lessons work offline. Installing packages and fetching historical or live data require a connection.</p>
"""


def page(path: Path, root: Path, title: str, content: str, revision: str) -> None:
    base = "../" * len(path.relative_to(root).parent.parts)
    path.write_text(
        f"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'self' 'unsafe-inline' file:; img-src 'self' data: file:">
<title>{html.escape(title)} · Prediction market RL</title>
<link rel="stylesheet" href="{base}handbook.css">
</head><body>
<nav aria-label="Lab"><a href="{base}START.html">Prediction market RL</a>
<a href="{base}docs/learn/first-hour.html">First hour</a>
<a href="{base}README.html">Run the project</a>
<a href="{base}results/README.html">Studies</a></nav>
<main>{content}</main>
<footer>Offline edition · {revision} · <a href="{base}START.html">Return to start</a></footer>
</body></html>
""",
        encoding="utf-8",
    )


def render_notes(root: Path, revision: str) -> None:
    import markdown

    for source in sorted(root.rglob("*.md")):
        text = source.read_text(encoding="utf-8")
        match = re.search(r"^# (.*)$", text, re.MULTILINE)
        title = match.group(1) if match else source.stem
        text = text.replace("<details>", '<details markdown="1">')
        body = markdown.markdown(text, extensions=["extra", "toc"])
        body = re.sub(r'href="([^":?#]+)\.md(?=["#])', r'href="\1.html', body)
        body = body.replace("<table>", '<div class="scroll"><table>').replace(
            "</table>", "</table></div>"
        )
        page(source.with_suffix(".html"), root, title, body, revision)
    page(root / "START.html", root, "Start here", INTRO, revision)


def build(out: Path) -> None:
    """Package Git-tracked material only. Never traverse a local data or runs folder."""
    out = out.resolve()
    archive = out.with_name(out.name + ".zip")
    if out.exists() or archive.exists():
        raise FileExistsError("Choose a fresh destination for both the folder and ZIP")
    top = subprocess.check_output(
        ["git", "rev-parse", "--show-toplevel"], cwd=ROOT, text=True
    ).strip()
    if Path(top).resolve() != ROOT:
        raise ValueError("Run the handbook builder from a Git clone of this project")
    revision = subprocess.check_output(
        ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True
    ).strip()
    names = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")
    out.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        folder = Path(temp) / "prediction-market-rl"
        for name in filter(None, names):
            if name.startswith((".github/", "runs/", ".env")):
                continue
            src = ROOT / name
            if not src.is_file() or src.is_symlink():
                raise ValueError(f"Expected a regular tracked file at {src}")
            dest = folder / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(src.read_bytes())
        (folder / "handbook.css").write_bytes((ROOT / "experiments/handbook.css").read_bytes())
        render_notes(folder, revision)
        labs = folder / "labs"
        cli(["demo", "--out", str(labs)])
        models = {
            name: load(folder / f"examples/policies/{name}.json")
            for name in ("ppo", "ppo-innovation")
        }
        export_episode(labs / "compare.html", MarketConfig(), 1_200_000, models=models)
        bundle = Path(temp) / "edition.zip"
        with ZipFile(bundle, mode="x", compression=ZIP_DEFLATED) as stream:
            for f in sorted(folder.rglob("*")):
                if f.is_file():
                    stream.write(f, f.relative_to(temp))
        folder.rename(out)
        os.rename(bundle, archive)
    print(f"Open {out / 'START.html'} or unpack {archive}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/handbook"))
    build(parser.parse_args().out)
