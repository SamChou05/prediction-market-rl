"""Learn market making through simulation, replay and read-only paper trading."""

import argparse
import csv
import json
import sys
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

import httpx

from pmrl import agents
from pmrl.env import MarketEnv
from pmrl.evaluation import episode_rows, evaluate, report, run_episode
from pmrl.public import discover, poll, record, write_row
from pmrl.replay import read_books, replay
from pmrl.spec import MarketConfig

RULES = ("idle", "fixed", "inventory", "random")


def _json(obj) -> str:
    return json.dumps(obj, indent=2, allow_nan=False)


def _positive(value: str) -> int:
    if int(value) <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return int(value)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pmrl", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    desk = sub.add_parser("desk", help="open the local Polymarket cost and forecast desk")
    desk.add_argument(
        "--port", type=int, default=8765, help="loopback port, or 0 for an available port"
    )
    desk.add_argument("--journal", type=Path, default=Path("runs/desk/forecasts.sqlite3"))
    desk.add_argument("--scan", action="store_true", help="enable the automated paper scanner")
    desk.add_argument("--open", action="store_true", help="open your default browser")
    demo = sub.add_parser("demo", help="train a small Q-table and compare it with four rules")
    demo.add_argument("--steps", type=_positive, default=16384, help="training transitions")
    demo.add_argument("--seed", type=int, default=11, help="training seed")

    train = sub.add_parser("train", help="fit and save one policy")
    train.add_argument("algorithm", choices=("q", "dqn", "ppo"))
    train.add_argument("--steps", type=_positive, default=32768, help="training transitions")
    train.add_argument("--seed", type=int, default=11)
    train.add_argument(
        "--reward-mode",
        choices=("binary", "posterior", "innovation"),
        default="binary",
        help="training signal only, evaluation always uses binary settlement",
    )
    train.add_argument("--out", type=Path, required=True, help="new model JSON file")

    compare = sub.add_parser(
        "evaluate", help="test rules and saved models on common simulated paths"
    )
    compare.add_argument(
        "--model", type=Path, action="append", default=[], help="repeat to compare"
    )
    for p in (demo, compare):
        p.add_argument("--episodes", type=_positive, default=200)
        p.add_argument("--start-seed", type=int, default=1000000, help="first evaluation seed")
        p.add_argument("--reference", choices=RULES, default="inventory")
        p.add_argument("--out", type=Path, help="new directory for summary and episode data")

    inspect = sub.add_parser("inspect", help="export a self-contained episode explorer")
    inspect.add_argument("--seed", type=int, default=1000000, help="scenario seed")
    inspect.add_argument(
        "--model", type=Path, action="append", default=[], help="repeat to compare learned policies"
    )
    inspect.add_argument("--out", type=Path, required=True, help="new standalone HTML file")
    trace = sub.add_parser("trace", help="print a simulated episode, one JSON line per decision")
    search = sub.add_parser("discover", help="list public Polymarket YES token IDs")
    search.add_argument("--limit", type=int, default=10)
    capture = sub.add_parser("record", help="save public top-of-book snapshots to JSONL")
    paper = sub.add_parser("paper", help="record public books and simulate a paper policy")
    historical = sub.add_parser("replay", help="evaluate a policy on a saved JSONL tape")
    historical.add_argument("tape", type=Path)
    historical.add_argument("--settlement", type=int, choices=(0, 1), help="verified final outcome")
    for p in (capture, paper):
        p.add_argument("--token", required=True, help="decimal outcome token ID")
        p.add_argument("--count", type=_positive, default=12, help="maximum number of GET requests")
        p.add_argument("--interval", type=float, default=5.0, help="seconds between GETs (>=1)")
        p.add_argument("--out", type=Path, required=True, help="new JSONL recording")
    for p in (paper, historical):
        p.add_argument("--max-gap-ms", type=_positive, default=60_000)
        p.add_argument("--max-age-ms", type=int, default=60_000)
        p.add_argument("--latency-ms", type=int, default=0)
        p.add_argument("--trace", type=Path, help="new JSONL file with fill and position details")
    for p in (paper, historical, trace):
        group = p.add_mutually_exclusive_group()
        group.add_argument("--policy", choices=RULES, default="inventory")
        group.add_argument("--model", type=Path)
        p.add_argument(
            "--seed", type=int, default=314, help="random policy and trace scenario seed"
        )
    for p in (demo, train, compare, trace, paper, historical, inspect):
        p.add_argument("--config", type=Path, help="JSON object of MarketConfig settings")
    return parser


def _config(path: Path | None, models=()) -> MarketConfig:
    if path is None:
        configs = [MarketConfig(**model.metadata["config"]) for model in models]
        if len(set(configs)) > 1:
            raise ValueError("different training environments, choose a common --config")
        return configs[0] if configs else MarketConfig()
    values = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(values, dict):
        raise ValueError("config must be a JSON object")
    try:
        return MarketConfig(**values)
    except TypeError as exc:
        raise ValueError(f"invalid config: {exc}") from exc


def _named_models(paths: list[Path]) -> dict[str, agents.Model]:
    names = [path.stem for path in paths]
    if set(names).intersection(RULES) or len(set(names)) != len(names):
        raise ValueError("give each model a distinct filename different from a rule name")
    return {path.stem: agents.load(path) for path in paths}


def _compare(args):
    output = args.out
    if output and output.exists():
        raise FileExistsError(f"output already exists: {output}")
    if args.command == "demo":
        config = _config(args.config)
        fitted = {"q": agents.train("q", config, args.steps, args.seed)}
    else:
        fitted = _named_models(args.model)
        config = _config(args.config, fitted.values())
    policies = {name: agents.baseline(name, 314) for name in RULES}
    policies.update(fitted)
    seeds = range(args.start_seed, args.start_seed + args.episodes)
    results = evaluate(policies, config, seeds)
    summary = report(results, args.reference)
    summary.update(
        {
            "config": asdict(config),
            "start_seed": args.start_seed,
            "random_policy_seed": 314,
            "models": {name: m.metadata for name, m in fitted.items()},
        }
    )
    print(f"{args.episodes} paired episodes | dollars per episode | relative to {args.reference}")
    print(
        f"{'Policy':<16} {'P&L':>8} {'Reward':>8} {'Worst 5%':>9} {'Fills':>7}    Reward difference [95% CI]"
    )
    for name, row in summary["policies"].items():
        delta = row["delta_reward"]
        interval = delta["ci95"]
        ci = "" if interval is None else f" [{interval[0]:+.4f}, {interval[1]:+.4f}]"
        print(
            f"{name:<16} {row['mean_pnl']:8.4f} {row['mean_reward']:8.4f} "
            f"{row['worst_5pct_mean_pnl']:9.4f} {row['mean_fills']:7.2f}    "
            f"{delta['mean']:+.4f}{ci}"
        )
    if output:
        output.mkdir(parents=True)
        (output / "summary.json").write_text(_json(summary) + "\n", encoding="utf-8")
        rows = episode_rows(results)
        first = next(rows)
        with (output / "episodes.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(first))
            writer.writeheader()
            writer.writerow(first)
            writer.writerows(rows)
        if args.command == "demo":
            from pmrl.page import export_episode

            fitted["q"].save(output / "q.json")
            export_episode(output / "episode.html", config, args.start_seed, fitted["q"])
        print(f"Saved {output}")


def _run(args):
    if args.command == "desk":
        from pmrl.desk import serve

        if args.scan:
            return serve(args.journal, args.port, args.open, scan=True)
        return serve(args.journal, args.port, args.open)
    if args.command in {"demo", "evaluate"}:
        return _compare(args)
    if args.command == "train":
        if args.out.exists():
            raise FileExistsError(f"model already exists: {args.out}")
        model = agents.train(
            args.algorithm,
            _config(args.config),
            args.steps,
            args.seed,
            reward_mode=args.reward_mode,
        )
        model.save(args.out)
        print(f"Saved {args.out} after {model.metadata['actual_steps']} transitions")
        return
    if args.command == "discover":
        with httpx.Client(timeout=10) as client:
            print(_json([asdict(market) for market in discover(client, args.limit)]))
        return
    if args.command == "inspect":
        from pmrl.page import export_episode

        if len(args.model) > 1:
            models = _named_models(args.model)
            config = _config(args.config, models.values())
            export_episode(args.out, config, args.seed, models=models)
        else:
            model = agents.load(args.model[0]) if args.model else None
            config = _config(args.config, [model] if model else [])
            export_episode(args.out, config, args.seed, model)
        print(f"Saved {args.out}")
        return
    if args.command != "record":
        model = agents.load(args.model) if args.model else None
        policy_seed = 314 if args.command == "trace" else args.seed
        policy = model or agents.baseline(args.policy, policy_seed)
        config = _config(args.config, [model] if model else [])
    if args.command == "trace":
        with MarketEnv(config) as env:
            run_episode(env, policy, args.seed, on_step=lambda row: write_row(sys.stdout, row))
        return
    with ExitStack() as stack:
        if args.command == "replay":
            books = read_books(args.tape)
        else:
            client = stack.enter_context(httpx.Client(timeout=10))
            samples = poll(
                client,
                args.token,
                count=args.count,
                interval=args.interval,
                on_error=lambda msg: print(msg, file=sys.stderr),
            )
            books = record(samples, args.out)
        stack.callback(books.close)
        if args.command == "record":
            print(f"Recorded {sum(1 for _ in books)} snapshots in {args.out}")
            return
        callback = None
        if args.trace:
            args.trace.parent.mkdir(parents=True, exist_ok=True)
            stream = stack.enter_context(args.trace.open("x", encoding="utf-8"))

            def callback(row):
                write_row(stream, row)

        result = replay(
            books,
            policy,
            config,
            settlement=getattr(args, "settlement", None),
            max_gap_ms=args.max_gap_ms,
            max_age_ms=args.max_age_ms,
            latency_ms=args.latency_ms,
            on_step=callback,
        )
        result.update(
            {
                "config": asdict(config),
                "policy": str(args.model or args.policy),
                "max_gap_ms": args.max_gap_ms,
                "max_age_ms": args.max_age_ms,
                "latency_ms": args.latency_ms,
                "seed": args.seed,
            }
        )
        if result["decisions_past_horizon"]:
            print(
                f"Warning: {result['decisions_past_horizon']} of {result['decisions']} decisions "
                "used zero time left. Set steps in --config to the planned session horizon.",
                file=sys.stderr,
            )
        print(_json(result))


def main(argv: list[str] | None = None):
    parser = _parser()
    try:
        _run(parser.parse_args(argv))
    except (ValueError, OSError, ImportError, httpx.HTTPError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
