import csv
import json
from pathlib import Path

import pytest

from pmrl.cli import main
from pmrl.replay import read_books

EXAMPLE = Path(__file__).resolve().parents[1] / "data/examples/synthetic.jsonl"


def test_demo_evaluate_and_trace(tmp_path, capsys):
    run = tmp_path / "demo"
    main(["demo", "--steps", "512", "--episodes", "4", "--out", str(run)])
    assert "4 paired episodes" in capsys.readouterr().out
    table = list(csv.DictReader((run / "episodes.csv").read_text().splitlines()))
    assert len(table) == 20
    compare = tmp_path / "eval"
    main(["evaluate", "--model", str(run / "q.json"), "--episodes", "4", "--out", str(compare)])
    assert (run / "summary.json").read_bytes() == (compare / "summary.json").read_bytes()
    assert (run / "episodes.csv").read_bytes() == (compare / "episodes.csv").read_bytes()
    capsys.readouterr()
    main(["trace", "--model", str(run / "q.json")])
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(events) == 60 and "outcome" in events[-1]
    assert all("outcome" not in event for event in events[:-1])


def test_train_and_duplicate_protection(tmp_path):
    path = tmp_path / "q.json"
    config = tmp_path / "config.json"
    config.write_text('{"steps": 8, "fee": 0.001}')
    args = ["train", "q", "--config", str(config), "--steps", "128", "--out", str(path)]
    main(args)
    original = path.read_bytes()
    assert json.loads(original)["metadata"]["config"]["steps"] == 8
    with pytest.raises(SystemExit, match="2"):
        main(args)
    assert path.read_bytes() == original
    with pytest.raises(SystemExit, match="2"):
        main(["evaluate", "--model", str(path), "--start-seed", "10", "--episodes", "3"])


def test_paper_matches_recording(tmp_path, capsys, monkeypatch):
    def fake_poll(client, token_id, **kwargs):
        assert kwargs["count"] == 12
        yield from read_books(EXAMPLE)

    monkeypatch.setattr("pmrl.cli.poll", fake_poll)
    tape = tmp_path / "book.jsonl"
    trace = tmp_path / "paper.jsonl"
    main(["paper", "--token", "123", "--out", str(tape), "--trace", str(trace)])
    paper = json.loads(capsys.readouterr().out)
    assert paper["snapshots"] == 12 and paper["settlement"] is None
    assert len(trace.read_text().splitlines()) == 12
    main(["replay", str(tape)])
    assert paper == json.loads(capsys.readouterr().out)
    main(["replay", str(tape), "--settlement", "1"])
    settled = json.loads(capsys.readouterr().out)
    assert settled["inventory"] == 0 and settled["settlement"] == 1
    with pytest.raises(SystemExit, match="2"):
        main(["paper", "--token", "123", "--out", str(tape), "--settlement", "1"])


@pytest.mark.parametrize("bad", ['{"unknown":1}', '{"steps":"x"}', "[]", "null", '{"steps":0}'])
def test_cli_invalid_config(tmp_path, bad):
    path = tmp_path / "invalid.json"
    path.write_text(bad)
    with pytest.raises(SystemExit, match="2"):
        main(["trace", "--config", str(path)])


def test_random_trace_reproduces_arbitrary_scenario(tmp_path, capsys):
    output = tmp_path / "results"
    main(["evaluate", "--start-seed", "95", "--episodes", "3", "--out", str(output)])
    capsys.readouterr()
    records = list(csv.DictReader((output / "episodes.csv").read_text().splitlines()))
    row = next(r for r in records if r["seed"] == "96" and r["policy"] == "random")
    main(["trace", "--policy", "random", "--seed", "96"])
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert float(row["pnl"]) == events[-1]["equity"]
    assert int(row["fills"]) == sum(r["fills"] for r in events)


def test_warn_for_tape_longer_than_configured_horizon(tmp_path, capsys):
    config = tmp_path / "short.json"
    config.write_text('{"steps": 10}')
    main(["replay", str(EXAMPLE), "--config", str(config)])
    result = capsys.readouterr()
    assert "2 of 12 decisions" in result.err
    assert json.loads(result.out)["decisions_past_horizon"] == 2


def test_standalone_episode(tmp_path):
    page = tmp_path / "offline.html"
    main(["inspect", "--seed", "101", "--out", str(page)])
    html = page.read_text()
    assert "__PMRL_DATA__" not in html and "https://" not in html
    embedded = html.split('id="episode">', 1)[1].split("</script>", 1)[0]
    data = json.loads(embedded)
    assert data["seed"] == 101 and set(data["policies"]) == {"idle", "inventory", "fixed"}
    assert len(data["policies"]["fixed"]["steps"]) == 60


@pytest.mark.parametrize("mode", ["posterior", "innovation"])
def test_trial_reward_never_changes_evaluation(tmp_path, mode, capsys):
    path = tmp_path / "trial.json"
    main(["train", "q", "--steps", "256", "--out", str(path), "--reward-mode", mode])
    capsys.readouterr()
    assert json.loads(path.read_text())["metadata"]["reward_mode"] == mode
    main(["trace", "--model", str(path), "--seed", "18"])
    steps = [json.loads(s) for s in capsys.readouterr().out.splitlines()]
    assert sum(s["reward"] + s["penalty"] for s in steps) == pytest.approx(steps[-1]["equity"])
    assert steps[-1]["outcome"] in (0, 1)


def test_inspect_compares_two_ppo_checkpoints_without_training(tmp_path):
    policies = EXAMPLE.parents[2] / "examples/policies"
    first = policies / "ppo.json"
    second = policies / "ppo-innovation.json"
    page = tmp_path / "compare.html"
    args = ["inspect", "--seed", "73", "--model", str(first), "--model", str(second)]
    main([*args, "--out", str(page)])
    raw = page.read_text()
    data = json.loads(raw.split('id="episode">', 1)[1].split("</script>", 1)[0])
    assert data["seed"] == 73
    assert data["policy_order"] == ["idle", "fixed", "inventory", "ppo", "ppo-innovation"]
    assert data["policies"]["ppo"]["training"]["reward_mode"] == "binary"
    assert data["policies"]["ppo-innovation"]["training"]["reward_mode"] == "innovation"
    assert all(row["summary"]["outcome"] == data["outcome"] for row in data["policies"].values())
    assert "https://" not in raw and "__PMRL_DATA__" not in raw
    with pytest.raises(SystemExit, match="2"):
        main([*args, "--out", str(page)])
    assert page.read_text() == raw

    single = tmp_path / "single.html"
    main(["inspect", "--model", str(second), "--out", str(single)])
    embedded = single.read_text().split('id="episode">', 1)[1].split("</script>", 1)[0]
    assert list(json.loads(embedded)["policies"]) == ["idle", "fixed", "inventory", "ppo"]


@pytest.mark.parametrize("stem", ["ppo", "PPO", "fixed", "random", "bad<tag>"])
def test_inspect_refuses_conflicting_or_unsafe_filename_stems(tmp_path, stem):
    source = EXAMPLE.parents[2] / "examples/policies/ppo.json"
    other = tmp_path / f"{stem}.json"
    other.write_bytes(source.read_bytes())
    page = tmp_path / "compare.html"
    with pytest.raises(SystemExit, match="2"):
        main(["inspect", "--model", str(source), "--model", str(other), "--out", str(page)])
    assert not page.exists()


def test_inspect_models_need_a_common_environment(tmp_path, capsys):
    source = EXAMPLE.parents[2] / "examples/policies/q.json"
    other = tmp_path / "short.json"
    raw = json.loads(source.read_text())
    raw["metadata"]["config"]["steps"] = 7
    other.write_text(json.dumps(raw))
    output = tmp_path / "comparison.html"
    args = ["inspect", "--model", str(source), "--model", str(other), "--out", str(output)]
    with pytest.raises(SystemExit, match="2"):
        main(args)
    assert "choose a common --config" in capsys.readouterr().err
    assert not output.exists()
    config = tmp_path / "shared.json"
    config.write_text('{"steps": 5}')
    main([*args, "--config", str(config)])
    data = json.loads(output.read_text().split('id="episode">', 1)[1].split("</script>", 1)[0])
    assert all(len(p["steps"]) == 5 for p in data["policies"].values())
