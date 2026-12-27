import json
from dataclasses import replace

import numpy as np
import pytest

from pmrl.agents import baseline, train
from pmrl.env import MarketEnv
from pmrl.evaluation import episode_rows, evaluate, paired_delta, report, run_episode, summarize
from pmrl.spec import MarketConfig


def test_idle_and_paired_baselines_are_reproducible():
    config = MarketConfig(steps=20)

    def run():
        return evaluate({p: baseline(p, 1) for p in ("idle", "fixed", "random")}, config, range(32))

    a, b = run(), run()
    assert a == b
    summary = report(a)
    assert summary["policies"]["idle"]["mean_pnl"] == 0
    assert summary["policies"]["idle"]["mean_reward"] == 0
    assert summary["policies"]["fixed"]["delta_pnl"]["ci95"] == [0, 0]
    assert summary["policies"]["fixed"]["action_fraction"]["join"] == 1
    assert len(list(episode_rows(a))) == 96
    assert all(e.fills == e.max_drawdown == 0 for e in a["idle"])
    assert sum(e.fills for e in a["fixed"]) > 0
    json.dumps(summary, allow_nan=False)


def test_trace_and_settlement():
    trace = []
    env = MarketEnv(MarketConfig(steps=4, arrival_rate=1, fee=0.01, risk_penalty=0.1))
    e = run_episode(env, baseline("fixed"), 12, on_step=trace.append)
    assert len(trace) == 4
    assert all("outcome" not in row for row in trace[:-1])
    assert trace[-1]["outcome"] == e.outcome
    assert e.pnl == pytest.approx(sum(r["reward"] + r["penalty"] for r in trace))
    assert e.fees == pytest.approx(0.04)
    assert e.mean_abs_inventory == pytest.approx(np.mean([abs(r["inventory"]) for r in trace]))
    assert e.settlement_change == pytest.approx(e.final_inventory * (e.outcome - trace[-1]["mid"]))
    assert sum(e.actions) == 4
    json.dumps(trace, allow_nan=False)


def test_seed_guard_and_pairing():
    config = MarketConfig(steps=3)
    policies = {"fixed": baseline("fixed"), "q": train("q", config, 128, 12)}
    with pytest.raises(ValueError, match="training seed"):
        evaluate(policies, config, [11, 12, 13])
    with pytest.raises(ValueError, match="duplicates"):
        evaluate(policies, config, [11, 11])
    results = evaluate(policies, config, [1, 2, 3])
    results["q"].reverse()
    with pytest.raises(ValueError, match="paired"):
        report(results)


def test_paired_bootstrap_and_tail():
    a = np.array([0, 1, 2, 3])
    assert paired_delta(a + 3, a) == {"mean": 3, "ci95": [3, 3]}
    assert paired_delta([1], [0])["ci95"] is None
    assert paired_delta(a, a[::-1]) == paired_delta(a, a[::-1])
    with pytest.raises(ValueError):
        paired_delta(a, a[:-1])
    row = run_episode(MarketEnv(), baseline("idle"), 4)
    summary = summarize([replace(row, pnl=p) for p in range(-20, 20)])
    assert summary["worst_5pct_mean_pnl"] == -19.5
