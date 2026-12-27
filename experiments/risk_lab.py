"""Refresh the embedded, policy-level means in the offline risk exercise."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results"
PAGE = ROOT / "risk-lab.html"
BEGIN = '<script type="application/json" id="means">'
END = "</script>"
POLICIES = ("innovation", "inventory", "binary", "idle")


def means():
    """Keep the fee and risk coefficient out of the baseline cash and exposure."""
    output = {}
    for key in ("default", "matched", "selection", "news", "combined"):
        source = "default" if key == "matched" else key
        result = json.loads((ROOT / f"metrics/replication-{source}.json").read_text())
        config = result["config"]
        rows = result["matched_subset"] if key == "matched" else result
        if config["order_size"] != 1 or config["risk_penalty"] != 0.0005:
            raise ValueError("review the lesson's unit assumptions")
        policies = {}
        for name in POLICIES:
            entry = rows["policies"][name]
            policies[name] = {
                "gross": entry["mean_pnl"] + entry["mean_fees"],
                "shares": entry["mean_fills"],
                "penalty": entry["mean_penalty"],
            }
        output[key] = {
            "fee": config["fee"],
            "informed": config["adverse_selection"],
            "volatility": config["volatility"],
            "scenarios": rows["scenarios"],
            "policies": policies,
        }
    return output


def render(page: str) -> str:
    if page.count(BEGIN) != 1 or END not in page.split(BEGIN)[1]:
        raise ValueError("missing or duplicate results element")
    first, rest = page.split(BEGIN)
    _, last = rest.split(END, 1)
    data = json.dumps(means(), ensure_ascii=True, allow_nan=False, indent=2).replace("<", "\\u003c")
    return f"{first}{BEGIN}\n{data}\n{END}{last}"


if __name__ == "__main__":
    PAGE.write_text(render(PAGE.read_text(encoding="utf-8")), encoding="utf-8")
