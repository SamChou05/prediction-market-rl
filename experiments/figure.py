"""Draw the synthetic study's mean P&L and reward in a portable SVG."""

import json
from pathlib import Path
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parents[1] / "results"
LABELS = {
    "inventory": "Inventory rule",
    "q-1048576": "Q-learning",
    "idle": "Idle",
    "ppo-1048576": "PPO",
    "fixed": "Fixed",
    "random": "Random",
    "dqn-1048576": "DQN",
}


def draw(results: dict) -> str:
    low, high = -0.1, 0.225
    ink, muted, teal, orange = "#182f38", "#435762", "#007464", "#b9441b"
    svg = ET.Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        viewBox="0 0 850 434",
        width="850",
        height="434",
        role="img",
    )
    ET.SubElement(svg, "title").text = "Mean reward equals mean net P&L minus inventory penalty"
    ET.SubElement(svg, "rect", width="850", height="434", rx="12", fill="#fbfcfa")

    def label(x, y, value, size=15, color=ink, weight=400, anchor="start"):
        ET.SubElement(
            svg,
            "text",
            x=str(x),
            y=str(y),
            fill=color,
            **{
                "font-family": "system-ui, sans-serif",
                "font-size": str(size),
                "font-weight": str(weight),
                "text-anchor": anchor,
            },
        ).text = value

    def scale(x):
        if not low <= x <= high:
            raise ValueError("update the plot scale to fit the study")
        return f"{165 + (x - low) * 480 / (high - low):.2f}"

    label(24, 35, "The cost of holding inventory", 23, ink, 650)
    label(
        24,
        61,
        "5,000 common markets · simulated dollars per episode · five fits per learner",
        15,
        muted,
    )
    label(24, 100, "Policy", 14, muted, 600)
    label(734, 100, "Reward", 14, orange, 650, "end")
    label(822, 100, "Net P&L", 14, teal, 650, "end")
    for tick in [-0.1, -0.05, 0, 0.05, 0.1, 0.15, 0.2]:
        x = scale(tick)
        ET.SubElement(
            svg, "line", x1=x, x2=x, y1="110", y2="382", stroke="#d8dfdc" if tick else "#5b716d"
        )
        label(x, 100, f"{tick:.2f}".replace("-", "−") if tick else "0", 13, muted, 400, "middle")
    for i, (key, name) in enumerate(LABELS.items()):
        row = results["policies"][key]
        reward, pnl = row["mean_reward"], row["mean_pnl"]
        y = 130 + i * 39
        left, right = scale(reward), scale(pnl)
        label(24, y + 5, name, 16, ink, 650 if i == 0 else 450)
        ET.SubElement(
            svg,
            "line",
            x1=left,
            y1=str(y),
            x2=right,
            y2=str(y),
            stroke="#9bb3af",
            **{"stroke-width": "3.5"},
        )
        ET.SubElement(svg, "circle", cx=right, cy=str(y), r="6", fill=teal)
        ET.SubElement(
            svg,
            "rect",
            x=str(float(left) - 5),
            y=str(y - 5),
            width="10",
            height="10",
            fill=orange,
            transform=f"rotate(45 {left} {y})",
            stroke="#fbfcfa",
        )
        label(734, y + 5, f"{reward:.3f}".replace("-", "−"), 15, orange, 570, "end")
        label(822, y + 5, f"{pnl:.3f}".replace("-", "−"), 15, teal, 570, "end")
    label(24, 413, "◆  Reward", 14, orange, 620)
    label(158, 413, "●  Net P&L", 14, teal, 620)
    label(302, 413, "The distance between the two is the mean inventory penalty.", 14, muted)
    ET.indent(svg)
    return ET.tostring(svg, encoding="unicode") + "\n"


if __name__ == "__main__":
    metrics = json.loads((ROOT / "metrics/default.json").read_text())
    (ROOT / "reward.svg").write_text(draw(metrics), encoding="utf-8")
