"""Plot paired per-fit reward and pooled tail losses using the published default metrics."""

import json
from pathlib import Path
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parents[1] / "results"


def draw(study):
    ink, muted, orange, teal, blue = "#162d37", "#46606b", "#b04420", "#006e61", "#355ba0"
    svg = ET.Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        viewBox="0 0 918 495",
        width="918",
        height="495",
        role="img",
    )
    ET.SubElement(svg, "title").text = "Mean reward and average P&L in the worst 5% of episodes"
    ET.SubElement(svg, "rect", width="918", height="495", rx="12", fill="#fbfcfa")

    def label(x, y, value, size=14, color=ink, weight=430, anchor="start"):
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

    def line(x1, y1, x2, y2, color, width=1, dash="none"):
        ET.SubElement(
            svg,
            "line",
            x1=str(x1),
            x2=str(x2),
            y1=str(y1),
            y2=str(y2),
            stroke=color,
            **{"stroke-width": str(width), "stroke-dasharray": dash},
        )

    def height(cents):
        if not -30 <= cents <= 20:
            raise ValueError("update vertical axis")
        return round(409 - 5.4 * (cents + 30), 2)

    def marker(x, y, color):
        if color == teal:
            ET.SubElement(svg, "circle", cx=str(x), cy=str(y), r="5.5", fill=color, stroke="#fff")
        else:
            ET.SubElement(
                svg,
                "rect",
                x=str(x - 5),
                y=str(y - 5),
                width="10",
                height="10",
                fill=color,
                transform=f"rotate(45 {x} {y})",
                stroke="#fff",
            )

    label(26, 38, "How much does the training seed matter?", 24, ink, 670)
    label(
        26,
        66,
        "12 pairs of PPO fits   ·   10,000 shared test markets   ·   simulated dollars per episode",
        15,
        muted,
    )
    marker(34, 101, orange)
    label(48, 106, "Binary PPO", 15, orange, 650)
    marker(182, 101, teal)
    label(196, 106, "Innovation PPO", 15, teal, 650)
    line(357, 101, 381, 101, blue, 2, "5 3")
    label(389, 106, "Inventory rule", 15, blue, 650)
    rows = study["policies"]
    for tick in range(-30, 21, 10):
        y = height(tick)
        line(75, y, 560, y, "#78908d" if tick == 0 else "#d9e3dd")
        label(63, y + 5, f"{tick / 100:.2f}".replace("-", "−"), 14, muted, 450, "end")
    benchmark = height(100 * rows["inventory"]["mean_reward"])
    line(75, benchmark, 560, benchmark, blue, 2, "5 3")
    for i, seed in enumerate(study["training_seeds"]):
        x = 92 + i * 41
        a, b = [
            height(100 * rows[m]["fits"][str(seed)]["mean_reward"])
            for m in ("binary", "innovation")
        ]
        line(x, a, x, b, "#a7bcb7", 2.3)
        marker(x, a, orange)
        marker(x, b, teal)
        label(x, 435, str(seed), 14, muted, 460, "middle")
    label(320, 469, "Training seed", 15, ink, 600, "middle")
    line(588, 93, 588, 467, "#d3ded9")
    label(615, 110, "Average loss in the worst 5%", 17, ink, 640)
    for i, (name, title, color) in enumerate(
        (
            ("inventory", "Inventory rule", blue),
            ("innovation", "Innovation PPO", teal),
            ("binary", "Binary PPO", orange),
        )
    ):
        loss = -rows[name]["worst_5pct_mean_pnl"]
        if not 0 <= loss <= 3:
            raise ValueError("update loss axis")
        y = 160 + i * 87
        label(615, y, title, 15, color, 570)
        label(888, y, f"${loss:.2f}", 16, color, 650, "end")
        line(615, y + 20, 887, y + 20, "#e6ece9", 12)
        line(615, y + 20, round(615 + loss * 272 / 3, 2), y + 20, color, 12)
    label(615, 401, "The highest mean reward and", 15, muted)
    label(615, 423, "the smallest tail loss belong", 15, muted)
    label(615, 445, "to different policies.", 15, muted)
    label(75, 128, "Mean reward", 13, muted, 500)
    ET.indent(svg)
    return ET.tostring(svg, encoding="unicode") + "\n"


if __name__ == "__main__":
    data = json.loads((ROOT / "metrics/replication-default.json").read_text())
    (ROOT / "replication.svg").write_text(draw(data), encoding="utf-8")
