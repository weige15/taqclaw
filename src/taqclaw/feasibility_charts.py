"""Standalone aggregate SVG charts, rendered without a plotting dependency."""

from .budget_charts import GRID, INK, SUBTLE, label
from .quantclaw import LABELS
from .router_charts import RUST, TEAL, heading
from .verification import write_atomic

BLUE = "#365eab"


def scatter(report, rows, field):
    key = "Request" if field == "request_k" else "Token"
    svg = heading(
        f"Macro accuracy vs {key} K",
        "Each panel shows 1,296 fixed mappings. The frontier considers both budgets, even in this projection.",
        505,
    )
    cap = report["protocol"]["max_k"]
    for x, mode, title in [
        (74, "truth", "True labels"),
        (582, "content", "Content Only"),
    ]:
        group = report["mappings"][mode]["all"]
        best = group["best_dual"]
        front = group["frontier"]
        svg.extend(
            [
                label(x, 119, title, size=19, weight=700),
                label(
                    x + 412, 119, f"{len(front)} frontier points", "end", TEAL, 15, 700
                ),
            ]
        )
        for tick in range(72, 89, 4):
            y = 391 - (tick - 72) * 15
            svg.extend(
                [
                    label(x - 9, y + 5, f"{tick}%", "end", SUBTLE, 14),
                    f'<path d="M{x} {y}h412" stroke="{GRID}"/>',
                ]
            )
        for tick in range(0, 33, 8):
            pos = x + 412 * tick / 32
            color = RUST if tick == cap else SUBTLE
            svg.extend(
                [
                    f'<path d="M{pos} 151v240" stroke="{RUST if tick == cap else GRID}" stroke-dasharray="4 3"/>',
                    label(pos, 414, tick, "middle", color, 14),
                ]
            )

        def point(r, x=x):
            return x + 412 * r[field] / 32, 391 - (100 * r["macro"] - 72) * 15

        dots = [point(r) for r in rows if r["mode"] == mode]
        path = "".join(f"M{u:.1f} {v:.1f}h.01" for u, v in dots)
        svg.append(
            f'<path d="{path}" stroke="#8ca3b8" stroke-linecap="round" stroke-width="4" opacity=".64"/>'
        )
        for row in front:
            u, v = point(row)
            names = " / ".join(row[k] for k in LABELS)
            tooltip = f"{names} · {row['macro']:.2%} · Request {row['request_k']:.2f} · Token {row['token_k']:.2f}"
            svg.append(
                f'<circle cx="{u:.2f}" cy="{v:.2f}" r="4.7" fill="{TEAL}" stroke="white"><title>{tooltip}</title></circle>'
            )
        u, v = point(best)
        svg.extend(
            [
                f'<circle cx="{u:.2f}" cy="{v:.2f}" r="8" stroke="{INK}" stroke-width="2" fill="none"/>',
                label(
                    x,
                    450,
                    f"Best within both caps   {best['macro']:.2%}  ·  {key} K {best[field]:.2f}",
                    weight=700,
                ),
            ]
        )
    svg.append(
        label(
            30,
            484,
            "Green dots form the frontier. Rings mark the highest Macro with both K values at or below 16.",
            color=SUBTLE,
        )
    )
    return svg


def budget(report):
    data = report["budget"]
    svg = heading(
        "How often did A exceed each cap in the development resamples?",
        "10,000 draws of complete sources within Math and Logic. Each bar covers 0.25 K, including its upper edge.",
        477,
    )
    for x, key, title in [(74, "request", "Request K"), (582, "token", "Token K")]:
        field = key + "_k"
        stats = data["distributions"][field]
        rate = data["distributions"][key + "_over"]["mean"]
        svg.extend(
            [
                label(x, 122, title, size=19, weight=700),
                label(x + 408, 122, f"{rate:.2%} over 16", "end", RUST, 18, 700),
            ]
        )
        for pct in range(0, 21, 5):
            y = 369 - 10 * pct
            svg.extend(
                [
                    label(x - 9, y + 5, f"{pct}%", "end", SUBTLE, 14),
                    f'<path d="M{x} {y}h408" stroke="{GRID}"/>',
                ]
            )
        for b in data["histograms"][field]:
            pos = x + (b["upper"] - 12) * 68
            height = 1000 * b["count"] / stats["n"]
            color = RUST if b["upper"] > 16 else TEAL
            svg.append(
                f'<rect x="{pos - 16}" y="{369 - height}" width="15" height="{height}" fill="{color}"><title>{b["count"]:,} draws</title></rect>'
            )
        svg.append(
            f'<path d="M{x + 272} 147v222" stroke="{RUST}" stroke-width="2" stroke-dasharray="4 3"/>'
        )
        for tick in range(12, 19):
            svg.append(
                label(
                    x + (tick - 12) * 68,
                    393,
                    tick,
                    "middle",
                    RUST if tick == 16 else SUBTLE,
                    14,
                )
            )
        svg.append(
            label(
                x,
                433,
                f"Mean {stats['mean']:.2f}     P50 {stats['p50']:.2f}     P95 {stats['p95']:.2f}",
                weight=700,
            )
        )
    svg.append(
        label(
            30,
            462,
            "These frequencies describe this development mix only.",
            color=SUBTLE,
            size=15,
        )
    )
    return svg


def complementarity(report):
    data = report["complementarity"]["groups"]
    svg = heading(
        "Where did TAQ-8 and W8 disagree?",
        "Each bar shows shares within one group. Counts at right use the same order as the colored segments.",
        483,
    )
    series = [
        ("both_correct", "Both right", TEAL),
        ("only_taq8", "TAQ-8 only", BLUE),
        ("only_w8", "W8 only", RUST),
        ("both_wrong", "Both wrong", SUBTLE),
    ]
    for i, (_, title, color) in enumerate(series):
        svg.append(label(624 + i * 111, 119, title, "middle", color, 15, 700))
    for i, (key, title) in enumerate(
        [
            ("all", "All"),
            ("Math", "Math"),
            ("Logic", "Logic"),
            ("boolean", "Boolean"),
            ("web_of_lies", "Web of Lies"),
            ("logical_deduction", "Deduction"),
        ]
    ):
        y = 150 + i * 44 + (14 if i >= 3 else 0)
        group = data[key]
        svg.append(
            label(30, y + 6, f"{title} ({group['n']})", weight=700 if i < 3 else 400)
        )
        x = 185
        for j, (category, _, color) in enumerate(series):
            count = group[category]
            width = 370 * count / group["n"]
            svg.extend(
                [
                    f'<rect x="{x:.2f}" y="{y - 11}" width="{width:.2f}" height="22" fill="{color}" stroke="white"/>',
                    label(624 + j * 111, y + 6, count, "middle", color, 17, 700),
                ]
            )
            x += width
    all_rows = data["all"]
    svg.extend(
        [
            f'<path d="M30 265h980" stroke="{GRID}"/>',
            label(
                30,
                436,
                f"A chose the correct configuration on {all_rows['a_right']} of {all_rows['disagreements']} disagreements.",
                size=18,
                weight=700,
            ),
            label(
                30,
                464,
                f"Switching to W8 could recover {all_rows['recoverable_by_w8']} misses. Switching back to TAQ-8 could recover {all_rows['harmful_w8']}.",
                color=SUBTLE,
            ),
        ]
    )
    return svg


def draw(out, report, rows):
    for name, chart in (
        ("request", scatter(report, rows, "request_k")),
        ("token", scatter(report, rows, "token_k")),
        ("complementarity", complementarity(report)),
        ("budget", budget(report)),
    ):
        write_atomic(
            out / f"g05-feasibility-{name}.svg", "\n".join([*chart, "</svg>", ""])
        )
