"""Deterministic SVGs for the full development comparison."""

from math import ceil, floor

from .allocation import E1B, EXTREMES, RANDOM
from .budget_charts import COLORS, GRID, INK, SUBTLE, canvas, curves, label, percent
from .verification import write_atomic


def scale(low, high, start, width):
    step = max(1, ceil((high - low) / 5))
    left = step * floor(low / step)
    right = step * ceil(high / step)
    return range(left, right + 1, step), lambda v: round(
        start + width * (v - left) / (right - left), 2
    )


def oracle(results):
    names = (*E1B, RANDOM, *EXTREMES)
    svg = canvas("Oracle allocation compared with the label-free 50/50 mixture", 480)
    svg.extend(
        [
            label(
                28,
                40,
                "Task allocation  /  284 development questions",
                size=23,
                weight=700,
            ),
            label(
                28,
                70,
                "K in Math / Logic order. Diamonds show macro accuracy. Dashed line shows the random expectation.",
                color=SUBTLE,
            ),
            label(28, 116, "Policy", weight=700),
            label(685, 116, "Macro", "end", weight=700),
            label(790, 116, "Math", "end", COLORS["Math"], weight=700),
            label(897, 116, "Logic", "end", COLORS["Logic"], weight=700),
            label(1010, 116, "Token K", "end", weight=700),
        ]
    )
    values = [results[name]["macro"] * 100 for name in names]
    ticks, x = scale(min(values) - 1, max(values) + 1, 200, 369)
    for tick in ticks:
        pos = x(tick)
        svg.append(label(pos, 116, f"{tick}%", "middle", SUBTLE, 14))
        svg.append(f'<path d="M{pos} 128V423" stroke="{GRID}"/>')
    svg.append(
        f'<path d="M{x(values[3])} 128V423" stroke="{SUBTLE}" stroke-dasharray="5 4" stroke-width="2"/>'
    )
    for i, name in enumerate(names):
        result = results[name]
        pos = x(values[i])
        y = 150 + i * 50
        color = (
            SUBTLE
            if name in EXTREMES
            else INK
            if name in (RANDOM, "16/16")
            else "#5444ad"
        )
        svg.extend(
            [
                label(28, y + 5, name, color=color, weight=700),
                f'<path d="M{pos} {y - 9}l9 9 -9 9 -9 -9Z" fill="{color}"/>',
                label(685, y + 5, percent(result["macro"]), "end", color, weight=700),
                label(1010, y + 5, f"{result['overall']['token_k']:.2f}", "end"),
            ]
        )
        for column, task in zip((790, 897), COLORS, strict=True):
            svg.append(
                label(
                    column,
                    y + 5,
                    percent(result["tasks"][task]["accuracy"]),
                    "end",
                    COLORS[task],
                )
            )
    svg.append(
        label(
            28,
            458,
            "16/16 = fixed TAQ-16. The last two rows are diagnostics. Token K weights input and generated tokens.",
            color=SUBTLE,
        )
    )
    return "\n".join([*svg, "</svg>", ""])


def contrasts(results):
    rows = [(name, ref) for ref in ("TAQ-16", "TAQ-8", RANDOM) for name in E1B]
    stats = [results[name]["vs"][ref]["macro"] for name, ref in rows]
    ticks, x = scale(
        min(s["ci95_pp"][0] for s in stats) - 0.25,
        max(s["ci95_pp"][1] for s in stats) + 0.25,
        318,
        411,
    )
    svg = canvas("Paired macro accuracy differences with two-sided 95% intervals", 610)
    svg.extend(
        [
            label(
                26, 39, "Macro difference  /  percentage points", size=23, weight=700
            ),
            label(
                26,
                69,
                "Candidate minus reference on 284 questions. Whole sources resampled within tasks, 10,000 draws.",
                color=SUBTLE,
            ),
            label(26, 116, "Reference", weight=700),
            label(193, 116, "Candidate", weight=700),
            label(1010, 116, "Difference   [95% CI]", "end", weight=700),
        ]
    )
    for tick in ticks:
        pos = x(tick)
        svg.append(label(pos, 116, tick, "middle", SUBTLE, 14))
        color = INK if tick == 0 else GRID
        svg.append(f'<path d="M{pos} 130V552" stroke="{color}"/>')
    for i, ((name, ref), stat) in enumerate(zip(rows, stats, strict=True)):
        y = 153 + i * 46 + (i // 3) * 12
        if i % 3 == 0:
            svg.append(label(26, y + 5, ref, weight=700))
            if i:
                svg.append(f'<path d="M24 {y - 29}h990" stroke="{GRID}"/>')
        delta = stat["delta_pp"]
        lo, hi = stat["ci95_pp"]
        color = INK if name == "16/16" else "#5444ad"
        svg.extend(
            [
                label(193, y + 5, name, color=color, weight=700),
                f'<path d="M{x(lo)} {y}H{x(hi)} M{x(lo)} {y - 6}v12 M{x(hi)} {y - 6}v12" stroke="{color}" stroke-width="2.5"/>',
                f'<circle cx="{x(delta)}" cy="{y}" r="6" fill="{color}"/>',
                label(
                    1010, y + 5, f"{delta:+.2f}   [{lo:+.2f}, {hi:+.2f}]", "end", color
                ),
            ]
        )
    svg.append(
        label(
            26,
            588,
            "Positive values favor the candidate. Intervals describe development data and are unadjusted for selection.",
            color=SUBTLE,
        )
    )
    return "\n".join([*svg, "</svg>", ""])


def draw(out, results):
    lowest = min(
        t["accuracy"] for result in results.values() for t in result["tasks"].values()
    )
    lower = min(80, 20 * floor(5 * lowest))
    write_atomic(out / "g05-full-accuracy.svg", curves(results, lower_percent=lower))
    for suffix, chart in (
        ("oracle", oracle),
        ("gaps", contrasts),
    ):
        write_atomic(out / f"g05-full-{suffix}.svg", chart(results))
