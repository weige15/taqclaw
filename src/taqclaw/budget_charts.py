"""Self-contained, deterministic SVG views of the offline budget report."""

from .budget import BUDGETS, name_for
from .verification import write_atomic

INK = "#142e47"
SUBTLE = "#486075"
GRID = "#dbe4ea"
COLORS = {"Math": "#a74417", "Logic": "#007566"}


def canvas(title, height):
    return [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 {height}" '
            f'font-family="DejaVu Sans, sans-serif" font-size="16" fill="{INK}" role="img">'
        ),
        f"<title>{title}</title>",
        '<rect width="100%" height="100%" fill="white"/>',
    ]


def label(x, y, value, anchor="start", color=INK, size=16, weight=400):
    return (
        f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-weight="{weight}" '
        f'fill="{color}" font-size="{size}">{value}</text>'
    )


def percent(value):
    return f"{value * 100:.2f}".rstrip("0").rstrip(".") + "%"


def curves(results, *, lower_percent=0):
    def position(value):
        lower = lower_percent / 100
        return 329 - 224 * ((value - lower) / (1 - lower))

    svg = canvas("Task accuracy by number of W8 layers, with FP16 references", 415)
    for offset, (task, color) in enumerate(COLORS.items()):
        start = 100 + offset * 520
        fp = results["FP16"]["tasks"][task]
        ref = fp["accuracy"]
        svg.extend(
            [
                label(start - 70, 38, task, color=color, size=23, weight=700),
                label(start - 70, 65, f"{fp['n']} questions", color=SUBTLE),
                f'<path d="M{start + 225} 33h36" stroke="{SUBTLE}" stroke-width="2" stroke-dasharray="6 4"/>',
                label(start + 270, 38, f"FP16  {percent(ref)}", color=SUBTLE),
            ]
        )
        for i in range(5):
            y = 329 - i * 56
            svg.append(f'<path d="M{start - 25} {y}h415" stroke="{GRID}"/>')
            tick = lower_percent + (100 - lower_percent) * i / 4
            svg.append(label(start - 40, y + 5, f"{tick:g}%", "end", SUBTLE, 14))
        svg.append(
            f'<path d="M{start - 25} {position(ref)}h415" stroke="{SUBTLE}" stroke-width="2" stroke-dasharray="6 4"/>'
        )
        points = []
        labels = []
        values = [results[name_for(k)]["tasks"][task]["accuracy"] for k in BUDGETS]
        for i, k in enumerate(BUDGETS):
            x = start + 94 * i
            accuracy = values[i]
            above = (
                max(values[max(i - 1, 0) : i + 2]) - accuracy < 0.15 or accuracy < 0.15
            )
            y = position(accuracy)
            points.append(f"{x},{y}")
            label_y = y - 16 if above else y + 27
            labels.extend(
                [
                    f'<circle cx="{x}" cy="{y}" r="6" fill="{color}" stroke="white" stroke-width="2"/>',
                    f'<rect x="{x - 32}" y="{label_y - 15}" width="64" height="20" fill="white" rx="4"/>',
                    label(x, label_y, percent(accuracy), "middle", color, 15, 700),
                    label(x, 356, k, "middle"),
                ]
            )
        svg.append(
            f'<polyline points="{" ".join(points)}" stroke="{color}" fill="none" stroke-width="3" stroke-linejoin="round"/>'
        )
        svg.extend(labels)
        svg.append(label(start + 188, 392, "K  /  W8 layers", "middle", SUBTLE))
    return "\n".join([*svg, "</svg>", ""])


def allocation(pairs):
    svg = canvas("Oracle macro accuracy at equal task-weighted K of 16", 420)
    svg.extend(
        [
            label(26, 39, "Oracle  /  Mean K = 16", size=22, weight=700),
            label(26, 82, "Math K / Logic K", color=SUBTLE),
            label(844, 82, "Macro", "end", SUBTLE),
            label(1009, 82, "vs fixed (pp)", "end", SUBTLE),
        ]
    )
    for x, (task, color) in zip((530, 736), COLORS.items(), strict=True):
        svg.append(f'<rect x="{x}" y="24" width="16" height="16" fill="{color}"/>')
        svg.append(label(x + 24, 38, task + " accuracy"))
    for i in range(5):
        svg.append(label(200 + 137 * i, 82, f"{25 * i}%", "middle", SUBTLE, 14))
    for i, pair in enumerate(pairs):
        y = 122 + i * 55
        fixed = pair["role"] == "baseline"
        if fixed:
            svg.append(
                f'<rect x="12" y="{y - 25}" width="1016" height="50" rx="7" fill="#e8f0fb"/>'
            )
        svg.append(
            label(28, y + 6, f"{pair['k']['Math']} / {pair['k']['Logic']}", weight=700)
        )
        if fixed:
            svg.append(label(113, y + 6, "fixed", color=SUBTLE))
        svg.append(
            f'<rect x="200" y="{y - 16}" width="548" height="32" fill="#edf1f4"/>'
        )
        x = 200
        for task, color in COLORS.items():
            acc = pair["accuracy"][task]
            width = 274 * acc
            svg.append(
                f'<rect x="{x}" y="{y - 16}" width="{width}" height="32" fill="{color}"/>'
            )
            if width >= 70:
                svg.append(
                    label(
                        x + width / 2, y + 5, percent(acc), "middle", "white", 15, 700
                    )
                )
            x += width
        svg.append(label(844, y + 6, percent(pair["macro"]), "end", weight=700))
        svg.append(
            label(
                1009,
                y + 6,
                "—" if fixed else f"{pair['delta_vs_fixed'] * 100:+.2f}",
                "end",
            )
        )
    svg.append(
        label(
            26,
            396,
            "Each task contributes half its accuracy to the bar. Labels show task accuracy.",
            color=SUBTLE,
            size=15,
        )
    )
    return "\n".join([*svg, "</svg>", ""])


def draw(out, report):
    write_atomic(out / "g05-budget-accuracy.svg", curves(report["configurations"]))
    write_atomic(out / "g05-budget-oracle.svg", allocation(report["oracle"]))
