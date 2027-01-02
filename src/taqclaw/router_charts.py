"""Aggregate-only SVGs for the four-task replay."""

from collections import defaultdict
from math import ceil, floor

from .budget_charts import GRID, INK, SUBTLE, canvas, label, percent
from .verification import write_atomic

TEAL = "#007566"
RUST = "#a74417"
MODES = {"content": "Content only", "full": "Full prompt"}


def heading(title, subtitle, height):
    return [
        *canvas(title, height),
        label(30, 41, title, size=24, weight=700),
        label(30, 72, subtitle, color=SUBTLE),
    ]


def confusion(report):
    svg = heading(
        "Which tasks did QuantClaw confuse?",
        "Rows show actual tasks. Columns show predictions. Orange cells are errors. A dash in the last column means fallback.",
        420,
    )
    for x, (mode, title) in zip((30, 540), MODES.items(), strict=True):
        data = report["routers"][mode]
        svg.append(
            label(
                x,
                119,
                f"{title}   /   {percent(data['accuracy'])} correct",
                size=19,
                weight=700,
            )
        )
        for j, key in enumerate(("Math", "Bool", "Lies", "Ded.", "–")):
            svg.append(label(x + 163 + j * 68, 158, key, "middle", SUBTLE))
        for i, (key, row) in enumerate(
            zip(
                ("Math", "Boolean", "Web of lies", "Deduction"),
                data["confusion"],
                strict=True,
            )
        ):
            y = 194 + i * 48
            svg.append(label(x, y, key))
            for j, count in enumerate(row):
                cx = x + 163 + j * 68
                color = GRID if not count else TEAL if i == j else RUST
                svg.append(
                    f'<rect x="{cx - 32}" y="{y - 27}" width="64" height="43" rx="4" fill="{color}"/>'
                )
                svg.append(
                    label(cx, y, count, "middle", "white" if count else SUBTLE, 17, 700)
                )
    svg.append(
        label(
            30,
            392,
            "Precision policy     Math + Deduction → TAQ-8      /      Boolean + Web of lies → W8",
            color=SUBTLE,
        )
    )
    return svg


def accuracy(report):
    results = report["policies"]
    svg = heading(
        "Answer accuracy vs request-weighted K",
        "Math and Logic carry equal weight. Overlapping points share a marker. FP16 has no K.",
        540,
    )
    groups = defaultdict(list)
    aliases = {
        "content": "Content",
        "full": "Full",
        "format": "Format",
        "oracle": "Oracle",
        "24/8": "Oracle 24/8",
    }
    for name, r in results.items():
        if r["request_k"] is not None:
            groups[round(r["request_k"], 6), round(100 * r["macro"], 6)].append(
                aliases.get(name, name)
            )
    fp = 100 * results["FP16"]["macro"]
    values = [y for x, y in groups] + [fp]
    lo, hi = floor(min(values)) - 1, ceil(max(values)) + 1

    def px(k):
        return 85 + 16 * k

    def py(v):
        return 450 - 326 * (v - lo) / (hi - lo)

    for y in range(lo, hi + 1, max(1, ceil((hi - lo) / 6))):
        svg.extend(
            [
                label(69, py(y) + 5, f"{y}%", "end", SUBTLE),
                f'<path d="M85 {py(y)}H610" stroke="{GRID}"/>',
            ]
        )
    for k in (0, 8, 16, 24, 32):
        svg.append(label(px(k), 481, k, "middle", SUBTLE))
    svg.extend(
        [
            label(342, 516, "Mean W8 blocks per request", "middle"),
            f'<path d="M{px(16)} 102V450" stroke="{SUBTLE}" stroke-dasharray="4 4"/>',
            f'<path d="M85 {py(fp)}H610" stroke="{RUST}" stroke-dasharray="7 4"/>',
            label(90, py(fp) - 8, f"FP16  {fp:.2f}%", color=RUST, size=14),
            label(658, 110, "Policy", weight=700),
            label(910, 110, "K", "end", weight=700),
            label(1010, 110, "Macro", "end", weight=700),
        ]
    )
    for i, ((x, y), names) in enumerate(
        sorted(groups.items(), key=lambda pair: -pair[0][1]), 1
    ):
        color = TEAL if "Content" in names else INK
        top = 107 + i * min(57, 370 // len(groups))
        # Deduplicate identical random controls in the legend.
        title = (
            "Matched random"
            if len(names) > 1 and all(n.startswith("random_") for n in names)
            else " · ".join(names)
        )
        for cx, cy in ((px(x), py(y)), (640, top)):
            svg.extend(
                [
                    f'<circle cx="{cx}" cy="{cy}" r="13" fill="{color}"/>',
                    label(cx, cy + 5, i, "middle", "white", 14, 700),
                ]
            )
        svg.extend(
            [
                label(660, top + 5, title, size=13),
                label(910, top + 5, f"{x:.2f}", "end", color, 15),
                label(1010, top + 5, f"{y:.2f}%", "end", color, 15, 700),
            ]
        )
    return svg


def latency(report):
    meta, summary = report["manifest"], report["freeze"]
    svg = heading(
        "CPU routing latency per prompt",
        f"BGE-M3   /   {meta['threads']} Torch threads   /   cold start {meta['cold_start_s']:.2f} s including index build   /   peak RSS {summary['peak_rss_mib']:.0f} MiB",
        378,
    )
    max_ms = max(summary["modes"][mode]["p95_ms"] for mode in MODES)
    for i, (mode, title) in enumerate(MODES.items()):
        svg.append(label(30, 158 + i * 119, title, weight=700))
        for j, key in enumerate(("p50_ms", "p95_ms")):
            value = summary["modes"][mode][key]
            w = 630 * value / max_ms
            y = 132 + i * 119 + j * 43
            color = TEAL if j == 0 else INK
            svg.extend(
                [
                    label(210, y + 6, key[:3].upper(), "end", SUBTLE),
                    f'<rect x="232" y="{y - 15}" width="{w}" height="30" rx="3" fill="{color}"/>',
                    label(246 + w, y + 6, f"{value:.1f} ms", color=color, weight=700),
                ]
            )
    svg.append(
        label(
            30,
            350,
            "284 calls per mode, alternating input order. Timing excludes Llama generation and offline scoring.",
            color=SUBTLE,
        )
    )
    return svg


def draw(out, report):
    for chart in (confusion, accuracy, latency):
        write_atomic(
            out / f"g05-quantclaw-{chart.__name__}.svg",
            "\n".join([*chart(report), "</svg>", ""]),
        )
