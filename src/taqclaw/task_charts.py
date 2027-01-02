"""Deterministic G05.6 SVGs from the public aggregate report."""

from math import ceil, floor

from .budget_charts import GRID, INK, SUBTLE, label
from .ranking_plans import MATH
from .router_charts import RUST, TEAL, heading
from .verification import write_atomic

BLUE = "#365eab"


def layers(report):
    svg = heading(
        "Two W8 slots move, the budget stays at eight",
        "Transformer block index   /   Teal = W8    ·    Light grey = W4    ·    Orange outline = precision changed",
        267,
    )
    shared, math = (report["bit_maps"][key] for key in ("TAQ-8", MATH))
    moves = {8: [], 4: []}
    for i, (a, b) in enumerate(zip(shared, math, strict=True)):
        x = 188 + i * 26
        svg.append(
            label(
                x + 11,
                116,
                i,
                "middle",
                INK if a != b else SUBTLE,
                14,
                700 if a != b else 400,
            )
        )
        for y, bits in ((130, a), (174, b)):
            color = TEAL if bits == 8 else GRID
            svg.append(
                f'<rect x="{x}" y="{y}" width="22" height="30" rx="3" fill="{color}"/>'
            )
        if a != b:
            moves[b].append(str(i))
            svg.append(
                f'<rect x="{x - 1}" y="126" width="24" height="82" rx="4" fill="none" stroke="{RUST}" stroke-width="2"/>'
            )
    svg.extend(
        [
            label(30, 151, "Shared TAQ-8", weight=700),
            label(30, 195, MATH, weight=700),
            label(
                30, 244, "W4 → W8  " + "  ·  ".join(moves[8]), color=TEAL, weight=700
            ),
            label(
                345, 244, "W8 → W4  " + "  ·  ".join(moves[4]), color=RUST, weight=700
            ),
            label(
                1015,
                244,
                f"{sum(a == b for a, b in zip(shared, math, strict=True))} blocks unchanged",
                "end",
                SUBTLE,
            ),
        ]
    )
    return svg


def accuracy(report):
    svg = heading(
        "Accuracy and precision budget by routing policy",
        "Content uses frozen predictions. Random preserves the number of requests per configuration.",
        598,
    )
    rows = report["policies"]
    modes = ("content", "oracle", "random")
    data = [rows[f"{policy}.{mode}"] for policy in "ABC" for mode in modes]
    for start, end, field, title, color in (
        (285, 475, "macro", "Macro accuracy", TEAL),
        (604, 719, "request_k", "Request K", BLUE),
        (831, 946, "token_k", "Token K", BLUE),
    ):
        values = [r[field] for r in data]
        if field == "macro":
            values = [100 * v for v in values]
            low, high = floor(min(values)) - 1, ceil(max(values)) + 1
        else:
            low, high = 14, 16
        svg.append(label(start, 112, title, weight=700))
        for i in range(3):
            x = start + (end - start) * i / 2
            limit = i == 2 and field != "macro"
            svg.extend(
                [
                    label(
                        x,
                        138,
                        f"{low + (high - low) * i / 2:g}",
                        "middle",
                        RUST if limit else SUBTLE,
                        14,
                    ),
                    f'<path d="M{x} 147v384" stroke="{RUST if limit else GRID}" stroke-dasharray="4 3"/>',
                ]
            )
        for i, v in enumerate(values):
            y = 171 + i * 40 + (i // 3) * 10
            x = start + (end - start) * (v - low) / (high - low)
            active = i % 3 == 0
            hue = color if active else SUBTLE
            value = f"{v:.2f}" + ("%" if field == "macro" else "")
            svg.extend(
                [
                    f'<path d="M{start} {y}H{end}" stroke="{GRID}"/>',
                    f'<circle cx="{x}" cy="{y}" r="5" fill="{hue if active else "white"}" stroke="{hue}" stroke-width="2"/>',
                    label(
                        end + 12,
                        y + 5,
                        value,
                        color=hue,
                        size=15,
                        weight=700 if active else 400,
                    ),
                ]
            )
    for i, title in enumerate(("A Shared", "B Math", "C Task-specific")):
        y = 176 + i * 130
        svg.append(label(24, y, title, weight=700))
        for j, mode in enumerate(modes):
            svg.append(
                label(
                    175,
                    y + j * 40,
                    mode.title(),
                    color=INK if j == 0 else SUBTLE,
                    weight=700 if j == 0 else 400,
                )
            )
    svg.append(
        label(
            26,
            570,
            "Macro gives Math and Logic equal weight. Orange lines mark the two K limits.",
            color=SUBTLE,
        )
    )
    return svg


def paired(report):
    svg = heading(
        "Math-TAQ-8 minus Shared TAQ-8",
        "Accuracy change in percentage points   /   Dots show paired differences, lines show two-sided 95% intervals.",
        357,
    )
    pairs = report["paired"]
    extent = max(
        abs(x) for item in pairs.values() for x in item["ci95_pp"] + [item["delta_pp"]]
    )
    bound = max(5, ceil(extent / 5) * 5)
    for i in range(-2, 3):
        x = 475 + 133 * i
        color = SUBTLE if i == 0 else GRID
        svg.extend(
            [
                f'<path d="M{x} 127v156" stroke="{color}" stroke-width="2"/>',
                label(x, 111, f"{bound * i / 2:g}", "middle", SUBTLE, 14),
            ]
        )
    for i, (key, title) in enumerate(
        (("math", "Math"), ("logical_deduction", "Deduction"))
    ):
        data = pairs[key]
        y = 164 + i * 91
        low, high = data["ci95_pp"]
        delta = data["delta_pp"]
        left, right, point = (475 + 266 * v / bound for v in (low, high, delta))
        color = [TEAL, BLUE][i]
        svg.extend(
            [
                label(30, y - 3, title, size=18, weight=700),
                label(30, y + 20, f"{data['items']} items", color=SUBTLE, size=15),
                f'<path d="M{left} {y}H{right} M{left} {y - 7}v14 M{right} {y - 7}v14" stroke="{color}" stroke-width="3"/>',
                f'<circle cx="{point}" cy="{y}" r="7" fill="{color}"/>',
                label(
                    780,
                    y - 2,
                    f"{delta:+.2f}   [{low:+.2f}, {high:+.2f}]",
                    color=color,
                    weight=700,
                ),
                label(
                    780,
                    y + 22,
                    f"{data['gained']} gained   /   {data['lost']} lost",
                    color=SUBTLE,
                ),
            ]
        )
    svg.append(
        label(
            30,
            331,
            "Positive values favor Math-TAQ-8. Paired bootstrap over sources, 10,000 draws.",
            color=SUBTLE,
        )
    )
    return svg


def draw(out, report):
    for chart in (layers, accuracy, paired):
        write_atomic(
            out / f"g05-task-{chart.__name__}.svg",
            "\n".join([*chart(report), "</svg>", ""]),
        )
