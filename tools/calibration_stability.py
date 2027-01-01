"""Rebuild G05.2 aggregate metrics and figures offline from a completed run."""

import argparse
import json
from itertools import combinations
from pathlib import Path
from statistics import fmean, pstdev

from check_calibration_positions import first_token_counts

from taqclaw.calibration import BUDGETS, LAYERS, RANKING_SEEDS, compare
from taqclaw.verification import digest, file_hash, write_atomic, write_json

SCOPES = ("shared", "Math", "Logic")
SEEDS = tuple(map(str, RANKING_SEEDS))
SCORES = ("info", "stability", "combined")


def layer_stats(reports):
    ranks = [[r["ranking"].index(i) + 1 for r in reports] for i in range(LAYERS)]
    return {
        "rank_mean": list(map(fmean, ranks)),
        "rank_sd": list(map(pstdev, ranks)),
        "w8_frequency": {
            str(k): [fmean(rank <= k for rank in row) for row in ranks] for k in BUDGETS
        },
    }


def differences(a, b):
    result = compare(a["ranking"], b["ranking"])
    result["scores"] = {}
    for score in SCORES:
        delta = [abs(x - y) for x, y in zip(a[score], b[score], strict=True)]
        result["scores"][score] = {"mae": fmean(delta), "max_abs": max(delta)}
    result["layers"] = layer_stats([a, b])
    return result


def position_contrasts(group):
    """Match by scope and layer. Equal weight for each seed within a condition."""
    contrasts = {}
    for i in range(LAYERS):
        missing = [r for r in group.values() if not r["position0"][i]]
        retained = [r for r in group.values() if r["position0"][i]]
        if not missing or not retained:
            continue
        contrasts[str(i)] = {}
        for key, reports in (("missing", missing), ("retained", retained)):
            contrasts[str(i)][key] = {
                "seeds": [r["settings"]["seed"] for r in reports],
                "info": fmean(r["info"][i] for r in reports),
                "combined": fmean(r["combined"][i] for r in reports),
                "rank": fmean(r["ranking"].index(i) + 1 for r in reports),
            }
    return contrasts


def summarize_run(run):
    baseline_path = Path("docs/g05-rankings.json")
    if (
        file_hash(baseline_path)
        != "3e29943a3ac5ccef09590df1f831fbd7b5803fd239323c5b70503848da788d66"
    ):
        raise ValueError("G05.1 排名檔雜湊不符")
    baseline = json.loads(baseline_path.read_bytes())
    expected = "".join(
        f"{file_hash(run / name)}  {name}\n"
        for name in ("rank.json", "sample.json", "settings.json")
    )
    if (run / "manifest.sha256").read_text() != expected:
        raise ValueError("校正檔案與 manifest 不符")
    data = json.loads((run / "rank.json").read_bytes())
    sample = json.loads((run / "sample.json").read_bytes())
    settings = json.loads((run / "settings.json").read_bytes())
    if not (
        digest(settings) == data["settings_sha256"]
        and digest(sample) == data["sample_sha256"] == baseline["sample_sha256"]
    ):
        raise ValueError("設定或清單雜湊不符")
    data["settings"] = settings
    rankings = data["rankings"]
    data["reproduction"] = {}
    for scope in SCOPES:
        a, b = baseline["rankings"][scope], rankings[SEEDS[0]][scope]
        data["reproduction"][scope] = {
            "exact": a == b,
            "changed_fields": [key for key in a if a[key] != b[key]],
            "comparison": differences(a, b),
        }
    for group in rankings.values():
        for report in group.values():
            report["position0"] = first_token_counts(sample, report)
            del report["plans"], report["layer_index"]
    groups = {
        scope: {seed: rankings[seed][scope] for seed in SEEDS} for scope in SCOPES
    }
    data["position_contrasts"] = {
        scope: position_contrasts(group) for scope, group in groups.items()
    }
    for key, axis in [("across_seeds", groups), ("across_tasks", rankings)]:
        data[key] = {
            name: {
                "layers": layer_stats(list(group.values())),
                "pairs": {
                    f"{a}/{b}": differences(group[a], group[b])
                    for a, b in combinations(group, 2)
                },
            }
            for name, group in axis.items()
        }
    return data


def label(x, y, text, *, color="#17324a", size=14, anchor="middle"):
    return (
        f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
        f'text-anchor="{anchor}">{text}</text>'
    )


def cell(x, y, w, h, color, text, ink):
    return (
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="3" fill="{color}"/>'
        + label(x + w / 2, y + h / 2 + 5, text, color=ink)
    )


def figure(out, name, title, width, height, elements):
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" font-family="sans-serif">',
        f"<title>{title}</title>",
        '<rect width="100%" height="100%" fill="white"/>',
        label(20, 30, title, anchor="start", size=20),
        *elements,
        "</svg>",
    ]
    write_atomic(out / f"g05-{name}.svg", "\n".join(svg) + "\n")


def correlation_chart(out, rankings):
    rows = [
        (f"{scope.title()} {s[-2:]}", rankings[s][scope]["ranking"])
        for scope in SCOPES
        for s in SEEDS
    ]
    elements = []
    for i, (name, a) in enumerate(rows):
        y = 86 + i * 43
        elements.append(label(110, y + 25, name, anchor="end"))
        elements.append(label(169 + i * 90, 71, name))
        for j, (_, b) in enumerate(rows):
            rho = compare(a, b)["spearman"]
            # Linear white-to-teal scale on [0,1].
            t = max(0, rho)
            color = "#" + "".join(
                f"{round(u + (v - u) * t):02x}"
                for u, v in zip((246, 250, 252), (6, 80, 93))
            )
            elements.append(
                cell(
                    125 + j * 90,
                    y,
                    87,
                    40,
                    color,
                    f"{rho:.3f}",
                    "white" if t > 0.6 else "#112b40",
                )
            )
    figure(
        out,
        "correlations",
        "Spearman ρ   /   32 layers   ·   seed suffix 03–05",
        950,
        490,
        elements,
    )


def frequency_chart(out, groups):
    elements = []
    colors = ["#eef2f6", "#b9dfee", "#3981a4", "#123952"]
    for i in range(LAYERS):
        x = 100 + 31 * i
        elements.append(label(x + 14, 68, i))
        for j, scope in enumerate(SCOPES):
            n = round(3 * groups[scope]["layers"]["w8_frequency"]["16"][i])
            elements.append(
                cell(
                    x,
                    80 + 42 * j,
                    28,
                    39,
                    colors[n],
                    n,
                    "white" if n >= 2 else "#17324a",
                )
            )
    for j, scope in enumerate(SCOPES):
        elements.append(label(85, 104 + 42 * j, scope.title(), anchor="end"))
    figure(
        out,
        "w8-frequency",
        "K = 16   /   W8 selections out of 3 seeds   ·   layer 0–31",
        1110,
        222,
        elements,
    )


def position_chart(out, rankings):
    elements = []
    colors = ["#b73b21", "#006e72", "#5e48a2"]
    maximum = max(
        max(r["position0"]) for group in rankings.values() for r in group.values()
    )
    for i, s in enumerate(SEEDS):
        elements.append(label(680 + 103 * i, 30, s, color=colors[i]))
    for j, scope in enumerate(SCOPES):
        left = 53 + 325 * j
        elements.append(label(left + 135, 75, scope.title(), size=17))
        for h in range(7):
            y = 335 - 40 * h
            elements.append(f'<path d="M{left - 14} {y}h298" stroke="#dbe5e9"/>')
            elements.append(label(left - 21, y + 5, h, anchor="end"))
        for count in range(maximum + 1):
            elements.append(label(left + 270 * count / maximum, 360, count))
        for i, s in enumerate(SEEDS):
            r = rankings[s][scope]
            for layer, (count, h) in enumerate(zip(r["position0"], r["info"])):
                x = left + 270 * count / maximum + 7 * (i - 1)
                elements.append(
                    f'<circle cx="{x:.2f}" cy="{335 - 40 * h:.2f}" r="3.5" fill="{colors[i]}" fill-opacity=".65">'
                    f"<title>{scope} {s} · L{layer} · n={count} · H={h:.4f}</title></circle>"
                )
    elements.append(
        label(
            500,
            396,
            "Retained position 0 tokens per layer   ·   horizontal offset by seed",
        )
    )
    figure(
        out,
        "position-info",
        "Information score   /   256 samples per pool",
        1000,
        416,
        elements,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    data = summarize_run(args.run)
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "g05-stability.json", data)
    correlation_chart(args.out, data["rankings"])
    frequency_chart(args.out, data["across_seeds"])
    position_chart(args.out, data["rankings"])


if __name__ == "__main__":
    main()
