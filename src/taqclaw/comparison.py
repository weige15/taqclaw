"""Paired percentile bootstrap. Sample whole sources within each task."""

from collections import defaultdict
from random import Random
from statistics import mean, quantiles

from .questions import Question, validate
from .scoring import Results

BOOTSTRAP_SEED = 20270102
DRAWS = 10000


def _difference(groups: list[tuple[int, int]]) -> float:
    delta, size = zip(*groups)
    return 100 * sum(delta) / sum(size)


def _interval(point: float, samples: list[float]) -> dict:
    cuts = quantiles(samples, n=40, method="inclusive")
    return {"delta_pp": point, "ci95_pp": [cuts[0], cuts[-1]], "lower95_pp": cuts[1]}


def compare(questions: list[Question], candidate: Results, reference: Results) -> dict:
    validate(questions)
    ids = {q.id for q in questions}
    if candidate.outcomes.keys() != ids or reference.outcomes.keys() != ids:
        raise ValueError("系統評測清單不一致")
    if len({q.split for q in questions}) != 1:
        raise ValueError("請指定單一非空切分")

    groups = defaultdict(lambda: defaultdict(list))
    for q in questions:
        delta = (candidate.outcomes[q.id] == "correct") - (reference.outcomes[q.id] == "correct")
        groups[q.task][q.source].append(delta)

    rng = Random(BOOTSTRAP_SEED)
    report = {}
    draws = []
    points = []
    for task, sources in sorted(groups.items()):
        clusters = [(sum(values), len(values)) for _, values in sorted(sources.items())]
        point = _difference(clusters)
        samples = [_difference(rng.choices(clusters, k=len(clusters))) for _ in range(DRAWS)]
        report[task] = dict(
            sources=len(clusters), items=sum(n for _, n in clusters), **_interval(point, samples)
        )
        points.append(point)
        draws.append(samples)
    report["macro"] = _interval(mean(points), [mean(row) for row in zip(*draws)])
    return report
