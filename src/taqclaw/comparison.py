"""Paired percentile bootstrap. Sample whole sources within each task."""

from collections import defaultdict
from functools import reduce
from operator import add
from random import Random
from statistics import quantiles

from .questions import Question, validate
from .scoring import Results

BOOTSTRAP_SEED = 20270102
DRAWS = 10000


def _ordered_sum(values):
    # Python 3.12 changed float sum(). Preserve the original 3.11 draw order
    # and rounding for fractional Random Router scores.
    return reduce(add, values, 0)


def _interval(point: float, samples: list[float]) -> dict:
    cuts = quantiles(samples, n=40, method="inclusive")
    return {"delta_pp": point, "ci95_pp": [cuts[0], cuts[-1]], "lower95_pp": cuts[1]}


def compare(questions: list[Question], candidate: Results, reference: Results) -> dict:
    def correct(results):
        return {key: int(value == "correct") for key, value in results.outcomes.items()}

    scores = {"candidate": correct(candidate), "reference": correct(reference)}
    return PairedBootstrap(questions, scores).compare("candidate", "reference")


class PairedBootstrap:
    """Draw once per roster and reuse paired counts across all policy contrasts."""

    def __init__(self, questions, scores):
        validate(questions)
        ids = {q.id for q in questions}
        if any(values.keys() != ids for values in scores.values()):
            raise ValueError("系統評測清單不一致")
        if len({q.split for q in questions}) != 1:
            raise ValueError("請指定單一非空切分")

        groups = defaultdict(lambda: defaultdict(list))
        for q in questions:
            groups[q.task][q.source].append(q.id)

        self.tasks = {}
        rng = Random(BOOTSTRAP_SEED)
        for task, sources in sorted(groups.items()):
            clusters = [keys for _, keys in sorted(sources.items())]
            n = len(clusters)
            # First row is the observed sample. Each following row is one draw.
            indices = range(n)
            draws = [indices] + [rng.choices(indices, k=n) for _ in range(DRAWS)]

            def totals(values, draws=draws):
                return [_ordered_sum(map(values.__getitem__, draw)) for draw in draws]

            sizes = totals(list(map(len, clusters)))
            counts = {}
            cache = {}
            for name, values in scores.items():
                correct = tuple(
                    _ordered_sum(values[k] for k in keys) for keys in clusters
                )
                if correct not in cache:
                    cache[correct] = totals(correct)
                counts[name] = cache[correct]
            self.tasks[task] = (n, sizes, counts)

    def compare(self, candidate, reference):
        report = {}
        draws = []
        for task, (n, sizes, counts) in self.tasks.items():
            deltas = [
                100 * (a - b) / size
                for a, b, size in zip(
                    counts[candidate], counts[reference], sizes, strict=True
                )
            ]
            report[task] = {
                "sources": n,
                "items": sizes[0],
                **_interval(deltas[0], deltas[1:]),
            }
            draws.append(deltas)
        macro = [sum(row) / len(row) for row in zip(*draws, strict=True)]
        report["macro"] = _interval(macro[0], macro[1:])
        return report
