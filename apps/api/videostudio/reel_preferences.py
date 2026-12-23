"""Learn three bounded editorial weights from checked, blind viewer ballots."""

from __future__ import annotations

from typing import Any

import numpy as np
from camcat.domain.project import StrictModel
from pydantic import Field

CRITERIA = ("rhythm", "composition", "narrative")


class Preferences(StrictModel):
    rhythm: float = Field(ge=0.25, le=2.0)
    composition: float = Field(ge=0.25, le=2.0)
    narrative: float = Field(ge=0.25, le=2.0)
    films: int = Field(ge=1)
    decisions: int = Field(ge=1)


def fit(films: list[dict[str, Any]], choices: dict[str, Any]) -> Preferences:
    """Each film contributes at most one unit, regardless of cuts, viewers or versions."""
    from scipy.optimize import minimize

    examples = []
    mass = []
    count = decisions = 0
    for film in films:
        excluded = film.get("choice", {}).get("excluded", {})
        names = [k for k in film["edits"] if k not in excluded]
        if len(names) < 2:
            continue
        vectors = {name: np.zeros(3) for name in names}
        for m in film["matches"]:
            a, b = m["a"], m["b"]
            if a not in vectors or b not in vectors:
                continue
            for i, criterion in enumerate(CRITERIA):
                pick = m["votes"].get(criterion)
                if pick in (a, b):
                    vectors[pick][i] += 1
                    vectors[b if pick == a else a][i] -= 1
        votes = choices[film["id"]]["votes"]
        n = sum(votes[name] for name in names)
        if not n or all(np.array_equal(v, vectors[names[0]]) for v in vectors.values()):
            continue
        count += 1
        decisions += n
        for winner in names:
            if votes[winner]:
                for other in names:
                    if other != winner:
                        examples.append((vectors[winner] - vectors[other]) / (2 * (len(names) - 1)))
                        mass.append(votes[winner] / (n * (len(names) - 1)))
    if not examples:
        raise ValueError("需要在有可区分评审意见的合格方案间作出有效盲选。")
    features = np.asarray(examples)
    weights = np.asarray(mass)

    def loss(w: np.ndarray) -> float:
        # Bradley–Terry pairwise likelihood and a prior centred on equal votes.
        return float(weights @ np.logaddexp(0, -features @ w) + 0.5 * ((w - 1) ** 2).sum())

    result = minimize(loss, np.ones(3), method="L-BFGS-B", bounds=[(0.25, 2.0)] * 3)
    if not result.success:
        raise ValueError("偏好权重拟合未收敛。")
    values = [round(float(x), 6) for x in result.x]
    return Preferences(
        rhythm=values[0],
        composition=values[1],
        narrative=values[2],
        films=count,
        decisions=decisions,
    )
