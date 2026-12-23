"""Summarize viewer choices made against the same rendered, randomized previews."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def tally(films: list[dict[str, Any]], ballots: list[dict[str, Any]]) -> dict[str, Any]:
    by_id = {film["id"]: film for film in films}
    stats: dict[str, dict[str, Any]] = {
        key: dict(
            votes=dict.fromkeys(film["edits"], 0), ties=0, selected=film["choice"]["selected"]
        )
        for key, film in by_id.items()
    }
    decisions = agreements = ties = 0
    for ballot in ballots:
        if not isinstance(ballot, dict) or not ballot:
            raise ValueError("盲选记录为空或格式不符。")
        for key, row in ballot.items():
            if key not in by_id or not isinstance(row, dict):
                raise ValueError("盲选记录中有未知影片。")
            film = by_id[key]
            if len(film["edits"]) < 2:
                raise ValueError(f"{key} 至少要有两版不同的剪辑才能投票。")
            order = row.get("order")
            if (
                not film.get("ballot_id")
                or row.get("ballot_id") != film["ballot_id"]
                or not isinstance(order, list)
                or not all(isinstance(k, str) for k in order)
                or sorted(order) != sorted(film["edits"])
                or "choice" not in row
                or "letter" not in row
            ):
                raise ValueError(f"{key} 的候选或回放批次不匹配。")
            pick = row["choice"]
            if pick is None and row["letter"] is None:
                stats[key]["ties"] += 1
                ties += 1
            elif pick in order and row["letter"] == chr(65 + order.index(pick)):
                stats[key]["votes"][pick] += 1
                decisions += 1
                agreements += int(pick == stats[key]["selected"])
            else:
                raise ValueError(f"{key} 的投票字母与实际方案不符。")
    return dict(
        files=len(ballots), decisions=decisions, agreements=agreements, ties=ties, films=stats
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("votes", nargs="+", type=Path)
    parser.add_argument(
        "--fit", type=Path, help="Save bounded preference weights from valid decisions."
    )
    args = parser.parse_args()
    if len({p.resolve() for p in args.votes}) != len(args.votes):
        parser.error("Duplicate ballot path")
    try:
        films = json.loads(args.results.read_bytes())
        result = tally(films, [json.loads(p.read_bytes()) for p in args.votes])
        if args.fit:
            from videostudio.reel_preferences import fit

            model = fit(films, result["films"])
            with args.fit.open("x") as f:
                f.write(model.model_dump_json(indent=2))
            result["profile"] = model.model_dump()
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
