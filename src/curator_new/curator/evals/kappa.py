"""
Compute per-dimension Cohen's Kappa between human and LLM judge annotations.

Reads all annotated files from runs/annotations/ (files with both llm_scores
and human_annotation populated, and human_annotation.unannotatable != True),
computes Cohen's Kappa per rubric dimension, and prints a summary table.

Usage:
    python -m curator_new.curator.evals.kappa
    python -m curator_new.curator.evals.kappa --run <run_id>
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from curator_new.curator.evals.scorer import ANNOTATIONS_DIR, DIMENSIONS


def cohen_kappa(rater1: list[int], rater2: list[int]) -> float:
    """
    Compute Cohen's Kappa for two paired rating sequences.
    Ratings must be non-empty and the same length.
    Returns 1.0 if all ratings are identical with no variability.
    """
    if not rater1 or len(rater1) != len(rater2):
        raise ValueError("rater1 and rater2 must be non-empty and same length")

    n = len(rater1)
    categories = sorted(set(rater1) | set(rater2))

    p_o = sum(a == b for a, b in zip(rater1, rater2)) / n

    p_e = sum(
        (rater1.count(c) / n) * (rater2.count(c) / n)
        for c in categories
    )

    if p_e >= 1.0:
        return 1.0

    return (p_o - p_e) / (1 - p_e)


def _interpret(k: float) -> str:
    if k >= 0.81:
        return "Almost perfect"
    if k >= 0.61:
        return "Substantial"
    if k >= 0.41:
        return "Moderate"
    if k >= 0.21:
        return "Fair"
    return "Poor / Slight"


def load_annotated(run_filter: str | None) -> list[dict]:
    if not ANNOTATIONS_DIR.exists():
        return []
    results = []
    for path in sorted(ANNOTATIONS_DIR.glob("*.json")):
        data = json.loads(path.read_text())
        if not data.get("llm_scores") or not data.get("human_annotation"):
            continue
        if data["human_annotation"].get("unannotatable"):
            continue
        if run_filter and data.get("run_id") != run_filter:
            continue
        results.append(data)
    return results


def compute(annotated: list[dict]) -> dict[str, dict]:
    """
    Returns per-dimension stats:
      {dim: {"kappa": float, "agree_pct": float, "n": int, "human": [...], "llm": [...]}}
    """
    human_scores: dict[str, list[int]] = defaultdict(list)
    llm_scores: dict[str, list[int]] = defaultdict(list)

    for data in annotated:
        human = data["human_annotation"]
        llm = data["llm_scores"]
        for dim, _, _ in DIMENSIONS:
            h = human.get(dim)
            ll = llm.get(dim)
            if h is not None and ll is not None:
                human_scores[dim].append(int(h))
                llm_scores[dim].append(int(ll))

    result = {}
    for dim, _, _ in DIMENSIONS:
        hs = human_scores[dim]
        ls = llm_scores[dim]
        if not hs:
            continue
        k = cohen_kappa(hs, ls)
        agree_pct = sum(h == l for h, l in zip(hs, ls)) / len(hs)
        result[dim] = {
            "kappa": k,
            "agree_pct": agree_pct,
            "n": len(hs),
            "human_mean": sum(hs) / len(hs),
            "llm_mean": sum(ls) / len(ls),
        }
    return result


def print_table(stats: dict[str, dict], n: int, run_filter: str | None) -> None:
    header = f"Per-dimension kappa  (N={n} annotated examples)"
    if run_filter:
        header += f"  run={run_filter}"
    print()
    print(header)
    print()

    col_dim   = 32
    col_k     = 7
    col_agree = 8
    col_hmean = 8
    col_lmean = 8

    print(
        f"  {'Dimension':<{col_dim}} "
        f"{'kappa':>{col_k}} "
        f"{'agree%':>{col_agree}} "
        f"{'h_mean':>{col_hmean}} "
        f"{'llm_mean':>{col_lmean}}  "
        f"Interpretation"
    )
    sep = "  " + "─" * (col_dim + col_k + col_agree + col_hmean + col_lmean + 12)
    print(sep)

    for dim, label, _ in DIMENSIONS:
        s = stats.get(dim)
        if s is None:
            print(f"  {label:<{col_dim}} {'—':>{col_k}}  (no data)")
            continue
        print(
            f"  {label:<{col_dim}} "
            f"{s['kappa']:>{col_k}.3f} "
            f"{s['agree_pct']*100:>{col_agree}.1f}% "
            f"{s['human_mean']:>{col_hmean}.2f} "
            f"{s['llm_mean']:>{col_lmean}.2f}  "
            f"{_interpret(s['kappa'])}"
        )

    print()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Per-dimension Cohen's Kappa: human vs LLM judge"
    )
    parser.add_argument("--run", help="Filter to a specific run_id", default=None)
    args = parser.parse_args()

    annotated = load_annotated(args.run)

    if not annotated:
        print("No annotated files found (need both llm_scores and human_annotation).")
        return

    stats = compute(annotated)
    print_table(stats, n=len(annotated), run_filter=args.run)


if __name__ == "__main__":
    main()
