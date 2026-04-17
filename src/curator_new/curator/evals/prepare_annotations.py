"""
Convert a completed eval run into annotation files for the hand-annotation scorer.

For each query in runs/{run_id}/eval_results.jsonl, creates:
  runs/annotations/{query_id}_{run_id}.json

with LLM scores and enriched course display data, ready for human annotation
via scorer.py. Skips files that already exist (safe to re-run).

Usage:
    python -m curator_new.curator.evals.prepare_annotations <run_id>
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from curator_new.curator.evals.scorer import ANNOTATIONS_DIR, DIMENSIONS
from curator_new.database.courses import fetch_courses_by_ids


def _short_description(desc: str | None, max_chars: int = 220) -> str:
    if not desc:
        return ""
    trimmed = desc[:max_chars].rstrip()
    return trimmed + ("..." if len(desc) > max_chars else "")


def _toc_preview(toc: str | None, max_lines: int = 6) -> list[str]:
    if not toc:
        return []
    lines = [line.strip() for line in toc.splitlines() if line.strip()]
    return lines[:max_lines]


async def prepare(run_id: str) -> None:
    run_dir = Path("runs") / run_id
    eval_results_path = run_dir / "eval_results.jsonl"

    if not eval_results_path.exists():
        print(f"eval_results.jsonl not found in {run_dir}")
        sys.exit(1)

    eval_results = [
        json.loads(line)
        for line in eval_results_path.read_text().splitlines()
        if line.strip()
    ]

    if not eval_results:
        print("No eval results found.")
        return

    all_course_ids = list({
        cid
        for r in eval_results
        for cid in r.get("returned_course_ids", [])
    })

    courses = await fetch_courses_by_ids(all_course_ids)
    course_map = {c.course_admin_id: c for c in courses}

    ANNOTATIONS_DIR.mkdir(parents=True, exist_ok=True)

    created = 0
    skipped = 0

    for r in eval_results:
        fname = f"{r['query_id']}_{run_id}.json"
        path = ANNOTATIONS_DIR / fname

        if path.exists():
            skipped += 1
            continue

        returned_courses = []
        for cid, title in zip(
            r.get("returned_course_ids", []),
            r.get("returned_course_titles", []),
        ):
            course = course_map.get(cid)
            returned_courses.append({
                "course_admin_id": cid,
                "title": title,
                "short_description": _short_description(
                    course.course_description if course else None
                ),
                "toc_preview": _toc_preview(
                    course.course_toc if course else None
                ),
            })

        annotation_file = {
            "query_id": r["query_id"],
            "query": r["query"],
            "run_id": run_id,
            "config_id": r.get("config_id"),
            "returned_courses": returned_courses,
            "llm_scores": {
                dim: r[dim]
                for dim, _, _ in DIMENSIONS
                if dim in r
            } | {
                "coverage_gaps": r.get("coverage_gaps", []),
                "weakest_inclusion": r.get("weakest_inclusion"),
                "relevance_reasoning": r.get("relevance_reasoning"),
                "level_appropriateness_reasoning": r.get("level_appropriateness_reasoning"),
                "topical_coverage_reasoning": r.get("topical_coverage_reasoning"),
                "conciseness_reasoning": r.get("conciseness_reasoning"),
            },
        }

        path.write_text(json.dumps(annotation_file, indent=2))
        created += 1

    print(f"Created {created} annotation file(s) in {ANNOTATIONS_DIR}")
    if skipped:
        print(f"Skipped {skipped} already-existing file(s)")


def main() -> None:
    if len(sys.argv) != 2:
        print("Usage: python -m curator_new.curator.evals.prepare_annotations <run_id>")
        sys.exit(1)
    asyncio.run(prepare(sys.argv[1]))


if __name__ == "__main__":
    main()
