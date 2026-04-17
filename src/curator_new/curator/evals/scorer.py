"""
Curator hand-annotation scorer.

Scans runs/annotations/ for eval results with LLM judge scores but no human
annotation, works through them sequentially, and saves results back to each file.

Scores blind: human annotates first, LLM scores revealed after submission.
Each annotation is saved immediately — quitting mid-session loses nothing.

Usage:
    python -m curator_new.curator.evals.scorer           # work through the queue
    python -m curator_new.curator.evals.scorer --status  # show queue state and exit
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from curator_new.curator.evals.models import CuratorEvalResult


ANNOTATIONS_DIR = Path(__file__).parent.parent.parent.parent.parent / "runs" / "annotations"
WIDTH = 80

TIERS = [
    ("c", "calibration_anchor", "clear-cut case, correct answer is obvious"),
    ("g", "gold_question",      "edge case, interesting or debatable"),
    ("a", "genuine_ambiguity",  "no confident ground truth — excluded from precision@k"),
]
TIER_MAP = {abbr: name for abbr, name, _ in TIERS}

DIMENSIONS = [
    ("relevance_score",              "RELEVANCE",            "Are the returned courses on-topic for this training need?"),
    ("level_appropriateness_score",  "LEVEL APPROPRIATENESS","Does the set cover the right level range (foundational → advanced)?"),
    ("topical_coverage_score",       "TOPICAL COVERAGE",     "Does the set cover the key sub-topics a good curriculum would include?"),
    ("conciseness_score",            "CONCISENESS",          "Is the set free of redundant or off-topic courses?"),
]

# Read prompts from terminal even if stdout is redirected.
try:
    _tty = open("/dev/tty", "r+")
except OSError:
    _tty = sys.stdin


def _input(prompt: str = "") -> str:
    print(prompt, end="", flush=True)
    line = _tty.readline()
    if not line:
        raise EOFError
    return line.rstrip("\n")


def hr(char: str = "─") -> None:
    print(char * WIDTH)


# ── queue helpers ───────────────────────────────────────────────────────────────

def load_queue() -> list[tuple[Path, dict]]:
    """
    Return annotation files that have LLM scores but no human annotation yet,
    sorted by query_id.
    """
    if not ANNOTATIONS_DIR.exists():
        return []
    pending = []
    for path in sorted(ANNOTATIONS_DIR.glob("*.json")):
        data = json.loads(path.read_text())
        if data.get("llm_scores") and not data.get("human_annotation"):
            pending.append((path, data))
    return pending


def load_all() -> list[tuple[Path, dict]]:
    """All annotation files regardless of state, for status display."""
    if not ANNOTATIONS_DIR.exists():
        return []
    return [
        (path, json.loads(path.read_text()))
        for path in sorted(ANNOTATIONS_DIR.glob("*.json"))
    ]


def save_annotation(path: Path, data: dict, annotation: dict) -> None:
    """
    Write human annotation into the file alongside the existing LLM scores.
    Computes llm_agreement per dimension at save time.
    """
    llm = data.get("llm_scores", {})
    annotation["llm_agreement"] = {
        dim: (annotation.get(dim) == llm.get(dim))
        for dim, _, _ in DIMENSIONS
        if not annotation.get("unannotatable")
    }
    data["human_annotation"] = annotation
    path.write_text(json.dumps(data, indent=2))


# ── display helpers ─────────────────────────────────────────────────────────────

def display_result(data: dict, position: str) -> None:
    """Show the query and returned courses. Does NOT show LLM scores."""
    hr("═")
    print(f"  {position}  │  query_id: {data.get('query_id', '?')}")
    hr("═")
    print()
    print(f"  QUERY: {data.get('query', '')}")
    print()

    courses = data.get("returned_courses", [])
    if courses:
        hr()
        print("  RETURNED COURSES")
        hr()
        for i, course in enumerate(courses, 1):
            print(f"\n  {i}. {course.get('title', '?')}")
            desc = course.get("short_description", "")
            if desc:
                print(f"     {desc}")
            toc_preview = course.get("toc_preview", [])
            for section in toc_preview:
                print(f"       — {section}")
    print()


def reveal_llm_scores(data: dict) -> None:
    """Show LLM judge scores after human annotation is submitted."""
    llm = data.get("llm_scores", {})
    if not llm:
        return
    hr()
    print("  LLM JUDGE SCORES")
    hr()
    for dim, label, _ in DIMENSIONS:
        print(f"  {label:<28} {llm.get(dim, '?')}/5")
    gaps = llm.get("coverage_gaps", [])
    if gaps:
        print(f"\n  COVERAGE GAPS: {', '.join(gaps)}")
    weak = llm.get("weakest_inclusion")
    if weak:
        print(f"  WEAKEST INCLUSION: {weak}")
    print()


def show_agreement(annotation: dict, llm_scores: dict) -> None:
    """Print side-by-side comparison for dimensions that disagreed."""
    disagreements = [
        dim for dim, _, _ in DIMENSIONS
        if annotation.get(dim) is not None
        and llm_scores.get(dim) is not None
        and annotation.get(dim) != llm_scores.get(dim)
    ]
    if not disagreements:
        print("  Full agreement with LLM judge on all dimensions.")
        return
    print("  DISAGREEMENTS:")
    for dim in disagreements:
        human = annotation.get(dim, "?")
        llm = llm_scores.get(dim, "?")
        print(f"    {dim}: human={human}  llm={llm}")


# ── annotation UI ───────────────────────────────────────────────────────────────

def ask_score(label: str, description: str) -> int:
    print(f"\n{label}")
    print(f"  {description}")
    print("  Score 1–5  (1=poor  3=adequate  5=excellent)")
    while True:
        raw = _input("> ").strip()
        try:
            val = int(raw)
            if 1 <= val <= 5:
                return val
        except ValueError:
            pass
        print("  enter a number 1–5")


def ask_tier() -> str:
    print("\nTIER")
    for abbr, name, description in TIERS:
        print(f"  [{abbr}]  {name}")
        print(f"       {description}")
    while True:
        raw = _input("> ").strip().lower()
        if raw in TIER_MAP:
            return TIER_MAP[raw]
        print(f"  enter one of: {', '.join(TIER_MAP)}")


def annotate_result(data: dict, position: str) -> dict | None:
    """
    Run the annotation flow for one eval result.
    Returns the annotation dict, or None if the user wants to quit.
    """
    display_result(data, position)

    while True:
        raw = _input("[u] Unannotatable  [enter] Score  [q] Quit\n> ").strip().lower()
        if raw == "q":
            return None
        break

    if raw == "u":
        return {
            "unannotatable": True,
            "annotated_at": datetime.now(timezone.utc).isoformat(),
        }

    # Score each dimension independently, blind to LLM scores
    scores = {}
    for dim, label, description in DIMENSIONS:
        scores[dim] = ask_score(label, description)

    # Coverage gaps
    print("\nCOVERAGE GAPS  (comma-separated sub-topics missing from this result, or enter to skip)")
    raw_gaps = _input("> ").strip()
    gaps = [g.strip() for g in raw_gaps.split(",") if g.strip()] if raw_gaps else []

    # Weakest inclusion
    print("\nWEAKEST INCLUSION  (title of the least justified course, or enter to skip)")
    weakest = _input("> ").strip() or None

    # Tier
    tier = ask_tier()

    # Optional comment
    print("\nCOMMENT  (optional — press enter to skip)")
    comment = _input("> ").strip() or None

    # Reveal LLM scores and show agreement
    print()
    hr("═")
    reveal_llm_scores(data)

    annotation = {
        "unannotatable": False,
        **scores,
        "coverage_gaps": gaps,
        "weakest_inclusion": weakest,
        "tier": tier,
        "comment": comment,
        "annotated_at": datetime.now(timezone.utc).isoformat(),
    }

    show_agreement(annotation, data.get("llm_scores", {}))
    hr("═")
    print()

    return annotation


# ── status display ──────────────────────────────────────────────────────────────

def show_status() -> None:
    all_items = load_all()
    if not all_items:
        print(f"No annotation files found in {ANNOTATIONS_DIR}")
        return

    annotated = [(p, d) for p, d in all_items if d.get("human_annotation")]
    pending   = [(p, d) for p, d in all_items if d.get("llm_scores") and not d.get("human_annotation")]
    not_ready = [(p, d) for p, d in all_items if not d.get("llm_scores")]

    print(f"\nAnnotation queue: {len(all_items)} total")
    print(f"  {len(annotated):>3}  annotated")
    print(f"  {len(pending):>3}  pending  (LLM scored, awaiting human)")
    print(f"  {len(not_ready):>3}  not ready  (no LLM scores yet)")

    if annotated:
        print("\nAnnotated:")
        for _, d in annotated:
            a = d["human_annotation"]
            if a.get("unannotatable"):
                print(f"  {d['query_id']:<20} UNANNOTATABLE")
            else:
                total = sum(a.get(dim, 0) for dim, _, _ in DIMENSIONS)
                tier = a.get("tier", "?")
                agreements = a.get("llm_agreement", {})
                n_agree = sum(1 for v in agreements.values() if v)
                print(f"  {d['query_id']:<20} score={total}  tier={tier}  agree={n_agree}/{len(DIMENSIONS)}")

    if pending:
        print("\nPending:")
        for _, d in pending:
            print(f"  {d['query_id']:<20} {d.get('query', '')[:50]}")


# ── main loop ───────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Curator hand-annotation scorer")
    parser.add_argument("--status", action="store_true", help="Show queue state and exit")
    args = parser.parse_args()

    if args.status:
        show_status()
        return

    queue = load_queue()

    if not queue:
        print("No results pending annotation.")
        print("  Run with --status to see queue state.")
        return

    all_items = load_all()
    done_count = sum(1 for _, d in all_items if d.get("human_annotation"))
    total = len(all_items)

    print(f"\n{len(queue)} result(s) pending  ({done_count} of {total} complete)\n")

    for i, (path, data) in enumerate(queue):
        position = f"{done_count + i + 1} of {done_count + len(queue)}"

        annotation = annotate_result(data, position)

        if annotation is None:
            print("Quitting. Progress saved.")
            break

        save_annotation(path, data, annotation)
        print(f"  saved → {path.name}\n")

        if i < len(queue) - 1:
            raw = _input("[enter] Next  [q] Quit\n> ").strip().lower()
            if raw == "q":
                print("Quitting. Progress saved.")
                break
            print()

    else:
        remaining = load_queue()
        if not remaining:
            all_done = load_all()
            n_done = sum(1 for _, d in all_done if d.get("human_annotation"))
            print(f"Queue complete. {n_done} of {len(all_done)} results annotated.")


if __name__ == "__main__":
    main()
