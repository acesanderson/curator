from __future__ import annotations

from datetime import datetime

import pytest

from curator_new.curator.evals.models import (
    CourseCandidate,
    CuratorConfig,
    CuratorIndexError,
    CuratorRunResult,
    EvalQuery,
)


# ---------------------------------------------------------------------------
# Task 2: model shape tests
# ---------------------------------------------------------------------------


def test_course_candidate_has_no_document_text():
    c = CourseCandidate(course_admin_id=1, course_title="Test", score=0.9)
    assert not hasattr(c, "document_text")


def test_course_candidate_has_no_module_slot():
    c = CourseCandidate(course_admin_id=1, course_title="Test", score=0.9)
    assert not hasattr(c, "module_slot")


def test_curator_run_result_has_no_skeleton_modules():
    r = CuratorRunResult(
        run_id="r1",
        config_id="abc",
        query_id="q1",
        query="test",
        timestamp=datetime.utcnow(),
        pool=[],
        results=[],
        stage_timings={},
    )
    assert not hasattr(r, "skeleton_modules")


def test_curator_config_has_no_skeleton_fields():
    fields = CuratorConfig.model_fields
    for name in fields:
        assert not name.startswith("skeleton_"), f"Skeleton field found: {name}"


def test_curator_config_query_strategy_literals():
    config = CuratorConfig(
        document_content="description",
        embedding_model="intfloat/e5-large-v2",
        query_strategy="direct",
    )
    assert config.query_strategy == "direct"


def test_curator_index_error_is_exception():
    err = CuratorIndexError("test")
    assert isinstance(err, Exception)


# ---------------------------------------------------------------------------
# Task 3: config_id correctness (AC1, AC2, AC3)
# ---------------------------------------------------------------------------


def test_ac1_config_id_identical_for_same_params():
    """AC1: config_id is identical for same params regardless of construction order."""
    c1 = CuratorConfig(
        document_content="description",
        embedding_model="intfloat/e5-large-v2",
        n_results=30,
        k=5,
    )
    c2 = CuratorConfig(
        k=5,
        n_results=30,
        embedding_model="intfloat/e5-large-v2",
        document_content="description",
    )
    assert c1.config_id == c2.config_id


def test_ac2_config_id_differs_for_different_params():
    """AC2: config_id differs when any non-label field differs."""
    c1 = CuratorConfig(document_content="description", embedding_model="intfloat/e5-large-v2")
    c2 = CuratorConfig(document_content="description_toc", embedding_model="intfloat/e5-large-v2")
    assert c1.config_id != c2.config_id


def test_ac3_label_excluded_from_config_id():
    """AC3: Two instances differing only in label share config_id."""
    c1 = CuratorConfig(
        document_content="description",
        embedding_model="intfloat/e5-large-v2",
        label="experiment-a",
    )
    c2 = CuratorConfig(
        document_content="description",
        embedding_model="intfloat/e5-large-v2",
        label="experiment-b",
    )
    assert c1.config_id == c2.config_id


def test_evalquery_rejects_empty_relevant_course_ids():
    """EvalQuery with relevant_course_ids=set() must raise ValidationError."""
    from pydantic import ValidationError
    with pytest.raises(ValidationError, match="relevant_course_ids"):
        EvalQuery(query_id="q1", query="SEO", relevant_course_ids=set())
