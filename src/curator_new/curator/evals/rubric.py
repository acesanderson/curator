from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class CuratorEvaluation(BaseModel):
    """
    LLM-as-judge evaluation of a Curator result set for a given training need.

    Scores four dimensions independently, each with paired reasoning.
    Derived fields (total_score, quality_tier) are computed automatically.

    Intended use:
    - Pass query + course set (title + description + TOC per course) in the prompt
    - Request structured output matching this model
    - Log the full model instance for annotation comparison and rubric iteration
    """

    # Context
    query: str = Field(
        description="The training need or learning goal that was evaluated (verbatim)"
    )

    # Scoring dimensions
    relevance_score: Literal[1, 2, 3, 4, 5] = Field(
        description="""
        Are the returned courses genuinely relevant to the stated training need? Score 1-5:
        1 = Most courses are off-topic or tangentially related at best
        2 = Some relevant courses but significant noise
        3 = Majority relevant, a few questionable inclusions
        4 = All courses clearly relevant, minor quibbles only
        5 = Every course is a direct, precise match for the training need
        """
    )
    relevance_reasoning: str = Field(
        description="2-3 sentences explaining the relevance score. Cite specific courses that are strong or weak inclusions."
    )

    level_appropriateness_score: Literal[1, 2, 3, 4, 5] = Field(
        description="""
        Does the set cover the right level range for this training need? Score 1-5:
        1 = Wrong level entirely (all advanced for a beginner need, or vice versa)
        2 = Significant level mismatch - missing foundational or advanced content
        3 = Adequate level spread but notable gaps
        4 = Good foundational-to-advanced coverage with minor gaps
        5 = Excellent level progression - foundational course present, advanced represented
        """
    )
    level_appropriateness_reasoning: str = Field(
        description="2-3 sentences explaining the level appropriateness score. Note specifically whether a foundational course is present."
    )

    topical_coverage_score: Literal[1, 2, 3, 4, 5] = Field(
        description="""
        Does the set cover the key sub-topics a canonical curriculum for this need would include? Score 1-5:
        1 = Major sub-topics missing, feels incomplete
        2 = Core topic covered but important branches absent
        3 = Good coverage of main sub-topics, some gaps
        4 = Comprehensive coverage, minor sub-topics missing
        5 = Covers all key sub-topics a thoughtful curriculum would include
        """
    )
    topical_coverage_reasoning: str = Field(
        description="2-3 sentences explaining the topical coverage score. Reference specific sub-topics that are well or poorly represented."
    )

    conciseness_score: Literal[1, 2, 3, 4, 5] = Field(
        description="""
        Is the set free of redundant, overlapping, or off-topic courses? Score 1-5:
        1 = Multiple redundant courses, significant noise
        2 = Some overlap or irrelevant inclusions
        3 = Mostly clean, one or two weak inclusions
        4 = No meaningful redundancy, tight set
        5 = Perfect - every course earns its place
        """
    )
    conciseness_reasoning: str = Field(
        description="2-3 sentences explaining the conciseness score. Identify any redundant or marginal inclusions specifically."
    )

    # Diagnostic fields
    coverage_gaps: list[str] = Field(
        description=(
            "Sub-topics or areas that should be covered for this training need but are absent "
            "from the returned set. Be specific (e.g. 'keyword research fundamentals', not 'more SEO content'). "
            "Empty list if coverage is complete."
        )
    )

    weakest_inclusion: str | None = Field(
        description=(
            "Title of the course least justified in this result set, and a one-sentence reason why. "
            "None if all inclusions are defensible."
        )
    )

    # Derived fields - computed automatically, do not set manually
    total_score: int = Field(
        default=0,
        description="Weighted sum of dimension scores. Computed automatically."
    )

    quality_tier: Literal[
        "Production Ready",
        "Acceptable",
        "Needs Improvement",
        "Failing",
    ] = Field(
        default="Failing",
        description="Quality tier derived from total score. Computed automatically."
    )

    def model_post_init(self, __context) -> None:
        # Relevance is weighted double - precision is the primary design goal
        self.total_score = (
            self.relevance_score * 2
            + self.level_appropriateness_score
            + self.topical_coverage_score
            + self.conciseness_score
        )
        # Scale: 5-25 points
        if self.total_score >= 21:
            self.quality_tier = "Production Ready"
        elif self.total_score >= 16:
            self.quality_tier = "Acceptable"
        elif self.total_score >= 11:
            self.quality_tier = "Needs Improvement"
        else:
            self.quality_tier = "Failing"
