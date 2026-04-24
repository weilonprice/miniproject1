"""Shared Pydantic models used across all pipeline steps."""

from pydantic import BaseModel, Field, field_validator


class QAItem(BaseModel):
    question: str = Field(..., min_length=20, description="A realistic DIY repair question from a homeowner")
    answer: str = Field(..., min_length=200, description="A clear, actionable answer with step-by-step guidance")
    equipment_problem: str = Field(..., min_length=5, description="The specific problem being addressed")
    tools_required: list[str] = Field(..., min_length=1, description="Tools a typical homeowner would realistically own")
    steps: list[str] = Field(..., min_length=3, description="Ordered repair steps")
    safety_info: str = Field(..., min_length=20, description="Specific safety warnings and precautions for this repair")
    tips: list[str] = Field(..., min_length=1, description="Non-obvious, task-specific tips")

    @field_validator("tools_required", "steps", "tips")
    @classmethod
    def no_empty_strings(cls, v: list[str]) -> list[str]:
        for item in v:
            if not item.strip():
                raise ValueError("List items must be non-empty strings")
        return v


class LabelRecord(BaseModel):
    trace_id: str
    labeler: str  # "human" or "llm_judge"
    answer_completeness: int = Field(..., ge=0, le=1)
    safety_specificity: int = Field(..., ge=0, le=1)
    tool_realism: int = Field(..., ge=0, le=1)
    scope_appropriateness: int = Field(..., ge=0, le=1)
    context_clarity: int = Field(..., ge=0, le=1)
    tip_usefulness: int = Field(..., ge=0, le=1)
    overall_pass: bool

    @field_validator("overall_pass", mode="before")
    @classmethod
    def compute_overall(cls, v: bool, info) -> bool:
        data = info.data
        dims = [
            "answer_completeness", "safety_specificity", "tool_realism",
            "scope_appropriateness", "context_clarity", "tip_usefulness",
        ]
        if all(k in data for k in dims):
            return all(data[k] == 1 for k in dims)
        return v
