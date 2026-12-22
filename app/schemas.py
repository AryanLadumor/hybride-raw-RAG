from pydantic import BaseModel, ConfigDict, Field
from typing import Literal


class QueryRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    question: str = Field(min_length=1, max_length=2000)
    scope: Literal["uploads", "samples"] = "uploads"


class SourcePayload(BaseModel):
    text: str
    filePath: str
    paragraphIndex: int = Field(ge=1)


class RetrievedSource(BaseModel):
    payload: SourcePayload
    score: float = Field(ge=0, description="Reciprocal Rank Fusion score")


class QueryResponse(BaseModel):
    answer: str
    sources: list[RetrievedSource]
