from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.generation.answer_generator import AnswerGenerator

router = APIRouter()

generator = AnswerGenerator()


class AskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        description="Question about the indexed documents"
    )
    limit: int = Field(default=5, ge=1, le=10)

    document_id: str | None = Field(
        default=None,
        description="Optional document ID to restrict retrieval"
    )


@router.post("/ask")
def ask_question(request: AskRequest):
    try:
        result = generator.answer(
            question=request.question,
            limit=request.limit,
            document_id=request.document_id
        )
        return result

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=str(exc)
        ) from exc