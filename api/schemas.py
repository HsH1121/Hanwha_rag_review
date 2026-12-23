"""API 스키마: /ask의 요청과 응답 모양."""

from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints


# ====== 요청 ======

class AskRequest(BaseModel):
    """질문 하나와, 검색 범위를 좁힐 분류(선택)."""

    # 앞뒤 공백을 떼고 재므로 공백만 있는 질문도 422로 거절된다
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)] = Field(description="사용자 질문")
    category: str | None = Field(default=None, description="이 분류 안에서만 검색 (없으면 전체)")


# ====== 응답 ======

class Source(BaseModel):
    """답의 근거로 쓴 FAQ 하나."""

    faq_id: str
    title: str

class AskResponse(BaseModel):
    """답과 근거 FAQ 목록."""

    answer: str
    sources: list[Source]
