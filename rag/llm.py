"""LLM: 채팅 모델과 FAQ 답변 스키마."""

from langchain_core.runnables import Runnable
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field


# ====== 답변 스키마 ======

class FaqAnswer(BaseModel):
    """FAQ 챗봇이 돌려주는 답변 모양."""

    answer: str = Field(description="질문에 대한 답변")
    sources: list[str] = Field(description="답변 근거로 쓴 FAQ 번호 목록 (예: FAQ-101)")


# ====== 모델 ======

def get_llm(model_name: str) -> ChatOpenAI:
    """Responses API를 쓰고 추론을 끈 ChatOpenAI를 만든다."""
    return ChatOpenAI(
        model=model_name,
        use_responses_api=True,
        reasoning={"effort": "none"},
    )

def get_answer_model(model_name: str) -> Runnable:
    """FaqAnswer 모양으로 답하는 모델을 돌려준다."""
    return get_llm(model_name).with_structured_output(FaqAnswer)
