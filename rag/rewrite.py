"""질문 다시 쓰기: 검색하기 전에 LLM이 일상어 질문을 헬프데스크 용어의 검색 문장으로 바꾼다."""

from collections.abc import Callable

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from pydantic import BaseModel, Field

from rag.hybrid import rrf
from rag.llm import get_llm


# ====== 프롬프트 ======

REWRITE_PROMPT = """당신은 에이랩 IT 헬프데스크 FAQ 검색을 돕는 도우미입니다.
직원의 질문을 FAQ에서 찾기 좋은 검색 문장 {count}개로 바꿉니다.

규칙
- 일상어와 줄임말을 IT 헬프데스크 문서에서 쓰는 공식 용어로 바꾼다. 예: 비번 → 비밀번호, 인터넷 선 → 유선 인터넷
- 질문에 없는 조건이나 숫자를 지어내지 않는다.
- 답하지 않는다. 검색 문장만 쓴다."""
MULTI_QUERY_PROMPT = """당신은 에이랩 IT 헬프데스크 FAQ 검색을 돕는 도우미입니다.
직원의 질문 하나를 서로 다른 관점의 검색 문장 {count}개로 바꿉니다.

규칙
- IT 헬프데스크 문서에서 쓰는 공식 용어로 쓴 문장을 하나 이상 넣는다. 예: 비번 → 비밀번호, 인터넷 선 → 유선 인터넷
- 질문이 여러 가지를 함께 물으면 하나씩 나눠 쓴다. 문장 하나에는 주제 하나만 담는다.
- 질문에 없는 조건이나 숫자를 지어내지 않는다.
- 답하지 않는다. 검색 문장만 쓴다."""


# ====== 출력 스키마 ======

class SearchQueries(BaseModel):
    """검색에 쓸 문장 목록."""

    queries: list[str] = Field(description="공식 용어를 쓴 짧은 검색 문장 목록")


# ====== 다시 쓰기 ======

def build_query_chain(system_prompt: str, count: int, model_name: str) -> Runnable:
    """{"question"}을 받아 검색 문장 count개를 SearchQueries로 돌려주는 체인을 만든다."""
    prompt = ChatPromptTemplate.from_messages([("system", system_prompt), ("human", "{question}")])
    return prompt.partial(count=str(count)) | get_llm(model_name).with_structured_output(SearchQueries)

def expand_question(query_chain: Runnable, question: str, count: int) -> list[str]:
    """원래 질문을 맨 앞에 두고, 다시 쓴 검색 문장을 최대 count개 붙인다."""
    queries = [query.strip() for query in query_chain.invoke({"question": question}).queries]
    # 원래 질문을 남겨 두면 LLM이 질문을 엉뚱하게 바꿔도 원래 검색 결과가 남는다
    return [question, *[query for query in queries if query][:count]]


# ====== 여러 문장으로 검색 ======

def fused_search(search: Callable[[str, int], list[Document]], queries: list[str], k: int) -> list[Document]:
    """검색 문장마다 k개씩 찾고 RRF로 합쳐 앞의 k개를 돌려준다."""
    return rrf([search(query, k) for query in queries])[:k]
