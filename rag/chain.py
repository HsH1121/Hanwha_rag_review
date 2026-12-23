"""RAG 체인: 검색 → 프롬프트 조립 → 구조화 답변을 LCEL로 잇는다."""

from operator import itemgetter

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableLambda, RunnablePassthrough
from langchain_qdrant import QdrantVectorStore
from qdrant_client import models

from rag.llm import get_answer_model


# ====== 프롬프트 ======

NOT_FOUND_MESSAGE = "FAQ에서 찾을 수 없습니다. 헬프데스크(내선 2580)로 문의해 주세요."
SYSTEM_PROMPT = """당신은 에이랩 IT 헬프데스크 FAQ 챗봇입니다.

규칙
- 아래 [FAQ]에 있는 내용만 근거로 짧게 답한다.
- 답에 쓴 FAQ 번호(예: FAQ-201)를 sources에 적는다.
- [FAQ]에 답이 없으면 지어내지 말고 "{not_found}"라고만 답하고, sources는 비운다.

[FAQ]
{context}"""
PROMPT = ChatPromptTemplate.from_messages(
    [("system", SYSTEM_PROMPT), ("human", "{question}")]
).partial(not_found=NOT_FOUND_MESSAGE)


# ====== 검색 ======

def category_filter(category: str) -> models.Filter:
    """metadata.category가 주어진 분류인 FAQ만 고르는 Qdrant 필터를 만든다."""
    return models.Filter(
        must=[models.FieldCondition(key="metadata.category", match=models.MatchValue(value=category))]
    )

def search_faq(store: QdrantVectorStore, question: str, k: int, category: str | None = None) -> list[Document]:
    """질문과 가까운 FAQ k개를 찾아, 점수를 metadata에 담아 돌려준다."""
    query_filter = category_filter(category) if category else None
    results = store.similarity_search_with_score(question, k=k, filter=query_filter)
    return [
        Document(page_content=doc.page_content, metadata={**doc.metadata, "score": score})
        for doc, score in results
    ]

def format_docs(docs: list[Document]) -> str:
    """검색된 FAQ의 내용을 빈 줄로 이어 프롬프트에 넣을 글 하나로 만든다."""
    return "\n\n".join(doc.page_content for doc in docs)


# ====== 체인 ======

def build_rag_chain(store: QdrantVectorStore, k: int, model_name: str) -> Runnable:
    """{"question", "category"(선택)}를 받아 docs, context, answer를 차례로 덧붙이는 체인을 만든다."""
    def retrieve(inputs: dict) -> list[Document]:
        """입력에서 질문과 분류를 꺼내 FAQ를 검색한다."""
        return search_faq(store, inputs["question"], k, inputs.get("category"))

    # assign은 받은 딕셔너리를 그대로 두고 새 키만 더하므로, 검색 결과(docs)가 끝까지 남는다
    return (
        RunnablePassthrough.assign(docs=RunnableLambda(retrieve))
        | RunnablePassthrough.assign(context=itemgetter("docs") | RunnableLambda(format_docs))
        | RunnablePassthrough.assign(answer=PROMPT | get_answer_model(model_name))
    )
