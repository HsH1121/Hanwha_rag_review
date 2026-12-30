"""RAG 체인: 질문 다시 쓰기 → 검색 → 프롬프트 조립 → 구조화 답변을 LCEL로 잇는다."""

from collections.abc import Callable
from operator import itemgetter

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableLambda, RunnablePassthrough
from langchain_qdrant import QdrantVectorStore
from qdrant_client import models

from rag.hybrid import KeywordSearch, rrf
from rag.llm import get_answer_model
from rag.rewrite import MULTI_QUERY_PROMPT, build_query_chain, expand_question, fused_search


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

# 합치기 전에 벡터와 키워드에서 각각 가져올 FAQ 수, 질문 하나를 바꿔 쓸 문장 수 (evals/experiments.md에서 잰 값)
FETCH_K = 10
QUERY_COUNT = 3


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

def search_hybrid(
    store: QdrantVectorStore, keyword: KeywordSearch, question: str, k: int, category: str | None = None
) -> list[Document]:
    """벡터와 키워드로 찾은 FAQ를 RRF로 합쳐 앞의 k개를 돌려준다. 분류를 주면 그 안에서만 찾는다."""
    vector_docs = search_faq(store, question, FETCH_K, category)
    # 키워드 검색에는 분류 필터가 없으므로, 모두 찾은 뒤에 다른 분류를 뺀다
    keyword_docs = [
        doc for doc in keyword.search(question, len(keyword.chunks))
        if category is None or doc.metadata["category"] == category
    ]
    return rrf([vector_docs, keyword_docs[:FETCH_K]])[:k]

def format_docs(docs: list[Document]) -> str:
    """검색된 FAQ의 내용을 빈 줄로 이어 프롬프트에 넣을 글 하나로 만든다."""
    return "\n\n".join(doc.page_content for doc in docs)


# ====== 체인 ======

def build_rag_chain(store: QdrantVectorStore, k: int, model_name: str) -> Runnable:
    """{"question", "category"(선택)}를 받아 docs, context, answer를 차례로 덧붙이는 체인을 만든다."""
    def retrieve(inputs: dict) -> list[Document]:
        """입력에서 질문과 분류를 꺼내 FAQ를 검색한다."""
        return search_faq(store, inputs["question"], k, inputs.get("category"))

    return _with_answer(retrieve, model_name)

def build_chatbot_chain(store: QdrantVectorStore, keyword: KeywordSearch, k: int, model_name: str) -> Runnable:
    """질문을 다시 써서 하이브리드로 찾는 챗봇용 체인을 만든다. 결과에 queries(검색에 쓴 문장들)도 남는다."""
    query_chain = build_query_chain(MULTI_QUERY_PROMPT, QUERY_COUNT, model_name)


    def rewrite(inputs: dict) -> list[str]:
        """원래 질문과 다시 쓴 문장들을 만든다."""
        return expand_question(query_chain, inputs["question"], QUERY_COUNT)

    def retrieve(inputs: dict) -> list[Document]:
        """문장마다 하이브리드로 찾은 FAQ를 하나의 순위로 합친다."""
        category = inputs.get("category")
        return fused_search(
            lambda query, count: search_hybrid(store, keyword, query, count, category), inputs["queries"], k
        )

    return RunnablePassthrough.assign(queries=RunnableLambda(rewrite)) | _with_answer(retrieve, model_name)

def _with_answer(retrieve: Callable[[dict], list[Document]], model_name: str) -> Runnable:
    """검색 함수 뒤에 프롬프트 조립과 답 만들기를 잇는다."""
    # assign은 받은 딕셔너리를 그대로 두고 새 키만 더하므로, 검색 결과(docs)가 끝까지 남는다
    return (
        RunnablePassthrough.assign(docs=RunnableLambda(retrieve))
        | RunnablePassthrough.assign(context=itemgetter("docs") | RunnableLambda(format_docs))
        | RunnablePassthrough.assign(answer=PROMPT | get_answer_model(model_name))
    )
