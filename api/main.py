"""FAQ 챗봇 API: 서버가 켜질 때 벡터 DB와 체인을 한 번 만들고, 질문에 답한다."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore

from api.schemas import AskRequest, AskResponse, Source
from rag.chain import build_chatbot_chain
from rag.config import get_settings
from rag.hybrid import KeywordSearch
from rag.loader import load_faq
from rag.splitter import split_by_faq
from rag.store import get_vectorstore


# uvicorn이 이미 화면에 출력하는 로거를 같이 쓴다
logger = logging.getLogger("uvicorn.error")


# ====== 부품 ======

def load_categories(store: QdrantVectorStore) -> list[str]:
    """저장된 FAQ의 분류를 FAQ 번호 순서대로, 중복 없이 모은다."""
    total = store.client.count(store.collection_name).count
    points, _ = store.client.scroll(store.collection_name, limit=total)
    metadatas = sorted((point.payload["metadata"] for point in points), key=lambda metadata: metadata["faq_id"])
    return list(dict.fromkeys(metadata["category"] for metadata in metadatas))

def pick_sources(cited_ids: list[str], docs: list[Document]) -> list[Source]:
    """LLM이 적은 번호 중 실제로 검색된 FAQ만 제목을 붙여 남긴다."""
    titles = {doc.metadata["faq_id"]: doc.metadata["title"] for doc in docs}
    return [Source(faq_id=faq_id, title=titles[faq_id]) for faq_id in dict.fromkeys(cited_ids) if faq_id in titles]


# ====== 서버 시작·종료 ======

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """켜질 때 벡터 DB, 키워드 색인, 체인을 한 번만 만들고, 꺼질 때 Qdrant 클라이언트를 닫는다."""
    settings = get_settings()
    keyword = KeywordSearch(split_by_faq(load_faq(settings.faq_path)))
    store = get_vectorstore(settings.faq_path, settings.qdrant_path, settings.collection, settings.embedding_model)
    try:
        app.state.chain = build_chatbot_chain(store, keyword, settings.top_k, settings.model_name)
        app.state.categories = load_categories(store)
        logger.info("벡터 DB와 체인 준비 완료 (분류 %d개)", len(app.state.categories))
        yield
    finally:
        store.client.close()
        logger.info("Qdrant 클라이언트를 닫음")


app = FastAPI(title="IT 헬프데스크 FAQ 챗봇", lifespan=lifespan)


# ====== 엔드포인트 ======

# 체인 호출은 기다리는 시간이 길어서 async가 아닌 def로 둔다 (FastAPI가 별도 스레드에서 실행한다)
@app.post("/ask")
def ask(body: AskRequest, request: Request) -> AskResponse:
    """질문에 답하고, 근거로 쓴 FAQ의 번호와 제목을 함께 돌려준다."""
    try:
        result = request.app.state.chain.invoke({"question": body.question, "category": body.category})
        answer = result["answer"]
        sources = pick_sources(answer.sources, result["docs"])
    except Exception as error:
        logger.exception("답변 실패: %s", body.question)
        raise HTTPException(status_code=502, detail="답변을 만드는 중 오류가 났습니다. 잠시 후 다시 시도해 주세요.") from error

    # 틀린 답이 나왔을 때 다시 쓰기, 검색, 답 만들기 중 어디가 틀렸는지 가릴 수 있게 남긴다
    found = ", ".join(f"{doc.metadata['faq_id']}({doc.metadata['score']:.4f})" for doc in result["docs"])
    logger.info(
        "질문: %s | 분류: %s | 다시 쓴 질문: %s | 검색: %s | LLM이 적은 출처: %s",
        body.question, body.category or "전체", " / ".join(result["queries"][1:]), found, answer.sources,
    )
    return AskResponse(answer=answer.answer, sources=sources)

@app.get("/categories")
def categories(request: Request) -> list[str]:
    """화면의 분류 선택에 쓸 분류 목록을 돌려준다."""
    return request.app.state.categories
