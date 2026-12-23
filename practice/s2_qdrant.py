"""2단계: FAQ를 Qdrant에 저장(또는 열기)하고, 점수와 함께 검색해 본다."""

import time

from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore
from qdrant_client import models

from rag.config import get_settings
from rag.store import get_vectorstore


# ====== 확인할 질문 ======

QUESTIONS = ("VPN 프로그램 어디서 받아?", "VPN 연결이 계속 실패해")
FILTER_CATEGORY = "장비"
FILTER_QUESTION = "바꿔 줘"


# ====== 출력 ======

def print_collection(store: QdrantVectorStore) -> None:
    """저장된 개수와 컬렉션의 벡터 설정(차원, 거리 방식)을 출력한다."""
    collection = store.collection_name
    # langchain-qdrant는 벡터를 이름 붙은 벡터({벡터 이름: 설정})로 저장한다
    vectors = store.client.get_collection(collection).config.params.vectors[store.vector_name]
    print(f"[컬렉션] {collection}")
    print(f"  저장된 개수 : {store.client.count(collection).count}")
    print(f"  벡터 차원   : {vectors.size}")
    print(f"  거리 방식   : {vectors.distance.value}")

def print_results(title: str, results: list[tuple[Document, float]]) -> None:
    """검색 결과를 순위, 점수, FAQ 번호, 분류, 제목 순으로 출력한다."""
    print(f"\n[검색] {title}")
    for rank, (doc, score) in enumerate(results, start=1):
        meta = doc.metadata
        print(f"  {rank}위  {score:.4f}  {meta['faq_id']}  [{meta['category']}] {meta['title']}")


# ====== 필터 ======

def category_filter(category: str) -> models.Filter:
    """metadata.category가 주어진 분류인 점만 고르는 Qdrant 필터를 만든다."""
    return models.Filter(
        must=[models.FieldCondition(key="metadata.category", match=models.MatchValue(value=category))]
    )


# ====== 실행 ======

def main() -> None:
    """벡터 DB를 준비하고, 질문 두 개와 분류 필터 검색 결과를 출력한다."""
    settings = get_settings()

    started = time.perf_counter()
    store = get_vectorstore(settings.faq_path, settings.qdrant_path, settings.collection, settings.embedding_model)
    print(f"[준비] get_vectorstore() {time.perf_counter() - started:.2f}초")

    try:
        print_collection(store)
        for question in QUESTIONS:
            results = store.similarity_search_with_score(question, k=settings.top_k)
            print_results(question, results)

        results = store.similarity_search_with_score(
            FILTER_QUESTION, k=settings.top_k, filter=category_filter(FILTER_CATEGORY)
        )
        print_results(f"{FILTER_QUESTION} (분류 필터: {FILTER_CATEGORY})", results)
    finally:
        # 로컬 모드는 폴더를 잠그므로 다 쓰면 닫는다
        store.client.close()


if __name__ == "__main__":
    main()
