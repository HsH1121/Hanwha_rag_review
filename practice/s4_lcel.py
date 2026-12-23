"""4단계: 3단계와 같은 일을 LCEL 체인으로 옮겨, 세 질문을 한 번에 돌려 본다."""

from rag.chain import build_rag_chain
from rag.config import get_settings
from rag.store import get_vectorstore


# ====== 확인할 질문 (3단계와 같다) ======

QUESTIONS = (
    "VPN 접속할 때 OTP가 틀렸다고 나와",
    "집에서 일하는 날 전자결재를 하려면 뭐가 필요해?",
    "법인카드 한도가 얼마야?",
)


# ====== 출력 ======

def print_result(result: dict) -> None:
    """체인 결과의 키, 검색된 FAQ 번호와 점수, 답, 출처를 출력한다."""
    found = ", ".join(f"{doc.metadata['faq_id']}({doc.metadata['score']:.4f})" for doc in result["docs"])
    print(f"\n[질문] {result['question']}")
    print(f"  키   : {list(result)}")
    print(f"  검색 : {found}")
    print(f"  답   : {result['answer'].answer}")
    print(f"  출처 : {result['answer'].sources}")


# ====== 실행 ======

def main() -> None:
    """체인 그림을 출력하고, 세 질문을 batch로 한 번에 실행해 결과를 보여 준다."""
    settings = get_settings()
    store = get_vectorstore(settings.faq_path, settings.qdrant_path, settings.collection, settings.embedding_model)
    try:
        chain = build_rag_chain(store, settings.top_k, settings.model_name)
        print("===== 체인 그림 =====")
        chain.get_graph().print_ascii()
        results = chain.batch([{"question": question} for question in QUESTIONS])
    finally:
        # 로컬 모드는 폴더를 잠그므로 다 쓰면 닫는다
        store.client.close()

    for result in results:
        print_result(result)


if __name__ == "__main__":
    main()
