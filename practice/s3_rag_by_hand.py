"""3단계: 체인 없이 검색 → 프롬프트 조립 → 구조화 답변을 위에서 아래로 직접 해 본다."""

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage

from rag.config import get_settings
from rag.llm import FaqAnswer, get_answer_model
from rag.store import get_vectorstore


# ====== 프롬프트 ======

NOT_FOUND_MESSAGE = "FAQ에서 찾을 수 없습니다. 헬프데스크(내선 2580)로 문의해 주세요."
SYSTEM_PROMPT = """당신은 에이랩 IT 헬프데스크 FAQ 챗봇입니다.

규칙
- 아래 [FAQ]에 있는 내용만 근거로 짧게 답한다.
- 답에 쓴 FAQ 번호(예: FAQ-201)를 sources에 적는다.
- [FAQ]에 답이 없으면 지어내지 말고 "{not_found}"라고만 답하고, sources는 비운다.

[FAQ]
{context}"""


# ====== 확인할 질문 ======

QUESTIONS = (
    "VPN 접속할 때 OTP가 틀렸다고 나와",
    "집에서 일하는 날 전자결재를 하려면 뭐가 필요해?",
    "법인카드 한도가 얼마야?",
)


# ====== RAG ======

def ask(question: str, k: int = 3, show_prompt: bool = False) -> tuple[list[tuple[Document, float]], FaqAnswer]:
    """질문 하나를 검색 → 프롬프트 조립 → 구조화 답변 순서로 처리한다."""
    settings = get_settings()

    # ① 검색: 질문과 가까운 FAQ k개를 점수와 함께 가져온다
    store = get_vectorstore(settings.faq_path, settings.qdrant_path, settings.collection, settings.embedding_model)
    try:
        results = store.similarity_search_with_score(question, k=k)
    finally:
        # 로컬 모드는 폴더를 잠그므로 검색이 끝나면 바로 닫는다
        store.client.close()

    # ② 조립: 검색된 FAQ를 빈 줄로 이어 시스템 프롬프트의 [FAQ] 자리에 넣고, 질문과 함께 메시지로 묶는다
    context = "\n\n".join(doc.page_content for doc, _ in results)
    system_prompt = SYSTEM_PROMPT.format(not_found=NOT_FOUND_MESSAGE, context=context)
    messages = [SystemMessage(content=system_prompt), HumanMessage(content=question)]
    if show_prompt:
        print("\n===== 조립된 프롬프트 전체 =====")
        for message in messages:
            print(f"[{message.type}]\n{message.content}\n")
        print("=" * 34)

    # ③ 생성: FaqAnswer 모양으로 답을 받는다
    answer = get_answer_model(settings.model_name).invoke(messages)
    return results, answer


# ====== 출력 ======

def print_answer(question: str, results: list[tuple[Document, float]], answer: FaqAnswer) -> None:
    """검색된 FAQ 번호와 점수, 답, 출처를 출력한다."""
    print(f"\n[질문] {question}")
    print("  검색 : " + ", ".join(f"{doc.metadata['faq_id']}({score:.4f})" for doc, score in results))
    print(f"  답   : {answer.answer}")
    print(f"  출처 : {answer.sources}")


# ====== 실행 ======

def main() -> None:
    """확인할 질문 세 개를 차례로 묻고, 첫 질문만 조립된 프롬프트를 보여 준다."""
    top_k = get_settings().top_k
    for i, question in enumerate(QUESTIONS):
        results, answer = ask(question, k=top_k, show_prompt=(i == 0))
        print_answer(question, results, answer)


if __name__ == "__main__":
    main()
