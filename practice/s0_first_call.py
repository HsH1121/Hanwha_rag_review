"""0단계: get_llm()과 get_answer_model()을 한 번씩 호출해 결과의 타입과 값을 본다."""

from rag.config import get_settings
from rag.llm import get_answer_model, get_llm


# ====== 질문 ======

QUESTION = "회사 비밀번호를 잊어버렸을 때 보통 어떻게 하나요? 두 문장으로 답해 주세요."


# ====== 호출 ======

def call_llm(model_name: str, question: str) -> None:
    """get_llm()으로 호출하고 결과의 타입과 값을 출력한다."""
    result = get_llm(model_name).invoke(question)

    print("\n[1] get_llm().invoke()")
    print(f"  결과 타입    : {type(result).__name__}")
    print(f"  content 타입 : {type(result.content).__name__}")
    print(f"  content 값   : {result.content}")
    # Responses API는 content가 블록 리스트라서, 글자만 보려면 .text를 쓴다
    print(f"  text 값      : {result.text}")

def call_answer_model(model_name: str, question: str) -> None:
    """get_answer_model()로 호출하고 결과의 타입과 값을 출력한다."""
    result = get_answer_model(model_name).invoke(question)

    print("\n[2] get_answer_model().invoke()")
    print(f"  결과 타입    : {type(result).__name__}")
    print(f"  answer 값    : {result.answer}")
    print(f"  sources 값   : {result.sources}")
    print(f"  전체 (dict)  : {result.model_dump()}")

def main() -> None:
    """설정을 읽고 두 가지 방식으로 한 번씩 호출한다."""
    settings = get_settings()
    print(f"모델 : {settings.model_name}")
    print(f"질문 : {QUESTION}")

    call_llm(settings.model_name, QUESTION)
    call_answer_model(settings.model_name, QUESTION)


if __name__ == "__main__":
    main()
