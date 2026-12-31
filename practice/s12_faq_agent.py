"""12단계: 직접 만든 에이전트 루프에 도구 3개를 연결하고, 질문마다 어떤 도구를 골랐는지 확인한다."""

import argparse
import time

from langchain_core.messages import AIMessage, ToolMessage

from agent.service import AgentResult, run_agent
from agent.tools import build_tools
from rag.config import get_settings
from rag.hybrid import KeywordSearch
from rag.llm import get_llm
from rag.loader import load_faq
from rag.splitter import split_by_faq
from rag.store import get_vectorstore


# ====== 확인할 질문 ======

# 차례로 도구가 필요 없는 말, FAQ 검색, 오늘 날짜, 세 도구를 모두 쓰는 부탁, FAQ에 없는 질문
QUESTIONS = (
    "안녕하세요",
    "USB 꽂아도 돼?",
    "오늘 무슨 요일이야?",
    "다음 주 수요일에 일본으로 고객사 출장 가. 거기서 VPN 쓰게 요청서 써 줘. 언제까지 내야 해?",
    "내 연차 며칠 남았어?",
)


# ====== 출력 ======

def format_result(message: ToolMessage) -> str:
    """도구 결과를 한 줄로 줄인다. FAQ 검색은 번호와 점수만 적는다."""
    if message.artifact:
        return ", ".join(f"{doc.metadata['faq_id']}({doc.metadata['score']:.4f})" for doc in message.artifact)
    text = " / ".join(line for line in message.content.splitlines() if line)
    return text if len(text) <= 150 else f"{text[:150]}..."

def print_result(result: AgentResult) -> None:
    """LLM이 고른 도구와 실행 결과, 마지막 답을 일어난 순서대로 출력한다."""
    replies = 0
    for message in result.messages:
        if isinstance(message, AIMessage):
            replies += 1
            for call in message.tool_calls:
                args = ", ".join(f"{name}={value}" for name, value in call["args"].items())
                print(f"  [{replies}] LLM이 고름  : {call['name']}({args})")
        elif isinstance(message, ToolMessage):
            print(f"      코드가 실행 : {format_result(message)}")
    print(f"  답 (LLM {replies}번, {result.stop_reason})")
    print("\n".join(f"    {line}" for line in result.answer.splitlines()))


# ====== 실행 ======

def main() -> None:
    """질문마다 에이전트를 돌려 과정과 답을 출력한다. 질문을 직접 적으면 그 질문만 돌린다."""
    parser = argparse.ArgumentParser(description="FAQ 에이전트 확인")
    parser.add_argument("questions", nargs="*", default=QUESTIONS, help="물어볼 질문 (없으면 준비된 5개)")
    args = parser.parse_args()
    settings = get_settings()

    keyword = KeywordSearch(split_by_faq(load_faq(settings.faq_path)))
    store = get_vectorstore(settings.faq_path, settings.qdrant_path, settings.collection, settings.embedding_model)
    try:
        llm = get_llm(settings.model_name)
        tools = build_tools(store, keyword, settings.top_k, settings.model_name)
        print(f"도구 {len(tools)}개: {', '.join(tool.name for tool in tools)} | LLM은 최대 {settings.agent_max_steps}번")
        for question in args.questions:
            print(f"\n[질문] {question}")
            started = time.perf_counter()
            print_result(run_agent(llm, tools, question, settings.agent_max_steps))
            print(f"  걸린 시간 : {time.perf_counter() - started:.1f}초")
    finally:
        # 로컬 모드는 폴더를 잠그므로 다 쓰면 닫는다
        store.client.close()


if __name__ == "__main__":
    main()
