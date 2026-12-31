"""11단계: 에이전트에게 줄 도구 3개를 LLM 없이 하나씩 직접 불러 결과를 확인한다."""

import re
from typing import get_args

from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool

from agent.tools import RequestType, build_tools
from rag.config import get_settings
from rag.hybrid import KeywordSearch
from rag.loader import load_faq
from rag.splitter import split_by_faq
from rag.store import get_vectorstore


# ====== 확인할 입력 ======

QUESTIONS = ("해외 출장 가서도 VPN 되나요?", "USB 꽂아도 돼?")
# 두 번째는 사유와 기간을 말하지 않은 경우다. 지어내지 않고 빈칸으로 남아야 한다
DRAFTS = (
    {
        "request_type": "해외 접속 신청",
        "subject": "일본에서 VPN으로 사내 시스템 접속",
        "reason": "고객사 방문 출장",
        "period": "2027-01-20 ~ 2027-01-23",
    },
    {"request_type": "저장장치 사용 예외", "subject": "보안 USB 사용"},
    {"request_type": "프로그램 설치", "subject": "Figma 설치", "reason": "화면 설계 검토"},
)


# ====== 도구 부르기 ======

def call(tool: BaseTool, args: dict) -> ToolMessage:
    """에이전트가 부를 때와 같은 모양으로 도구를 불러, LLM이 읽을 글과 artifact를 함께 받는다."""
    return tool.invoke({"type": "tool_call", "id": "check", "name": tool.name, "args": args})


# ====== 출력 ======

def print_specs(tools: list[BaseTool]) -> None:
    """LLM이 도구를 고를 때 읽는 이름, 설명, 인자를 출력한다."""
    print("===== LLM이 받는 도구 설명 =====")
    for tool in tools:
        print(f"\n{tool.name}: {tool.description}")
        for name, spec in tool.tool_call_schema.model_json_schema().get("properties", {}).items():
            choices = f" {spec['enum']}" if "enum" in spec else ""
            print(f"  - {name}: {spec['description']}{choices}")

def print_menu_check(faq_text: str) -> None:
    """요청 유형이 FAQ에 나오는 [IT 요청 > ...] 메뉴와 같은지 비교한다."""
    menus = set(re.findall(r"\[IT 요청 > ([^\]]+)\]", faq_text))
    types = set(get_args(RequestType))
    print("\n===== 요청 유형과 FAQ 메뉴 비교 =====")
    print(f"FAQ 메뉴 {len(menus)}개, 요청 유형 {len(types)}개 → {'같음' if menus == types else f'다름: {menus ^ types}'}")

def print_search(tool: BaseTool, question: str) -> None:
    """검색된 FAQ의 번호와 점수, LLM이 읽을 글의 앞부분을 출력한다."""
    message = call(tool, {"question": question})
    print(f"\n[질문] {question}")
    for doc in message.artifact:
        print(f"  {doc.metadata['faq_id']} {doc.metadata['score']:.4f} {doc.metadata['title']}")
    print(f"  LLM이 읽을 글({len(message.content)}자): {message.content[:60]!r}...")


# ====== 실행 ======

def main() -> None:
    """도구 3개를 만들고, 설명과 실행 결과를 차례로 출력한다."""
    settings = get_settings()
    docs = load_faq(settings.faq_path)
    keyword = KeywordSearch(split_by_faq(docs))
    store = get_vectorstore(settings.faq_path, settings.qdrant_path, settings.collection, settings.embedding_model)
    try:
        search_faq, today, draft_it_request = tools = build_tools(store, keyword, settings.top_k, settings.model_name)
        print_specs(tools)
        print_menu_check("\n".join(doc.page_content for doc in docs))

        print(f"\n===== search_faq (하이브리드+다시쓰기, k={settings.top_k}) =====")
        for question in QUESTIONS:
            print_search(search_faq, question)

        print("\n===== today =====")
        print(call(today, {}).content)

        print("\n===== draft_it_request =====")
        for args in DRAFTS:
            print(f"\n{call(draft_it_request, args).content}")
    finally:
        # 로컬 모드는 폴더를 잠그므로 다 쓰면 닫는다
        store.client.close()


if __name__ == "__main__":
    main()
