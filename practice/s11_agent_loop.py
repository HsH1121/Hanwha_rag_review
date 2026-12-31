"""11단계: 도구가 필요 없을 때까지 LLM을 다시 부르는 에이전트 루프를 프레임워크 없이 만들어 본다."""

import json

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool

from agent.tools import DATE_TOOLS
from rag.config import get_settings
from rag.llm import get_llm


# ====== 프롬프트 ======

SYSTEM_PROMPT = """당신은 에이랩 IT 헬프데스크 도우미입니다.

규칙
- 날짜는 머릿속으로 계산하지 말고 반드시 도구로 확인한다.
- 도구 결과에 적힌 주의할 점은 답에도 적는다.
- 짧게 답한다."""


# ====== 확인할 호출과 질문 ======

# LLM 없이 도구만 실행해 볼 호출. 뒤의 두 개는 일부러 틀리게 불렀다
DIRECT_CALLS = (
    ("add_days", {"start": "2026-12-04", "days": 5}),
    ("add_business_days", {"start": "2026-12-04", "days": 5}),
    ("add_days", {"start": "12월 4일", "days": 5}),
    ("search_faq", {"question": "VPN"}),
)
# 도구가 필요 없는 질문, 오늘을 알아야 영업일을 셀 수 있는 질문(FAQ-501), 달력 날짜로 거꾸로 세는 질문(FAQ-205)
QUESTIONS = (
    "안녕하세요",
    "오늘 프로그램 설치를 신청했어. 3~5 영업일 걸린다던데 언제쯤 설치돼?",
    "1월 20일에 출국해. 해외 접속 신청은 출국 3일 전까지라던데 언제까지 해야 해?",
)


# ====== 에이전트 루프 ======

# LLM을 부르는 최대 횟수. 일을 끝내지 못하는 에이전트가 끝없이 도는 것을 막는다
MAX_STEPS = 5


def call_tool(tools: dict[str, BaseTool], name: str, args: dict) -> str:
    """이름으로 도구를 찾아 실행한다. 실패해도 멈추지 않고 이유를 글로 돌려줘 LLM이 보고 고치게 한다."""
    if name not in tools:
        return f"오류: '{name}'라는 도구는 없다"
    try:
        return tools[name].invoke(args)
    except Exception as error:
        # 보통은 이렇게 넓게 잡지 않지만, 도구가 무엇을 던져도 루프는 이어져야 한다
        return f"오류: {type(error).__name__}: {error}"

def run_agent(
    llm: BaseChatModel, tools: list[BaseTool], system_prompt: str, question: str, max_steps: int
) -> tuple[list[BaseMessage], str]:
    """판단 → 행동 → 관찰을 더 할 일이 없을 때까지 반복하고, 쌓인 메시지와 멈춘 이유를 돌려준다."""
    tools_by_name = {tool.name: tool for tool in tools}
    llm_with_tools = llm.bind_tools(tools)
    messages: list[BaseMessage] = [SystemMessage(system_prompt), HumanMessage(question)]
    called = set()

    for _ in range(max_steps):
        # ① 판단: 도구를 부를지 답할지 LLM이 정한다. 도구 요청이 없으면 그 글이 최종 답이다
        reply = llm_with_tools.invoke(messages)
        messages.append(reply)
        if not reply.tool_calls:
            return messages, "답을 마침"

        for call in reply.tool_calls:
            key = (call["name"], json.dumps(call["args"], sort_keys=True))
            if key in called:
                return messages, "같은 호출을 반복함"
            called.add(key)
            # ② 행동: LLM은 요청만 하고, 실행은 우리 코드가 한다
            result = call_tool(tools_by_name, call["name"], call["args"])
            # ③ 관찰: 어느 요청의 결과인지 번호로 짝지어 쌓는다. 다음 판단의 재료가 된다
            messages.append(ToolMessage(result, tool_call_id=call["id"]))

    return messages, "최대 횟수를 넘김"


# ====== 출력 ======

def format_call(name: str, args: dict) -> str:
    """도구 호출을 'add_days(start=2026-12-04, days=5)' 모양으로 적는다."""
    return f"{name}({', '.join(f'{key}={value}' for key, value in args.items())})"

def print_tool_specs(tools: list[BaseTool]) -> None:
    """LLM에게 보내는 도구 설명서(이름, 설명, 인자)를 출력한다. 함수 코드는 보내지 않는다."""
    print("===== LLM이 받는 도구 설명서 =====")
    for tool in tools:
        spec = convert_to_openai_tool(tool)["function"]
        print(f"\n{spec['name']}")
        print(f"  설명 : {spec['description']}")
        for name, field in spec["parameters"]["properties"].items():
            print(f"  인자 : {name}({field['type']}) - {field['description']}")

def print_direct_calls(tools: list[BaseTool], calls: tuple[tuple[str, dict], ...]) -> None:
    """LLM 없이 도구만 실행한 결과를 출력한다."""
    tools_by_name = {tool.name: tool for tool in tools}
    print("\n===== 도구만 실행 (LLM 없음) =====")
    for name, args in calls:
        print(f"{format_call(name, args)} → {call_tool(tools_by_name, name, args)}")

def print_run(question: str, messages: list[BaseMessage], stopped: str) -> None:
    """LLM을 부를 때마다 고른 도구와 결과, 마지막 답, 멈춘 이유를 출력한다."""
    replies = [message for message in messages if isinstance(message, AIMessage)]
    results = {message.tool_call_id: message.content for message in messages if isinstance(message, ToolMessage)}
    print(f"\n[질문] {question}")
    for step, reply in enumerate(replies, start=1):
        for call in reply.tool_calls:
            print(f"  [{step}] {format_call(call['name'], call['args'])} → {results.get(call['id'], '실행하지 않음')}")
        if reply.text:
            print(f"  [{step}] 답: {reply.text}")
    print(f"  멈춤 : {stopped} (LLM {len(replies)}번, 도구 {len(results)}번)")

def print_messages(messages: list[BaseMessage]) -> None:
    """쌓인 메시지를 순서대로 모두 출력한다. LLM은 부를 때마다 이 목록을 처음부터 다시 받는다."""
    print("\n===== 쌓인 메시지 전체 =====")
    for message in messages:
        # 요청 번호는 길어서 끝 6자리만 보여 준다
        number = f" 요청 {message.tool_call_id[-6:]}의 결과" if isinstance(message, ToolMessage) else ""
        print(f"[{message.type}]{number}")
        if message.text:
            print(message.text)
        for call in getattr(message, "tool_calls", []):
            print(f"요청 {call['id'][-6:]}: {format_call(call['name'], call['args'])}")
    print("=" * 34)


# ====== 실행 ======

def main() -> None:
    """도구 설명서와 도구만 실행한 결과를 보여 준 뒤, 질문 세 개를 에이전트 루프로 처리한다."""
    print_tool_specs(DATE_TOOLS)
    print_direct_calls(DATE_TOOLS, DIRECT_CALLS)

    print("\n===== 에이전트 루프 =====")
    llm = get_llm(get_settings().model_name)
    for i, question in enumerate(QUESTIONS):
        messages, stopped = run_agent(llm, DATE_TOOLS, SYSTEM_PROMPT, question, MAX_STEPS)
        print_run(question, messages, stopped)
        # 도구를 이어 부르는 두 번째 질문만 쌓인 메시지를 모두 보여 준다
        if i == 1:
            print_messages(messages)


if __name__ == "__main__":
    main()
