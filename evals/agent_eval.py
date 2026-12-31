"""에이전트가 질문마다 알맞은 도구를 골랐는지 잰다. 답은 기대한 내용과 나란히 출력해 사람이 확인한다."""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import BaseTool

from agent.service import AgentResult, run_agent
from agent.tools import build_tools
from practice.s12_faq_agent import print_result
from rag.config import get_settings
from rag.hybrid import KeywordSearch
from rag.llm import get_llm
from rag.loader import load_faq
from rag.splitter import split_by_faq
from rag.store import get_vectorstore


# ====== 실험 값 ======

CASES_PATH = Path(__file__).with_name("agent_cases.jsonl")
# 동시에 돌릴 질문 수. 너무 크면 API 호출 제한에 걸린다
MAX_WORKERS = 4


# ====== 자료 모양 ======

@dataclass(frozen=True)
class AgentCase:
    """평가 문항 하나: 질문, 써야 하는 도구, 답에 들어 있어야 하는 내용."""

    id: str
    type: str
    question: str
    expected_tools: list[str]
    expected_answer: str

@dataclass(frozen=True)
class CaseResult:
    """문항 하나를 에이전트로 돌린 결과. used_tools는 부른 순서대로이고 중복은 뺀다."""

    case: AgentCase
    result: AgentResult
    used_tools: list[str]
    seconds: float


    @property
    def missing(self) -> list[str]:
        """써야 하는데 쓰지 않은 도구."""
        return [name for name in self.case.expected_tools if name not in self.used_tools]

    @property
    def extra(self) -> list[str]:
        """기대하지 않았는데 쓴 도구."""
        return [name for name in self.used_tools if name not in self.case.expected_tools]

    @property
    def passed(self) -> bool:
        """기대한 도구만 빠짐없이 쓰고 답까지 마쳤는지 (부른 순서와 횟수는 보지 않는다)."""
        return not self.missing and not self.extra and self.result.stop_reason == "답을 마침"


# ====== 평가 ======

def load_cases(path: Path) -> list[AgentCase]:
    """한 줄에 문항 하나씩 적힌 jsonl을 읽는다."""
    return [AgentCase(**json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

def run_case(llm: BaseChatModel, tools: list[BaseTool], case: AgentCase, max_steps: int) -> CaseResult:
    """문항 하나를 에이전트에게 묻고, 쓴 도구와 걸린 시간을 모은다."""
    started = time.perf_counter()
    result = run_agent(llm, tools, case.question, max_steps)
    seconds = time.perf_counter() - started
    names = [call["name"] for message in result.messages if isinstance(message, AIMessage) for call in message.tool_calls]
    return CaseResult(case, result, list(dict.fromkeys(names)), seconds)


# ====== 출력 ======

def format_tools(names: list[str]) -> str:
    """도구 이름을 쉼표로 잇는다. 없으면 '없음'으로 적는다."""
    return ", ".join(names) or "없음"

def print_case(row: CaseResult) -> None:
    """문항 하나의 기대와 실제 도구, 과정과 답을 출력한다."""
    print(f"\n{row.case.id} [{row.case.type}] {row.case.question}")
    print(f"  {'O' if row.passed else 'X'} 기대: {format_tools(row.case.expected_tools)} | 사용: {format_tools(row.used_tools)}")
    print_result(row.result)
    print(f"  기대한 답 : {row.case.expected_answer}")
    print(f"  걸린 시간 : {row.seconds:.1f}초")

def print_summary(rows: list[CaseResult]) -> None:
    """유형별로 맞은 수와, 기대와 다른 문항에서 빠지거나 더 쓴 도구를 출력한다."""
    print(f"\n===== 도구 선택: {sum(row.passed for row in rows)}/{len(rows)} =====")
    for case_type in dict.fromkeys(row.case.type for row in rows):
        group = [row for row in rows if row.case.type == case_type]
        print(f"  {case_type} : {sum(row.passed for row in group)}/{len(group)}")

    print("\n기대와 다른 문항")
    failed = [row for row in rows if not row.passed]
    if not failed:
        print("  없음")
    for row in failed:
        print(f"  {row.case.id} {row.case.question}")
        print(f"    빠짐: {format_tools(row.missing)} | 더 씀: {format_tools(row.extra)} | {row.result.stop_reason}")


# ====== 실행 ======

def main() -> None:
    """평가 문항을 모두 에이전트로 돌려 문항별 결과와 요약을 출력한다."""
    settings = get_settings()
    cases = load_cases(CASES_PATH)
    keyword = KeywordSearch(split_by_faq(load_faq(settings.faq_path)))
    store = get_vectorstore(settings.faq_path, settings.qdrant_path, settings.collection, settings.embedding_model)
    try:
        llm = get_llm(settings.model_name)
        tools = build_tools(store, keyword, settings.top_k, settings.model_name)
        with ThreadPoolExecutor(MAX_WORKERS) as pool:
            rows = list(pool.map(lambda case: run_case(llm, tools, case, settings.agent_max_steps), cases))
    finally:
        # 로컬 모드는 폴더를 잠그므로 다 쓰면 닫는다
        store.client.close()

    for row in rows:
        print_case(row)
    print_summary(rows)


if __name__ == "__main__":
    main()
