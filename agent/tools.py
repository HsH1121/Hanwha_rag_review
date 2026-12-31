"""에이전트 도구 3개: FAQ 검색, 오늘 날짜, IT 요청서 초안."""

from datetime import date
from typing import Annotated, Literal

from langchain_core.documents import Document
from langchain_core.tools import BaseTool, tool
from langchain_qdrant import QdrantVectorStore

from rag.chain import QUERY_COUNT, format_docs, search_hybrid
from rag.hybrid import KeywordSearch
from rag.rewrite import MULTI_QUERY_PROMPT, build_query_chain, expand_question, fused_search


# 도구의 docstring과 인자 설명은 LLM에게 그대로 전달된다. LLM은 함수 코드를 못 보고 이 글만 읽고 고른다


# ====== FAQ 검색 ======

def build_search_faq(store: QdrantVectorStore, keyword: KeywordSearch, k: int, model_name: str) -> BaseTool:
    """STEP 04 최종 설정(하이브리드 + 질문 다시 쓰기)으로 FAQ k개를 찾는 도구를 만든다."""
    query_chain = build_query_chain(MULTI_QUERY_PROMPT, QUERY_COUNT, model_name)


    # content는 LLM이 읽을 글이고, artifact는 LLM에게 보내지 않고 우리 코드가 쓰는 검색 결과(번호, 점수)다
    @tool(response_format="content_and_artifact")
    def search_faq(
        question: Annotated[str, "FAQ에서 찾을 내용을 담은 질문 한 문장"],
    ) -> tuple[str, list[Document]]:
        """에이랩 IT 헬프데스크 FAQ를 찾는다. 계정, VPN, 메일, 장비, 프로그램, 보안의 사내 규정과 절차를 물을 때 쓴다."""
        queries = expand_question(query_chain, question, QUERY_COUNT)
        docs = fused_search(lambda query, count: search_hybrid(store, keyword, query, count), queries, k)
        return format_docs(docs), docs

    return search_faq


# ====== 오늘 날짜 ======

WEEKDAYS = "월화수목금토일"


@tool
def today() -> str:
    """오늘 날짜와 요일을 알려 준다. '오늘', '내일', '다음 주'처럼 오늘을 알아야 정할 수 있는 날짜가 나오면 쓴다."""
    now = date.today()
    return f"{now.isoformat()} ({WEEKDAYS[now.weekday()]}요일)"


# ====== IT 요청서 초안 ======

# FAQ에 나오는 [IT 요청 > ...] 메뉴 이름 그대로. 여기에 없는 유형은 LLM이 고를 수 없다
RequestType = Literal[
    "프로그램 설치", "해외 접속 신청", "외부 발송 예외", "장비 신청", "장비 교체", "저장장치 사용 예외"
]
# 기간을 꼭 적어야 하는 유형과 그 칸의 이름
PERIOD_LABELS = {"해외 접속 신청": "출장 기간", "저장장치 사용 예외": "사용 기간"}
BLANK = "(직접 입력)"


@tool
def draft_it_request(
    request_type: Annotated[RequestType, "사내 포털 [IT 요청] 아래의 메뉴 이름"],
    subject: Annotated[str, "무엇을 요청하는지. 예: 프로그램 이름, 장비 종류, 방문 국가"],
    reason: Annotated[str, "업무상 필요한 이유. 사용자가 말하지 않았으면 지어내지 말고 비운다"] = "",
    period: Annotated[str, "날짜나 기간. 사용자가 말하지 않았으면 지어내지 말고 비운다"] = "",
) -> str:
    """헬프데스크에 낼 IT 요청서의 초안을 글로 만든다. 접수는 하지 않는다. 사용자가 신청이나 요청서 작성을 부탁할 때 쓴다."""
    lines = [
        "[IT 요청서 초안 - 아직 접수되지 않음]",
        f"메뉴: 사내 포털 [IT 요청 > {request_type}]",
        f"요청 내용: {subject or BLANK}",
        f"사유: {reason or BLANK}",
    ]
    if period or request_type in PERIOD_LABELS:
        lines.append(f"{PERIOD_LABELS.get(request_type, '희망 날짜')}: {period or BLANK}")
    # 사번과 자리 위치는 FAQ-002가 함께 적으라고 한 값이다. LLM이 지어내지 못하도록 인자로 받지 않는다
    lines += [f"사번: {BLANK}", f"자리 위치: {BLANK}"]
    return "\n".join(lines) + f"\n\n{BLANK} 칸을 채워 사내 포털에 직접 제출해야 접수된다."


# ====== 도구 묶음 ======

def build_tools(store: QdrantVectorStore, keyword: KeywordSearch, k: int, model_name: str) -> list[BaseTool]:
    """에이전트에게 줄 도구 3개를 목록으로 묶는다."""
    return [build_search_faq(store, keyword, k, model_name), today, draft_it_request]
