"""에이전트 도구: LLM은 설명을 읽고 고르기만 하고, 실행은 우리 코드가 하는 함수들."""

from datetime import date, timedelta
from typing import Annotated

from langchain_core.tools import tool


# ====== 날짜 계산 ======

WEEKDAYS = "월화수목금토일"


def format_date(day: date) -> str:
    """날짜를 '2026-12-11 (금요일)' 모양의 글로 바꾼다."""
    return f"{day.isoformat()} ({WEEKDAYS[day.weekday()]}요일)"

def shift_business_days(start: date, days: int) -> date:
    """start에서 월~금만 세어 days일 뒤(음수면 앞)의 날짜를 구한다."""
    step = timedelta(days=1 if days > 0 else -1)
    day, left = start, abs(days)
    while left > 0:
        day += step
        if day.weekday() < 5:
            left -= 1
    return day

def explain_error(error: Exception) -> str:
    """계산하지 못한 이유를, LLM이 인자를 고쳐 다시 부를 수 있게 글로 적는다."""
    return f"계산하지 못했다: {error}. start는 YYYY-MM-DD로 넣어야 한다"


# ====== 날짜 도구 ======

# 도구의 docstring과 인자 설명은 LLM에게 그대로 전달된다. LLM은 함수 코드를 못 보고 이 글만 읽고 고른다
# 연도 규칙이 없으면 연말에 "3월 2일에 신청하려고 해"라고 물을 때 이미 지난 해를 넣는 일이 잦다
StartDate = Annotated[
    str,
    "기준 날짜 (YYYY-MM-DD). 질문에 연도가 없으면 오늘을 기준으로, "
    "앞으로의 일은 다가오는 날짜로, 지난 일은 지나간 날짜로 정한다",
]
Days = Annotated[int, "더할 날수. 며칠 전을 구할 때는 음수"]


@tool
def today() -> str:
    """오늘 날짜와 요일을 알려 준다. '오늘', '내일'처럼 기준 날짜가 필요하거나 질문의 날짜에 연도가 없을 때 먼저 쓴다."""
    return format_date(date.today())

@tool
def add_days(start: StartDate, days: Days) -> str:
    """start에서 주말을 포함한 달력 날짜로 days일 뒤나 앞을 계산한다. 'N일 뒤', 'N일 전'처럼 영업일이라는 말이 없는 기한에 쓴다."""
    try:
        return format_date(date.fromisoformat(start) + timedelta(days=days))
    except (ValueError, OverflowError) as error:
        # 예외를 던지면 에이전트가 멈추므로, 잘못된 입력도 결과로 알려 준다
        return explain_error(error)

@tool
def add_business_days(start: StartDate, days: Days) -> str:
    """start에서 토·일을 뺀 영업일로 days일 뒤나 앞을 계산한다. 기한에 영업일이라는 말이 있을 때만 쓴다. 공휴일은 반영하지 못한다."""
    try:
        end = shift_business_days(date.fromisoformat(start), days)
    except (ValueError, OverflowError) as error:
        return explain_error(error)
    # 도구가 못 하는 일을 결과에도 적어야 LLM이 답에 옮긴다
    return f"{format_date(end)}, 공휴일은 반영하지 않음"


DATE_TOOLS = [today, add_days, add_business_days]
