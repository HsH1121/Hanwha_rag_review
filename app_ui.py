"""FAQ 챗봇 화면: 질문을 API 서버로 보내고, 답과 근거 FAQ를 보여 준다."""

import os

import httpx
import streamlit as st
from dotenv import load_dotenv

from rag.config import ENV_PATH


# ====== 설정 ======

load_dotenv(ENV_PATH)
# 서버를 다른 주소에 띄웠을 때만 .env의 API_URL로 바꾼다
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
ALL_CATEGORIES = "전체"
SERVER_DOWN_MESSAGE = "API 서버에 연결할 수 없습니다. 서버를 켠 뒤 다시 시도해 주세요.\n\n`uv run uvicorn api.main:app --reload`"


# ====== API 호출 ======

def fetch_categories() -> list[str]:
    """서버에서 분류 목록을 받아 온다."""
    response = httpx.get(f"{API_URL}/categories", timeout=5)
    response.raise_for_status()
    return response.json()

def ask_api(question: str, category: str | None) -> dict:
    """질문을 보내고 {answer, sources}를 받아 온다."""
    response = httpx.post(f"{API_URL}/ask", json={"question": question, "category": category}, timeout=60)
    response.raise_for_status()
    return response.json()

def error_message(error: httpx.HTTPError) -> str:
    """오류 종류에 맞는 안내 문구를 고른다."""
    if isinstance(error, (httpx.ConnectError, httpx.ConnectTimeout)):
        return SERVER_DOWN_MESSAGE
    if isinstance(error, httpx.TimeoutException):
        return "답변이 너무 오래 걸립니다. 잠시 후 다시 시도해 주세요."
    return "답변을 만드는 중 오류가 났습니다. 잠시 후 다시 시도해 주세요."


# ====== 화면 조각 ======

def show_message(message: dict) -> None:
    """말풍선 하나를 그리고, 근거 FAQ가 있으면 아래에 작게 붙인다."""
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            st.caption("근거 FAQ: " + " / ".join(f"{source['faq_id']} {source['title']}" for source in message["sources"]))

def choose_category() -> str | None:
    """사이드바에서 분류를 고르게 한다. "전체"면 None을 돌려준다."""
    try:
        categories = fetch_categories()
    except httpx.HTTPError as error:
        categories = []
        st.warning(error_message(error))
    selected = st.sidebar.selectbox("분류", [ALL_CATEGORIES, *categories], help="고른 분류의 FAQ 안에서만 찾습니다.")
    return None if selected == ALL_CATEGORIES else selected

def make_reply(question: str, category: str | None) -> dict:
    """서버의 답이나 오류 안내를 말풍선 하나로 만든다."""
    try:
        with st.spinner("FAQ를 찾는 중..."):
            result = ask_api(question, category)
    except httpx.HTTPError as error:
        return {"role": "assistant", "content": error_message(error)}
    return {"role": "assistant", "content": result["answer"], "sources": result["sources"]}


# ====== 화면 ======

def main() -> None:
    """대화 기록을 그리고, 새 질문이 들어오면 답을 받아 이어 붙인다."""
    st.set_page_config(page_title="IT 헬프데스크 FAQ 챗봇", page_icon="💬")
    st.title("IT 헬프데스크 FAQ 챗봇")
    category = choose_category()

    # 입력할 때마다 스크립트가 처음부터 다시 돌기 때문에 대화는 session_state에 남긴다
    messages = st.session_state.setdefault("messages", [])
    for message in messages:
        show_message(message)

    question = st.chat_input("궁금한 점을 입력하세요")
    if question and question.strip():
        messages.append({"role": "user", "content": question})
        show_message(messages[-1])
        messages.append(make_reply(question, category))
        show_message(messages[-1])


if __name__ == "__main__":
    main()
