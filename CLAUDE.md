# rag_review — IT 헬프데스크 FAQ 챗봇

에이랩 IT 헬프데스크 FAQ(`data/helpdesk_faq.md`)로 답하는 RAG 챗봇을 단계별로 만드는 복습 프로젝트다.

## 작업 방식 (꼭 지킬 것)

- **요청한 단계만 구현한다.** 다음 단계의 파일이나 기능을 미리 만들지 않는다.
- 파일을 만들거나 고치기 전에 무엇을 어디에 만들지 먼저 짧게 설명한다.
- 구현이 끝나면 실행 명령을 알려 주고, 내가 직접 실행해 확인할 수 있게 한다.
- 모르는 라이브러리 API는 추측하지 말고 설치된 버전의 코드나 문서를 확인한다.

## 진행 단계

| 단계 | 내용 | 만드는 파일 |
| --- | --- | --- |
| 0 | 세팅과 첫 호출 | `rag/config.py`, `rag/llm.py`, `practice/s0_first_call.py` |
| 1 | 불러오기와 쪼개기 | `rag/loader.py`, `rag/splitter.py`, `practice/s1_split.py` |
| 2 | 임베딩과 Qdrant | `rag/store.py`, `practice/s2_qdrant.py` |
| 3 | 직접 만드는 RAG (체인 없이) | `practice/s3_rag_by_hand.py` |
| 4 | LCEL로 옮기기 | `rag/chain.py`, `practice/s4_lcel.py` |
| 5 | FAQ 챗봇 (FastAPI + Streamlit) | `api/`, `app_ui.py` |
| 6 | 검색 점수 재기 (Hit@k, MRR, k 바꾸기) | `evals/dataset.jsonl`, `evals/retrieval.py` |
| 7 | 하이브리드 검색 (BM25 + 벡터, RRF) | `rag/hybrid.py`, `practice/s7_hybrid.py` |
| 8 | 질문 다시 쓰기 | `rag/rewrite.py`, `practice/s8_rewrite.py` |
| 9 | 리랭커 | `rag/rerank.py`, `practice/s9_rerank.py` |
| 10 | 점수가 오른 방법만 챗봇에 적용 | 새 파일 없음 (`rag/chain.py`, `api/`, `app_ui.py`를 고친다) |
| 11 | 날짜 도구와 에이전트 루프 직접 만들기 | `agent/tools.py`, `practice/s11_agent_loop.py` |
| 12 | FAQ 검색을 도구로, `create_agent`로 옮기기 | `agent/service.py`, `practice/s12_faq_agent.py` (`agent/tools.py`, `rag/config.py`를 고친다) |
| 13 | 내 장비 조회 도구와 권한, 가짜 LLM 테스트 | `practice/s13_make_device_db.py`, `tests/test_agent.py` (`agent/tools.py`, `rag/config.py`를 고친다) |
| 14 | 에이전트 점수 재기 (도구 선택 + 답) | `evals/agent_cases.jsonl`, `evals/agent_eval.py` |
| 15 | 점수를 보고 고치기, 라우팅과 비교 | `practice/s15_routing.py` (`agent/`를 고친다) |
| 16 | `/agent` API와 업무 도우미 화면 | 새 파일 없음 (`api/`, `app_ui.py`를 고친다) |
| 17 | (선택) MCP 시간 서버 | `agent/mcp_tools.py` (`agent/service.py`를 고친다) |

- 6~10단계는 노션 한화 STEP 04(RAG 최적화)를 이 FAQ 챗봇에 맞춰 옮긴 것이다. `step04-rag-optimization` 브랜치에서 작업한다.
- 11~17단계는 노션 한화 STEP 05(에이전트)를 이 FAQ 챗봇에 맞춰 옮긴 것이다. `step05-agent` 브랜치에서 작업한다.
- `/ask`는 그대로 두고 `/agent`를 따로 만든다.
- 이 표는 단계의 **범위**만 정한다. 단계별 세부 요건은 그때그때 내가 지시한다.
- 지금 단계의 파일만 만들고 고친다. 앞 단계 파일을 고쳐야 하면 먼저 이유를 말하고 확인을 받는다.

## 기술 스택 (바꾸지 않는다)

- Windows, Python 3.13, 패키지 관리는 **uv** (`uv add`, `uv run`). pip, conda를 쓰지 않는다.
- LLM: `langchain_openai.ChatOpenAI(model=MODEL_NAME, use_responses_api=True, reasoning={"effort": "none"})`
- 구조화 출력: Pydantic 모델 + `with_structured_output()`
- 임베딩: `OpenAIEmbeddings(model="text-embedding-3-small", check_embedding_ctx_length=False)`
- 벡터 DB: **Qdrant 로컬 모드** (`langchain-qdrant`, `path="data/qdrant"`). Chroma, FAISS를 쓰지 않는다.
- 체인: LangChain LCEL
- 에이전트: `langchain.agents.create_agent` (11단계의 직접 만든 루프는 원리 확인용). `AgentExecutor`, `create_react_agent`를 쓰지 않는다.
- 도구: `@tool` 함수. `store`나 직원 번호처럼 서버가 정하는 값은 LLM 인자로 받지 않고, 도구를 만드는 함수의 인자로 넘긴다.
- 장비 DB: SQLite (`data/devices.db`), 읽기 전용(`mode=ro`)으로 연다. 기록을 바꾸는 도구는 만들지 않는다.
- 테스트: pytest, 가짜 LLM(`GenericFakeChatModel`)을 써서 API 비용 없이 돌린다.
- API: FastAPI / 화면: Streamlit
- 설정값(모델 이름, 경로, k 등)은 코드에 박지 않고 `.env` → `rag/config.py`에서 읽는다.
- API 키는 `.env`에만 둔다. 코드나 출력에 키를 쓰지 않는다.

## 폴더 구조

```txt
rag_review/
├── data/helpdesk_faq.md    ← 실습 문서 (수정하지 않는다)
├── data/qdrant/            ← 벡터 DB (실행하면 생긴다)
├── data/devices.db         ← 실습용 장비 DB (실행하면 생긴다)
├── rag/                    ← RAG 부품 (config, llm, loader, splitter, store, chain)
├── agent/                  ← 에이전트 부품 (tools, service, mcp_tools)
├── practice/               ← 단계별 확인 스크립트 (s0_..., s1_... )
├── evals/                  ← 평가셋과 점수 재기
├── tests/                  ← LLM 없이 도는 테스트
├── api/                    ← FastAPI 서버
└── app_ui.py               ← Streamlit 화면
```

- 확인 스크립트는 `uv run python -m practice.파일이름`으로 실행한다.

## 코드 스타일 (내가 정한다)

- 기본적인 K&R 스타일, 주석은 한국어로, 함수/메서드마다 docstring 한 줄씩.
같은 단위인 변수/필드 등 작은 단위끼리는 빈 줄 없이 붙여 씀
같은 단위인 함수/메서드 등 끼리는 서로 한 칸씩 줄바꿈으로 띄움
다른 단위인 변수와 함수/필드와 메서드/함수와 클래스 등 끼리는 서로 두 칸씩 줄바꿈으로 띄움
특정 모듈 단위의 영역을 표시하는 주석은 # ====== 영역 ====== 사용
자료 결합도와 기능적 응집도가 되도록 할 것

## 확인 방식 (내가 정한다)

- 스크립트는 중간 결과를 print로 보여 준다, 검색 결과는 FAQ 번호와 점수를 함께 출력한다.
