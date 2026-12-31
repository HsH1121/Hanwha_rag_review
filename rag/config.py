"""설정: .env 값을 읽어 Settings 하나로 묶는다."""

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv


# ====== 경로 ======

# 프로젝트 루트 (rag/의 상위 폴더)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"


# ====== 설정 ======

@dataclass(frozen=True)
class Settings:
    """프로그램 전체에서 쓰는 설정값 묶음 (API 키는 담지 않는다)."""

    model_name: str
    embedding_model: str
    faq_path: Path
    qdrant_path: Path
    collection: str
    top_k: int
    agent_max_steps: int


def _require(name: str) -> str:
    """환경 변수 하나를 읽고, 비어 있으면 무엇이 빠졌는지 알려 준다."""
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f".env에 {name} 값이 없습니다. .env.example을 참고하세요.")
    return value

@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """.env를 한 번만 읽어 Settings로 돌려준다."""
    load_dotenv(ENV_PATH)

    # 키는 ChatOpenAI가 환경 변수에서 직접 읽으므로 있는지만 확인한다
    _require("OPENAI_API_KEY")

    return Settings(
        model_name=_require("MODEL_NAME"),
        embedding_model=_require("EMBEDDING_MODEL"),
        faq_path=PROJECT_ROOT / _require("FAQ_PATH"),
        qdrant_path=PROJECT_ROOT / _require("QDRANT_PATH"),
        collection=_require("COLLECTION"),
        top_k=int(_require("TOP_K")),
        agent_max_steps=int(_require("AGENT_MAX_STEPS")),
    )
