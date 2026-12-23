"""리랭커: 검색이 모아 온 후보 FAQ를 질문과 한 쌍씩 읽고 관련 깊은 순서로 다시 세운다."""

from collections.abc import Callable
from pathlib import Path

from langchain_core.documents import Document

from rag.hybrid import with_score


# (질문, FAQ 내용 목록)을 받아 같은 순서로 관련성 점수를 돌려주는 함수. 클수록 관련이 깊다
ScoreFunction = Callable[[str, list[str]], list[float]]


# ====== 모델 불러오기 ======

def load_cross_encoder(model_name: str) -> ScoreFunction:
    """교차 인코더(bge-reranker 등)를 불러와 점수 함수로 돌려준다."""
    # 불러오는 데만 몇 초가 걸리는 패키지라 리랭커를 쓸 때만 불러온다
    from sentence_transformers import CrossEncoder

    model = CrossEncoder(model_name)


    def score(question: str, texts: list[str]) -> list[float]:
        """(질문, FAQ) 쌍을 한꺼번에 읽어 쌍마다 점수를 매긴다."""
        pairs = [(question, text) for text in texts]
        return [float(value) for value in model.predict(pairs, show_progress_bar=False)]

    return score

def load_flashrank(model_name: str, cache_dir: Path) -> ScoreFunction:
    """FlashRank 모델을 불러와 점수 함수로 돌려준다."""
    from flashrank import Ranker, RerankRequest

    ranker = Ranker(model_name=model_name, cache_dir=str(cache_dir), log_level="WARNING")


    def score(question: str, texts: list[str]) -> list[float]:
        """점수 순으로 섞여 나온 결과를 id로 원래 자리에 돌려놓는다."""
        passages = [{"id": index, "text": text} for index, text in enumerate(texts)]
        scores = {result["id"]: float(result["score"]) for result in ranker.rerank(RerankRequest(question, passages))}
        return [scores[index] for index in range(len(texts))]

    return score


# ====== 다시 줄 세우기 ======

def rerank(score: ScoreFunction, question: str, docs: list[Document], k: int) -> list[Document]:
    """후보를 관련성 점수가 높은 순서로 세우고 앞의 k개만 남긴다."""
    if not docs:
        return []
    scores = score(question, [doc.page_content for doc in docs])
    order = sorted(range(len(docs)), key=lambda index: scores[index], reverse=True)[:k]
    return [with_score(docs[index], scores[index]) for index in order]
