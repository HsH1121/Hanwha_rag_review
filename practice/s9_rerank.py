"""9단계: 하이브리드 + 질문 다시 쓰기(문장 3개)에 리랭커를 붙이기 전과 후를 비교한다."""

import argparse
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from langchain_core.documents import Document

from evals.answers import ANSWER_KEY_PATH, Experiment, answer_items, build_searches, load_answer_key, print_results
from evals.retrieval import DATASET_PATH, HISTORY_PATH, average, load_dataset, save_history
from practice.s7_hybrid import SearchFunction, evaluate, mean_seconds
from practice.s8_rewrite import (
    MAX_WORKERS,
    RUNS,
    RewriteMethod,
    build_methods,
    expand_all,
    print_config,
    with_expanded,
    with_live_rewrite,
)
from rag.chain import PROMPT
from rag.config import PROJECT_ROOT, get_settings
from rag.hybrid import KeywordSearch
from rag.llm import get_answer_model
from rag.loader import load_faq
from rag.rerank import ScoreFunction, load_cross_encoder, load_flashrank, rerank
from rag.splitter import split_by_faq
from rag.store import get_vectorstore


# ====== 실험 값 ======

# 리랭커에 넘길 후보 수. 리랭커는 받은 후보 안에서만 고를 수 있다
CANDIDATES = 12
RERANKERS: dict[str, Callable[[], ScoreFunction]] = {
    "cross-encoder": lambda: load_cross_encoder("BAAI/bge-reranker-v2-m3"),
    "flashrank": lambda: load_flashrank("ms-marco-MultiBERT-L-12", PROJECT_ROOT / "models"),
}
HISTORY_LABELS = {
    "cross-encoder": "하이브리드+다시쓰기+리랭커",
    "flashrank": "하이브리드+다시쓰기+리랭커(FlashRank)",
}
HISTORY_REASON = "찾아 온 정답 FAQ를 더 위로 올리고 남은 문항까지 찾는지 확인"


# ====== 준비 ======

def load_reranker(name: str) -> ScoreFunction:
    """리랭커를 불러오고, 첫 계산이 느린 것을 빼기 위해 한 번 돌려 둔다."""
    started = time.perf_counter()
    score = RERANKERS[name]()
    score("준비", ["준비"])
    print(f"[{name}] 모델 준비 {time.perf_counter() - started:.1f}초")
    return score

def remember(score: ScoreFunction) -> ScoreFunction:
    """같은 (질문, FAQ) 쌍은 다시 읽지 않도록 점수를 기억하는 함수로 감싼다."""
    known: dict[tuple[str, str], float] = {}


    def remembered(question: str, texts: list[str]) -> list[float]:
        """처음 보는 쌍만 모델에 넣고 나머지는 기억한 점수를 쓴다."""
        new = [text for text in texts if (question, text) not in known]
        if new:
            known.update(zip([(question, text) for text in new], score(question, new), strict=True))
        return [known[question, text] for text in texts]

    return remembered

def with_rerank(search: SearchFunction, score: ScoreFunction) -> SearchFunction:
    """후보를 넉넉히 찾아 리랭커로 다시 세우는 검색 함수를 만든다."""
    def reranked(question: str, k: int) -> list[Document]:
        """후보 CANDIDATES개를 다시 세워 앞의 k개만 남긴다."""
        return rerank(score, question, search(question, CANDIDATES), k)

    return reranked


# ====== 검색 점수 재기 ======

def measure_retrieval(hybrid: SearchFunction, multi: RewriteMethod, reranker: str, k: int) -> None:
    """같은 다시 쓴 질문으로 리랭커 전후를 RUNS번씩 재고, 리랭커를 붙인 쪽을 기록한다."""
    items = load_dataset(DATASET_PATH)
    with ThreadPoolExecutor(MAX_WORKERS) as pool:
        expanded = [expand_all(pool, multi, items) for _ in range(RUNS)]
    searches = [with_expanded(hybrid, by_question) for by_question in expanded]
    score = remember(load_reranker(reranker))

    before = [evaluate(search, items, k) for search in searches]
    after = [evaluate(with_rerank(search, score), items, k) for search in searches]

    rewrite_times = [entry.seconds for by_question in expanded for entry in by_question.values()]
    rewrite_seconds = sum(rewrite_times) / len(rewrite_times)
    before_seconds = rewrite_seconds + sum(mean_seconds(run) for run in before) / len(before)
    # 2회차부터는 기억해 둔 점수를 써서 빠르므로, 모든 후보를 새로 읽는 1회차 시간을 쓴다
    after_seconds = rewrite_seconds + mean_seconds(after[0])

    print(f"\n===== {len(items)}문항, k={k}, {RUNS}회 평균 =====")
    print_config("hybrid+multi (리랭커 없음)", before, before_seconds)
    print_config(f"hybrid+multi + {reranker} (후보 {CANDIDATES}개)", after, after_seconds)

    total = average([result.score for run in after for result in run])
    options = f"k={k} search=hybrid rewrite=multi reranker={reranker} candidates={CANDIDATES} runs={RUNS}"
    save_history(HISTORY_PATH, HISTORY_LABELS[reranker], len(items), options, total, after_seconds, HISTORY_REASON)
    print(f"\n기록 : {HISTORY_PATH}")


# ====== 답변 재기 ======

def measure_answers(
    hybrid: SearchFunction, multi: RewriteMethod, reranker: str, k: int, model_name: str
) -> None:
    """리랭커를 붙인 검색으로 10문항에 답하게 하고, 정답 기준과 나란히 출력한다."""
    answer_key = load_answer_key(ANSWER_KEY_PATH)
    items = [item for item in load_dataset(DATASET_PATH) if item.id in answer_key]
    search = with_rerank(with_live_rewrite(hybrid, multi), load_reranker(reranker))
    results = answer_items(search, k, PROMPT | get_answer_model(model_name), items)
    print_results(Experiment(f"hybrid+multi+{reranker}", k), results, answer_key)


# ====== 실행 ======

def main() -> None:
    """검색 점수를 재거나, --answers를 붙이면 답변을 출력한다."""
    settings = get_settings()
    parser = argparse.ArgumentParser(description="리랭커 재기")
    parser.add_argument("--answers", action="store_true", help="검색 점수 대신 10문항의 답변을 출력")
    parser.add_argument("--reranker", choices=list(RERANKERS), default="cross-encoder", help="쓸 리랭커")
    args = parser.parse_args()

    multi = next(method for method in build_methods(settings.model_name) if method.name == "multi")
    keyword = KeywordSearch(split_by_faq(load_faq(settings.faq_path)))
    store = get_vectorstore(settings.faq_path, settings.qdrant_path, settings.collection, settings.embedding_model)
    try:
        hybrid = build_searches(store, keyword)["hybrid"]
        if args.answers:
            measure_answers(hybrid, multi, args.reranker, settings.top_k, settings.model_name)
        else:
            measure_retrieval(hybrid, multi, args.reranker, settings.top_k)
    finally:
        # 로컬 모드는 폴더를 잠그므로 다 쓰면 닫는다
        store.client.close()


if __name__ == "__main__":
    main()
