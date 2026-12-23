"""답변 재기: 검색 방법별로 10문항에 답하게 하고, 직접 채점할 수 있게 정답 기준과 나란히 출력한다."""

import argparse
import json
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.runnables import Runnable
from langchain_qdrant import QdrantVectorStore

from evals.retrieval import DATASET_PATH, EvalItem, format_found, load_dataset
from rag.chain import PROMPT, format_docs, search_faq
from rag.config import get_settings
from rag.hybrid import KeywordSearch, hybrid_search
from rag.llm import FaqAnswer, get_answer_model
from rag.loader import load_faq
from rag.splitter import split_by_faq
from rag.store import get_vectorstore


# ====== 실험 값 ======

ANSWER_KEY_PATH = Path(__file__).with_name("answer_key.jsonl")
# 하이브리드에서 합치기 전에 가져올 개수 (practice/s7_hybrid.py와 같은 값)
FETCH_K = 10

SearchFunction = Callable[[str, int], list[Document]]


# ====== 자료 모양 ======

@dataclass(frozen=True)
class Experiment:
    """실험 하나: 검색 방법과 가져올 FAQ 개수."""

    search: str
    k: int

@dataclass(frozen=True)
class AnswerResult:
    """문항 하나에 답한 결과와 걸린 시간(검색 + 답 만들기)."""

    item: EvalItem
    docs: list[Document]
    answer: FaqAnswer
    seconds: float


# ====== 준비 ======

def load_answer_key(path: Path) -> dict[str, str]:
    """문항 번호별 정답 기준을 읽는다."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {row["id"]: row["expected"] for row in rows}

def parse_experiment(text: str) -> Experiment:
    """"hybrid:3" 모양의 글을 Experiment로 바꾼다."""
    search, _, k = text.partition(":")
    if search not in ("vector", "keyword", "hybrid") or not k.isdigit() or int(k) < 1:
        raise argparse.ArgumentTypeError(f"'{text}'는 쓸 수 없습니다. vector:3, keyword:3, hybrid:3처럼 적으세요.")
    return Experiment(search=search, k=int(k))

def build_searches(store: QdrantVectorStore, keyword: KeywordSearch) -> dict[str, SearchFunction]:
    """검색 방법 이름마다 (질문, k) → FAQ 목록 함수를 만든다."""
    return {
        "vector": lambda question, k: search_faq(store, question, k),
        "keyword": keyword.search,
        "hybrid": lambda question, k: hybrid_search(store, keyword, question, k, FETCH_K),
    }


# ====== 답하기 ======

def answer_items(search: SearchFunction, k: int, answer_chain: Runnable, items: list[EvalItem]) -> list[AnswerResult]:
    """문항을 하나씩 검색하고 답하게 하며 걸린 시간을 잰다."""
    results = []
    for item in items:
        started = time.perf_counter()
        docs = search(item.question, k)
        answer = answer_chain.invoke({"context": format_docs(docs), "question": item.question})
        results.append(AnswerResult(item, docs, answer, time.perf_counter() - started))
    return results


# ====== 출력 ======

def print_results(experiment: Experiment, results: list[AnswerResult], answer_key: dict[str, str]) -> None:
    """문항마다 정답 기준, 검색된 FAQ, 실제 답을 나란히 출력한다."""
    seconds = sum(result.seconds for result in results) / len(results)
    print(f"\n===== {experiment.search} k={experiment.k} | {len(results)}문항, 평균 응답 {seconds:.2f}초 =====")
    for result in results:
        found = [(doc.metadata["faq_id"], doc.metadata["score"]) for doc in result.docs]
        print(f"\n{result.item.id} {result.item.question}")
        print(f"  기준 : {answer_key[result.item.id]}")
        print(f"  답   : {result.answer.answer}")
        print(f"  출처 : {', '.join(result.answer.sources) or '없음'} | 검색 : {format_found(found) or '검색 결과 없음'}")


# ====== 실행 ======

def main() -> None:
    """명령줄에 적은 실험들을 동시에 돌려 답을 출력한다."""
    settings = get_settings()
    parser = argparse.ArgumentParser(description="답변 재기")
    parser.add_argument(
        "experiments", nargs="*", type=parse_experiment, default=[Experiment("vector", settings.top_k)],
        help="검색방법:k (예: vector:3 hybrid:3). 없으면 지금 챗봇 설정",
    )
    experiments = parser.parse_args().experiments

    answer_key = load_answer_key(ANSWER_KEY_PATH)
    items = [item for item in load_dataset(DATASET_PATH) if item.id in answer_key]
    keyword = KeywordSearch(split_by_faq(load_faq(settings.faq_path)))
    answer_chain = PROMPT | get_answer_model(settings.model_name)

    store = get_vectorstore(settings.faq_path, settings.qdrant_path, settings.collection, settings.embedding_model)
    try:
        searches = build_searches(store, keyword)
        # 실험끼리만 동시에 돌리고, 한 실험 안에서는 한 문항씩 답해 응답 시간을 잰다
        with ThreadPoolExecutor(max_workers=len(experiments)) as pool:
            futures = [
                pool.submit(answer_items, searches[experiment.search], experiment.k, answer_chain, items)
                for experiment in experiments
            ]
            results = [future.result() for future in futures]
    finally:
        # 로컬 모드는 폴더를 잠그므로 다 쓰면 닫는다
        store.client.close()

    for experiment, experiment_results in zip(experiments, results, strict=True):
        print_results(experiment, experiment_results, answer_key)


if __name__ == "__main__":
    main()
