"""7단계: 벡터, 키워드, 하이브리드 검색을 같은 평가 문항으로 재서 비교한다."""

import time
from collections.abc import Callable

from langchain_core.documents import Document

from evals.retrieval import (
    DATASET_PATH,
    HISTORY_PATH,
    EvalItem,
    ItemResult,
    average,
    first_hit_rank,
    format_found,
    load_dataset,
    print_incomplete,
    print_summary,
    save_history,
    score_item,
)
from rag.chain import search_faq
from rag.config import get_settings
from rag.hybrid import KeywordSearch, category_words, hybrid_search
from rag.loader import load_faq
from rag.splitter import split_by_faq
from rag.store import get_vectorstore


# ====== 실험 값 ======

# 합치기 전에 두 검색에서 각각 가져올 FAQ 개수
FETCH_K = 10
# 낱말 자르기를 볼 문장. 앞의 둘은 FAQ의 용어 그대로, 뒤의 둘은 일상어다
TOKENIZE_EXAMPLES = ("인증서 만료 오류가 나요", "ALAB-4F가 뭐야?", "포토샵 좀 깔아 줘", "엑셀을 열었더니 정품이 아니라고 떠")
# 기준 점수(vector)는 6단계에서 기록했으므로 새로 잰 두 가지만 남긴다
HISTORY_LABELS = {"keyword": "v2-keyword-q24", "hybrid": "v2-hybrid-q24"}
HISTORY_REASONS = {
    "keyword": "벡터가 놓친 문항을 같은 낱말로 찾을 수 있는지 확인",
    "hybrid": "벡터와 키워드가 서로의 약점을 메우는지 확인",
}

SearchFunction = Callable[[str, int], list[Document]]


# ====== 평가 ======

def evaluate(search: SearchFunction, items: list[EvalItem], k: int) -> list[ItemResult]:
    """검색 함수 하나로 모든 문항을 찾고 점수와 걸린 시간을 잰다."""
    results = []
    for item in items:
        started = time.perf_counter()
        docs = search(item.question, k)
        seconds = time.perf_counter() - started

        found = [(doc.metadata["faq_id"], doc.metadata["score"]) for doc in docs]
        found_ids = [faq_id for faq_id, _ in found]
        results.append(ItemResult(
            item=item,
            found=found,
            rank=first_hit_rank(found_ids, item.gold_faqs),
            score=score_item(found_ids, item.gold_faqs),
            seconds=seconds,
        ))
    return results

def mean_seconds(results: list[ItemResult]) -> float:
    """문항당 평균 검색 시간을 낸다."""
    return sum(result.seconds for result in results) / len(results)


# ====== 출력 ======

def print_tokens(keyword: KeywordSearch) -> None:
    """사용자 사전에 넣은 낱말과, 예시 문장이 어떻게 잘리는지 출력한다."""
    print("===== 낱말 자르기 =====")
    print(f"사용자 사전 : {', '.join(sorted(category_words(keyword.chunks)))}")
    for text in TOKENIZE_EXAMPLES:
        found = [(doc.metadata["faq_id"], doc.metadata["score"]) for doc in keyword.search(text, 3)]
        print(f"\n{text}")
        print(f"  낱말 : {keyword.tokenize(text)}")
        print(f"  BM25 : {format_found(found) or '겹치는 낱말 없음'}")

def print_changes(results_by_mode: dict[str, list[ItemResult]]) -> None:
    """검색 방법에 따라 순위나 재현율이 달라진 문항만 나란히 출력한다."""
    print("\n===== 검색 방법에 따라 결과가 달라진 문항 =====")
    for rows in zip(*results_by_mode.values(), strict=True):
        if len({(row.rank, row.score.recall) for row in rows}) == 1:
            continue
        item = rows[0].item
        print(f"\n{item.id} [{item.type}] {item.question} (정답: {', '.join(item.gold_faqs)})")
        for mode, row in zip(results_by_mode, rows, strict=True):
            rank = f"{row.rank}위" if row.rank else "못 찾음"
            print(f"  {mode:<8} {rank}, recall {row.score.recall:.2f} | {format_found(row.found) or '검색 결과 없음'}")


# ====== 실행 ======

def main() -> None:
    """세 가지 검색을 차례로 재고, 점수와 달라진 문항을 출력한 뒤 기록한다."""
    settings = get_settings()
    items = load_dataset(DATASET_PATH)
    k = settings.top_k

    started = time.perf_counter()
    keyword = KeywordSearch(split_by_faq(load_faq(settings.faq_path)))
    print(f"[준비] KeywordSearch {time.perf_counter() - started:.2f}초\n")
    print_tokens(keyword)

    store = get_vectorstore(settings.faq_path, settings.qdrant_path, settings.collection, settings.embedding_model)
    searches: dict[str, SearchFunction] = {
        "vector": lambda question, k: search_faq(store, question, k),
        "keyword": keyword.search,
        "hybrid": lambda question, k: hybrid_search(store, keyword, question, k, FETCH_K),
    }
    try:
        results_by_mode = {mode: evaluate(search, items, k) for mode, search in searches.items()}
    finally:
        # 로컬 모드는 폴더를 잠그므로 다 쓰면 닫는다
        store.client.close()

    print_changes(results_by_mode)
    for mode, results in results_by_mode.items():
        print_summary(mode, results, k, mean_seconds(results))
        print_incomplete(results)

    for mode, label in HISTORY_LABELS.items():
        results = results_by_mode[mode]
        options = f"k={k} search={mode}" + (f" fetch_k={FETCH_K}" if mode == "hybrid" else "")
        total = average([result.score for result in results])
        save_history(HISTORY_PATH, label, len(results), options, total, mean_seconds(results), HISTORY_REASONS[mode])
    print(f"\n기록 : {HISTORY_PATH}")


if __name__ == "__main__":
    main()
