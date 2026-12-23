"""8단계: 질문을 다시 써서 찾으면 점수가 오르는지, 벡터와 하이브리드에 각각 붙여 잰다."""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from langchain_core.runnables import Runnable

from evals.answers import ANSWER_KEY_PATH, Experiment, answer_items, build_searches, load_answer_key, print_results
from evals.retrieval import (
    DATASET_PATH,
    HISTORY_PATH,
    EvalItem,
    ItemResult,
    average,
    format_found,
    load_dataset,
    save_history,
)
from practice.s7_hybrid import SearchFunction, evaluate, mean_seconds
from rag.chain import PROMPT
from rag.config import get_settings
from rag.hybrid import KeywordSearch
from rag.llm import get_answer_model
from rag.loader import load_faq
from rag.rewrite import MULTI_QUERY_PROMPT, REWRITE_PROMPT, build_query_chain, expand_question, fused_search
from rag.splitter import split_by_faq
from rag.store import get_vectorstore


# ====== 실험 값 ======

# 다시 쓴 질문은 실행할 때마다 달라서 여러 번 재고 평균과 범위를 본다
RUNS = 3
BASE_SEARCHES = ("vector", "hybrid")
MAX_WORKERS = 12
HISTORY_LABELS = {
    ("vector", "rewrite"): "벡터+다시쓰기(문장 1개)",
    ("vector", "multi"): "벡터+다시쓰기",
    ("hybrid", "rewrite"): "하이브리드+다시쓰기(문장 1개)",
    ("hybrid", "multi"): "하이브리드+다시쓰기",
}
HISTORY_REASONS = {
    ("vector", "rewrite"): "일상어를 FAQ 용어로 바꾸면 낱말이 다른 질문을 찾는지 확인",
    ("vector", "multi"): "여러 표현으로 나눠 찾으면 다시 쓰기가 빗나가도 버티는지 확인",
    ("hybrid", "rewrite"): "FAQ 용어로 바꾼 문장에서는 키워드 검색이 도움이 되는지 확인",
    ("hybrid", "multi"): "여러 표현과 키워드 검색을 함께 쓰면 놓치는 문항이 더 주는지 확인",
}


# ====== 자료 모양 ======

@dataclass(frozen=True)
class RewriteMethod:
    """질문 다시 쓰기 방법 하나: 이름, 만들 문장 수, LLM 체인."""

    name: str
    count: int
    chain: Runnable

@dataclass(frozen=True)
class Combo:
    """실험할 조합 하나: 검색 방법과 다시 쓰기 방법."""

    base: str
    method: RewriteMethod


    @property
    def name(self) -> str:
        """화면과 --only에 쓰는 이름 (예: hybrid+multi)."""
        return f"{self.base}+{self.method.name}"

@dataclass(frozen=True)
class Expanded:
    """원래 질문과 다시 쓴 문장들, 그리고 다시 쓰는 데 걸린 시간."""

    queries: list[str]
    seconds: float


# ====== 준비 ======

def build_methods(model_name: str) -> list[RewriteMethod]:
    """비교할 다시 쓰기 방법 두 가지를 만든다."""
    return [
        RewriteMethod("rewrite", 1, build_query_chain(REWRITE_PROMPT, 1, model_name)),
        RewriteMethod("multi", 3, build_query_chain(MULTI_QUERY_PROMPT, 3, model_name)),
    ]

def select_combos(methods: list[RewriteMethod], only: str | None) -> list[Combo]:
    """검색 방법과 다시 쓰기 방법을 짝짓는다. only가 있으면 그 조합만 남긴다."""
    combos = [Combo(base, method) for base in BASE_SEARCHES for method in methods]
    return [combo for combo in combos if only is None or combo.name == only]

def expand(method: RewriteMethod, question: str) -> Expanded:
    """질문 하나를 다시 쓰고 걸린 시간을 잰다."""
    started = time.perf_counter()
    queries = expand_question(method.chain, question, method.count)
    return Expanded(queries, time.perf_counter() - started)

def expand_all(pool: ThreadPoolExecutor, method: RewriteMethod, items: list[EvalItem]) -> dict[str, Expanded]:
    """모든 문항을 동시에 다시 써서 질문별로 모은다."""
    questions = [item.question for item in items]
    return dict(zip(questions, pool.map(lambda question: expand(method, question), questions), strict=True))

def with_expanded(search: SearchFunction, expanded: dict[str, Expanded]) -> SearchFunction:
    """미리 다시 써 둔 문장들로 찾는 검색 함수를 만든다."""
    return lambda question, k: fused_search(search, expanded[question].queries, k)

def with_live_rewrite(search: SearchFunction, method: RewriteMethod) -> SearchFunction:
    """검색할 때마다 질문을 새로 다시 쓰는 검색 함수를 만든다."""
    return lambda question, k: fused_search(search, expand(method, question).queries, k)


# ====== 출력 ======

def print_expanded(baseline: list[ItemResult], expanded: dict[str, dict[str, Expanded]]) -> None:
    """벡터가 놓친 문항이 어떻게 다시 쓰였는지 첫 번째 실행만 보여 준다."""
    print("\n===== 벡터가 놓친 문항의 다시 쓴 질문 (1회차) =====")
    for result in baseline:
        if result.score.recall == 1:
            continue
        print(f"\n{result.item.id} {result.item.question} (정답: {', '.join(result.item.gold_faqs)})")
        print(f"  원래 검색 : {format_found(result.found)}")
        for name, by_question in expanded.items():
            print(f"  {name:<8}: {' / '.join(by_question[result.item.question].queries[1:])}")

def print_config(name: str, runs: list[list[ItemResult]], seconds: float) -> None:
    """설정 하나의 평균 점수와 회차별 점수, 정답이 빠진 문항을 출력한다."""
    totals = [average([result.score for result in results]) for results in runs]
    mean = average(totals)
    print(f"\n[{name}] Hit {mean.hit:.0%} | MRR {mean.rr:.2f} | Recall {mean.recall:.0%} | 문항당 {seconds:.2f}초")
    print("  회차별 : " + ", ".join(f"Hit {total.hit:.0%} MRR {total.rr:.2f}" for total in totals))
    for rows in zip(*runs, strict=True):
        incomplete = [row for row in rows if row.score.recall < 1]
        if incomplete:
            item = rows[0].item
            print(f"  빠짐 {len(incomplete)}/{len(rows)}회 : {item.id} {item.question} | {format_found(incomplete[0].found)}")


# ====== 검색 점수 재기 ======

def measure_retrieval(
    searches: dict[str, SearchFunction], combos: list[Combo], ks: list[int], reason: str | None
) -> None:
    """조합과 k마다 RUNS번씩 재서 출력하고, 평균을 기록판에 남긴다."""
    items = load_dataset(DATASET_PATH)
    with ThreadPoolExecutor(MAX_WORKERS) as pool:
        # 모든 조합과 k가 같은 문장으로 겨루도록 다시 쓰기는 회차마다 한 번만 한다
        methods = {combo.method.name: combo.method for combo in combos}
        expanded = {name: [expand_all(pool, method, items) for _ in range(RUNS)] for name, method in methods.items()}
        baseline = pool.submit(evaluate, searches["vector"], items, ks[0])
        futures = {
            (combo.base, combo.method.name, k): [
                pool.submit(evaluate, with_expanded(searches[combo.base], by_question), items, k)
                for by_question in expanded[combo.method.name]
            ]
            for combo in combos
            for k in ks
        }
        results = {key: [future.result() for future in runs] for key, runs in futures.items()}

    print_expanded(baseline.result(), {name: runs[0] for name, runs in expanded.items()})
    print(f"\n===== {len(items)}문항, {RUNS}회 평균 =====")
    print_config(f"vector k={ks[0]} (다시 쓰기 없음)", [baseline.result()], mean_seconds(baseline.result()))
    for (base, method_name, k), runs in results.items():
        rewrite_times = [entry.seconds for by_question in expanded[method_name] for entry in by_question.values()]
        search_seconds = sum(mean_seconds(run) for run in runs) / len(runs)
        seconds = sum(rewrite_times) / len(rewrite_times) + search_seconds
        print_config(f"{base}+{method_name} k={k}", runs, seconds)

        total = average([result.score for run in runs for result in run])
        options = f"k={k} search={base} rewrite={method_name} runs={RUNS}"
        # 기본 k로 잰 줄은 기법 이름만, k를 바꿔 잰 줄은 k까지 적는다
        label = HISTORY_LABELS[base, method_name] + ("" if k == get_settings().top_k else f" k={k}")
        why = reason or HISTORY_REASONS[base, method_name]
        save_history(HISTORY_PATH, label, len(items), options, total, seconds, why)
    print(f"\n기록 : {HISTORY_PATH}")


# ====== 답변 재기 ======

def measure_answers(
    searches: dict[str, SearchFunction], combos: list[Combo], ks: list[int], model_name: str
) -> None:
    """조합과 k마다 10문항에 답하게 하고, 정답 기준과 나란히 출력한다."""
    answer_key = load_answer_key(ANSWER_KEY_PATH)
    items = [item for item in load_dataset(DATASET_PATH) if item.id in answer_key]
    answer_chain = PROMPT | get_answer_model(model_name)
    with ThreadPoolExecutor(len(combos) * len(ks)) as pool:
        futures = {
            (combo.name, k): pool.submit(
                answer_items, with_live_rewrite(searches[combo.base], combo.method), k, answer_chain, items
            )
            for combo in combos
            for k in ks
        }
    for (name, k), future in futures.items():
        print_results(Experiment(name, k), future.result(), answer_key)


# ====== 실행 ======

def main() -> None:
    """검색 점수를 재거나, --answers를 붙이면 답변을 출력한다."""
    settings = get_settings()
    methods = build_methods(settings.model_name)
    names = [combo.name for combo in select_combos(methods, None)]
    parser = argparse.ArgumentParser(description="질문 다시 쓰기 재기")
    parser.add_argument("--answers", action="store_true", help="검색 점수 대신 10문항의 답변을 출력")
    parser.add_argument("--only", choices=names, help="이 조합만 재기 (없으면 네 조합 모두)")
    parser.add_argument("--k", type=int, nargs="+", default=[settings.top_k], help="가져올 FAQ 개수, 여러 개 가능 (기본: .env의 TOP_K)")
    parser.add_argument("--reason", help="기록 끝에 남길 기법 적용 이유")
    args = parser.parse_args()
    combos = select_combos(methods, args.only)

    keyword = KeywordSearch(split_by_faq(load_faq(settings.faq_path)))
    store = get_vectorstore(settings.faq_path, settings.qdrant_path, settings.collection, settings.embedding_model)
    try:
        searches = build_searches(store, keyword)
        if args.answers:
            measure_answers(searches, combos, args.k, settings.model_name)
        else:
            measure_retrieval(searches, combos, args.k, args.reason)
    finally:
        # 로컬 모드는 폴더를 잠그므로 다 쓰면 닫는다
        store.client.close()


if __name__ == "__main__":
    main()
