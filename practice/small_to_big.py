"""small-to-big: 문장 단위로 작게 찾고 FAQ 전체를 돌려주면 점수가 오르는지 비교한다."""

import argparse
import re
from concurrent.futures import ThreadPoolExecutor

from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore

from evals.answers import ANSWER_KEY_PATH, Experiment, answer_items, build_searches, load_answer_key, print_results
from evals.retrieval import DATASET_PATH, HISTORY_PATH, average, load_dataset, save_history
from practice.s7_hybrid import FETCH_K, SearchFunction, evaluate, mean_seconds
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
from rag.config import get_settings
from rag.hybrid import KeywordSearch, rrf
from rag.llm import get_answer_model
from rag.loader import load_faq
from rag.splitter import split_by_faq
from rag.store import get_embeddings, get_vectorstore


# ====== 실험 값 ======

# 문장이 끝나는 자리. 마침표 뒤에 빈칸이 있을 때만 나눠서 메일 주소나 소수점은 잘리지 않는다
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
# 같은 FAQ의 문장이 겹쳐 나오므로, 필요한 FAQ 수의 몇 배만큼 문장을 찾을지
SENTENCES_PER_FAQ = 3
HISTORY_LABEL = "하이브리드+다시쓰기+small-to-big"
HISTORY_REASON = "문장 단위로 작게 찾으면 FAQ 전체로 찾을 때 놓친 문항이 잡히는지 확인"


# ====== 작게 찾고 크게 돌려주기 ======

def split_sentences(faq: Document) -> list[Document]:
    """FAQ 하나를 문장마다 조각으로 나누고, 뜻이 통하도록 앞에 분류와 제목을 붙인다."""
    head, _, body = faq.page_content.partition("\n")
    sentences = [sentence for sentence in SENTENCE_END.split(body.strip()) if sentence]
    return [Document(page_content=f"{head}\n{sentence}", metadata=faq.metadata) for sentence in sentences]

def build_small_to_big(faqs: list[Document], embedding_model: str) -> SearchFunction:
    """문장 조각을 메모리에 저장하고, 문장으로 찾아 FAQ 전체를 돌려주는 검색 함수를 만든다."""
    parents = {faq.metadata["faq_id"]: faq for faq in faqs}
    sentences = [sentence for faq in faqs for sentence in split_sentences(faq)]
    print(f"FAQ {len(faqs)}개 → 문장 조각 {len(sentences)}개")
    # 챗봇이 쓰는 DB는 건드리지 않도록 메모리에만 만든다
    store = QdrantVectorStore.from_documents(
        sentences, get_embeddings(embedding_model), location=":memory:", collection_name="sentences"
    )


    def search(question: str, k: int) -> list[Document]:
        """문장을 넉넉히 찾아 FAQ 번호로 묶고, FAQ 전체 k개를 돌려준다."""
        found = store.similarity_search(question, k=k * SENTENCES_PER_FAQ)
        # 순서를 지키며 같은 FAQ는 한 번만 남긴다
        faq_ids = list(dict.fromkeys(sentence.metadata["faq_id"] for sentence in found))
        return [parents[faq_id] for faq_id in faq_ids[:k]]

    return search

def with_keyword(vector: SearchFunction, keyword: KeywordSearch) -> SearchFunction:
    """벡터 쪽 검색과 키워드 검색을 RRF로 합치는 하이브리드 검색 함수를 만든다."""
    return lambda question, k: rrf([vector(question, FETCH_K), keyword.search(question, FETCH_K)])[:k]


# ====== 검색 점수 재기 ======

def measure_retrieval(before: SearchFunction, after: SearchFunction, multi: RewriteMethod, k: int) -> None:
    """같은 다시 쓴 질문으로 적용 전후를 RUNS번씩 재고, 적용한 쪽을 기록한다."""
    items = load_dataset(DATASET_PATH)
    with ThreadPoolExecutor(MAX_WORKERS) as pool:
        expanded = [expand_all(pool, multi, items) for _ in range(RUNS)]
        futures = {
            name: [pool.submit(evaluate, with_expanded(search, by_question), items, k) for by_question in expanded]
            for name, search in (("before", before), ("after", after))
        }
        results = {name: [future.result() for future in runs] for name, runs in futures.items()}

    rewrite_times = [entry.seconds for by_question in expanded for entry in by_question.values()]
    rewrite_seconds = sum(rewrite_times) / len(rewrite_times)
    seconds = {
        name: rewrite_seconds + sum(mean_seconds(run) for run in runs) / len(runs) for name, runs in results.items()
    }

    print(f"\n===== {len(items)}문항, k={k}, {RUNS}회 평균 =====")
    print_config("hybrid+multi (FAQ 단위로 찾기)", results["before"], seconds["before"])
    print_config("hybrid+multi + small-to-big (문장 단위로 찾기)", results["after"], seconds["after"])

    total = average([result.score for run in results["after"] for result in run])
    options = f"k={k} search=hybrid rewrite=multi small_to_big=sentence runs={RUNS}"
    save_history(HISTORY_PATH, HISTORY_LABEL, len(items), options, total, seconds["after"], HISTORY_REASON)
    print(f"\n기록 : {HISTORY_PATH}")


# ====== 답변 재기 ======

def measure_answers(search: SearchFunction, multi: RewriteMethod, k: int, model_name: str) -> None:
    """small-to-big을 붙인 검색으로 10문항에 답하게 하고, 정답 기준과 나란히 출력한다."""
    answer_key = load_answer_key(ANSWER_KEY_PATH)
    items = [item for item in load_dataset(DATASET_PATH) if item.id in answer_key]
    results = answer_items(with_live_rewrite(search, multi), k, PROMPT | get_answer_model(model_name), items)
    print_results(Experiment("hybrid+multi+small-to-big", k), results, answer_key)


# ====== 실행 ======

def main() -> None:
    """검색 점수를 재거나, --answers를 붙이면 답변을 출력한다."""
    settings = get_settings()
    parser = argparse.ArgumentParser(description="small-to-big 재기")
    parser.add_argument("--answers", action="store_true", help="검색 점수 대신 10문항의 답변을 출력")
    args = parser.parse_args()

    multi = next(method for method in build_methods(settings.model_name) if method.name == "multi")
    faqs = split_by_faq(load_faq(settings.faq_path))
    keyword = KeywordSearch(faqs)
    small_to_big = with_keyword(build_small_to_big(faqs, settings.embedding_model), keyword)
    if args.answers:
        measure_answers(small_to_big, multi, settings.top_k, settings.model_name)
        return

    store = get_vectorstore(settings.faq_path, settings.qdrant_path, settings.collection, settings.embedding_model)
    try:
        measure_retrieval(build_searches(store, keyword)["hybrid"], small_to_big, multi, settings.top_k)
    finally:
        # 로컬 모드는 폴더를 잠그므로 다 쓰면 닫는다
        store.client.close()


if __name__ == "__main__":
    main()
