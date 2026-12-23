"""6단계: 답은 만들지 않고 검색만 따로 잰다 (Hit@k, MRR, Recall@k)."""

import argparse
import csv
import json
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from langchain_qdrant import QdrantVectorStore

from rag.chain import search_faq
from rag.config import get_settings
from rag.store import get_vectorstore


# ====== 파일 ======

DATASET_PATH = Path(__file__).with_name("dataset.jsonl")
# 점수 기록판: 잴 때마다 한 줄씩 쌓인다
HISTORY_PATH = Path(__file__).with_name("history.csv")
HISTORY_HEADER = ("시각", "label", "문항 수", "설정", "hit", "mrr", "recall", "초", "기법 적용 이유")


# ====== 자료 모양 ======

@dataclass(frozen=True)
class EvalItem:
    """평가 문항 하나: 질문과 정답이 적힌 FAQ 번호."""

    id: str
    type: str
    question: str
    gold_faqs: list[str]

@dataclass(frozen=True)
class Score:
    """문항 하나의 검색 점수, 또는 여러 문항의 평균."""

    hit: float
    rr: float
    recall: float

@dataclass(frozen=True)
class ItemResult:
    """문항 하나를 검색한 결과. found는 (FAQ 번호, 유사도)를 순위대로 담는다."""

    item: EvalItem
    found: list[tuple[str, float]]
    rank: int | None
    score: Score
    seconds: float


# ====== 점수 계산 ======

def first_hit_rank(found_ids: list[str], gold_ids: list[str]) -> int | None:
    """정답 FAQ가 처음 나온 순위(1부터)를 돌려준다. 없으면 None."""
    return next((rank for rank, faq_id in enumerate(found_ids, start=1) if faq_id in gold_ids), None)

def score_item(found_ids: list[str], gold_ids: list[str]) -> Score:
    """검색된 번호와 정답 번호를 맞춰 문항 하나의 점수를 낸다."""
    rank = first_hit_rank(found_ids, gold_ids)
    return Score(
        hit=1.0 if rank else 0.0,
        rr=1 / rank if rank else 0.0,
        recall=sum(gold_id in found_ids for gold_id in gold_ids) / len(gold_ids),
    )

def average(scores: list[Score]) -> Score:
    """문항 점수의 평균을 낸다. rr의 평균이 MRR이다."""
    count = len(scores)
    return Score(
        hit=sum(score.hit for score in scores) / count,
        rr=sum(score.rr for score in scores) / count,
        recall=sum(score.recall for score in scores) / count,
    )


# ====== 평가 ======

def load_dataset(path: Path) -> list[EvalItem]:
    """한 줄에 문항 하나씩 적힌 jsonl을 읽는다."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return [EvalItem(**json.loads(line)) for line in lines if line.strip()]

def evaluate_item(store: QdrantVectorStore, item: EvalItem, k: int) -> ItemResult:
    """챗봇과 같은 검색 함수로 찾고, 점수와 걸린 시간을 잰다."""
    started = time.perf_counter()
    docs = search_faq(store, item.question, k)
    seconds = time.perf_counter() - started

    found = [(doc.metadata["faq_id"], doc.metadata["score"]) for doc in docs]
    found_ids = [faq_id for faq_id, _ in found]
    return ItemResult(
        item=item,
        found=found,
        rank=first_hit_rank(found_ids, item.gold_faqs),
        score=score_item(found_ids, item.gold_faqs),
        seconds=seconds,
    )


# ====== 출력·기록 ======

def format_found(found: list[tuple[str, float]]) -> str:
    """검색 결과를 "FAQ-201(0.6123)" 모양으로 이어 붙인다."""
    return ", ".join(f"{faq_id}({score:.4f})" for faq_id, score in found)

def print_items(results: list[ItemResult]) -> None:
    """문항마다 처음 맞힌 순위와 재현율, 검색된 FAQ 번호와 점수를 출력한다."""
    print("\n===== 문항별 결과 =====")
    for result in results:
        rank = f"{result.rank}위" if result.rank else "못 찾음"
        print(f"\n{result.item.id} [{result.item.type}] {result.item.question}")
        print(f"  정답 : {', '.join(result.item.gold_faqs)} → {rank}, recall {result.score.recall:.2f}")
        print(f"  검색 : {format_found(result.found)}")

def print_summary(label: str, results: list[ItemResult], k: int, seconds: float) -> None:
    """전체 평균과 유형별 평균을 출력한다."""
    total = average([result.score for result in results])
    print(f"\n===== [{label}] {len(results)}문항, k={k} =====")
    print(f"전체 : Hit@{k} {total.hit:.0%} | MRR {total.rr:.2f} | Recall@{k} {total.recall:.0%} | 문항당 {seconds:.2f}초")

    # dict.fromkeys는 처음 나온 순서를 지키면서 중복을 없앤다
    for item_type in dict.fromkeys(result.item.type for result in results):
        scores = [result.score for result in results if result.item.type == item_type]
        part = average(scores)
        print(f"  {item_type}({len(scores)}) : Hit {part.hit:.0%} | MRR {part.rr:.2f} | Recall {part.recall:.0%}")

def print_incomplete(results: list[ItemResult]) -> None:
    """정답을 하나라도 빠뜨린 문항과 빠진 FAQ 번호를 출력한다."""
    print("\n정답이 빠진 문항")
    incomplete = [result for result in results if result.score.recall < 1]
    if not incomplete:
        print("  없음")
    for result in incomplete:
        found_ids = [faq_id for faq_id, _ in result.found]
        missing = [gold_id for gold_id in result.item.gold_faqs if gold_id not in found_ids]
        print(f"  {result.item.id} {result.item.question} → 빠짐: {', '.join(missing)}")

def save_history(
    path: Path, label: str, count: int, options: str, score: Score, seconds: float, reason: str
) -> None:
    """점수 기록판에 적용 이유와 함께 한 줄 더한다. 파일이 없으면 제목 줄부터 쓴다."""
    is_new = not path.exists()
    # utf-8-sig: 엑셀에서 한글이 깨지지 않는다
    with path.open("a", newline="", encoding="utf-8-sig" if is_new else "utf-8") as file:
        writer = csv.writer(file)
        if is_new:
            writer.writerow(HISTORY_HEADER)
        writer.writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M"), label, count, options,
            f"{score.hit:.3f}", f"{score.rr:.3f}", f"{score.recall:.3f}", f"{seconds:.2f}", reason,
        ])


# ====== 실행 ======

def parse_args(default_k: int) -> argparse.Namespace:
    """명령줄에서 k와 기록에 붙일 이름을 받는다."""
    parser = argparse.ArgumentParser(description="검색 점수 재기")
    parser.add_argument("--k", type=int, default=default_k, help="가져올 FAQ 개수 (기본: .env의 TOP_K)")
    parser.add_argument("--label", default="vector", help="기록에 붙일 이름")
    parser.add_argument("--reason", default="", help="기록 끝에 남길 기법 적용 이유")
    return parser.parse_args()

def main() -> None:
    """평가 문항을 모두 검색해 점수를 출력하고 기록판에 남긴다."""
    settings = get_settings()
    args = parse_args(settings.top_k)
    items = load_dataset(DATASET_PATH)

    store = get_vectorstore(settings.faq_path, settings.qdrant_path, settings.collection, settings.embedding_model)
    try:
        results = [evaluate_item(store, item, args.k) for item in items]
    finally:
        # 로컬 모드는 폴더를 잠그므로 다 쓰면 닫는다
        store.client.close()

    total = average([result.score for result in results])
    seconds = sum(result.seconds for result in results) / len(results)
    print_items(results)
    print_summary(args.label, results, args.k, seconds)
    print_incomplete(results)
    save_history(HISTORY_PATH, args.label, len(results), f"k={args.k}", total, seconds, args.reason)
    print(f"\n기록 : {HISTORY_PATH}")


if __name__ == "__main__":
    main()
