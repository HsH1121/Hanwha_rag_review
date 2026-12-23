"""1단계: FAQ를 불러오고, 재귀 분할과 FAQ 단위 분할의 결과를 나란히 본다."""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag.config import get_settings
from rag.loader import load_faq
from rag.splitter import split_by_faq


# ====== 분할 설정 ======

CHUNK_SIZE = 300
CHUNK_OVERLAP = 50
# 내용을 볼 청크 번호 (1부터 센다)
SHOW_CHUNKS = (4, 5)
# metadata를 볼 앞쪽 청크 개수
SHOW_METADATA = 3


# ====== 출력 ======

def print_docs(docs: list[Document]) -> None:
    """불러온 Document의 개수, 글자 수, metadata를 출력한다."""
    print(f"[불러오기] Document 개수 : {len(docs)}")
    for i, doc in enumerate(docs, start=1):
        print(f"  #{i} 글자 수 : {len(doc.page_content)}")
        print(f"  #{i} metadata : {doc.metadata}")

def print_summary(chunks: list[Document], metadata_count: int) -> None:
    """청크 개수, 가장 긴 청크의 글자 수, 앞쪽 청크의 metadata를 출력한다."""
    longest = max(chunks, key=lambda chunk: len(chunk.page_content))
    print(f"  청크 개수        : {len(chunks)}")
    print(f"  가장 긴 청크     : {len(longest.page_content)}자 ({chunks.index(longest) + 1}번째)")
    for i, chunk in enumerate(chunks[:metadata_count], start=1):
        print(f"  #{i} metadata    : {chunk.metadata}")

def print_chunks(chunks: list[Document], numbers: tuple[int, ...]) -> None:
    """지정한 번호의 청크 내용을 출력한다."""
    for number in numbers:
        chunk = chunks[number - 1]
        # 청크의 시작과 끝이 잘 보이도록 위아래에 구분선을 둔다
        print(f"\n----- {number}번째 청크 ({len(chunk.page_content)}자) -----")
        print(chunk.page_content)
        print("-" * 40)


# ====== 실행 ======

def main() -> None:
    """FAQ를 불러와 두 가지 방법으로 자르고, 결과를 차례로 출력한다."""
    settings = get_settings()
    docs = load_faq(settings.faq_path)
    print_docs(docs)

    # 흔한 방법: 글자 수 기준 재귀 분할
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = splitter.split_documents(docs)
    print(f"\n[재귀 분할] chunk_size={CHUNK_SIZE}, chunk_overlap={CHUNK_OVERLAP}")
    print_summary(chunks, SHOW_METADATA)
    print_chunks(chunks, SHOW_CHUNKS)

    # 이 문서에 맞춘 방법: FAQ 하나 = 청크 하나
    faq_chunks = split_by_faq(docs)
    print("\n[FAQ 단위 분할] split_by_faq()")
    print_summary(faq_chunks, SHOW_METADATA)


if __name__ == "__main__":
    main()
