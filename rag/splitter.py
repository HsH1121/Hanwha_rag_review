"""쪼개기: FAQ 문서를 FAQ 하나당 청크 하나로 자른다."""

import re

from langchain_core.documents import Document


# ====== 문서 구조 패턴 ======

# 분류 제목 줄 (예: ## VPN·원격근무)
CATEGORY_PATTERN = re.compile(r"^## (?P<category>.+)$")
# FAQ 제목 줄 (예: ### FAQ-201 VPN 프로그램은 어떻게 설치하나요?)
FAQ_PATTERN = re.compile(r"^### (?P<faq_id>FAQ-\d+) (?P<title>.+)$")


# ====== 쪼개기 ======

def split_by_faq(docs: list[Document]) -> list[Document]:
    """Document마다 FAQ 단위로 잘라 청크 목록 하나로 돌려준다."""
    chunks = []
    for doc in docs:
        chunks.extend(_split_text(doc.page_content, doc.metadata["source"]))
    return chunks

def _split_text(text: str, source: str) -> list[Document]:
    """글을 한 줄씩 읽으며 FAQ 제목 줄마다 새 청크를 연다."""
    chunks = []
    category = ""
    metadata = None
    lines = []
    for line in text.splitlines():
        category_match = CATEGORY_PATTERN.match(line)
        faq_match = FAQ_PATTERN.match(line)

        # 분류 제목이나 다음 FAQ 제목을 만나면 모으던 FAQ를 닫는다
        if (category_match or faq_match) and metadata:
            chunks.append(_to_document(lines, metadata))
            metadata = None

        if category_match:
            category = category_match["category"].strip()
        elif faq_match:
            metadata = {
                "faq_id": faq_match["faq_id"],
                "title": faq_match["title"].strip(),
                "category": category,
                "source": source,
            }
            lines = [line]
        elif metadata:
            lines.append(line)
        # 모으는 FAQ가 없을 때의 줄(머리말, 분류 제목 뒤 빈 줄)은 버린다

    if metadata:
        chunks.append(_to_document(lines, metadata))
    return chunks

def _to_document(lines: list[str], metadata: dict[str, str]) -> Document:
    """모은 줄을 잇고 앞에 [분류]를 붙여 청크 Document 하나로 만든다."""
    # 분류 이름도 임베딩에 들어가도록 내용 맨 앞에 붙인다
    content = f"[{metadata['category']}] " + "\n".join(lines).strip()
    return Document(page_content=content, metadata=metadata)
