"""불러오기: FAQ 파일을 Document 목록으로 읽는다."""

from pathlib import Path

from langchain_core.documents import Document


# ====== 불러오기 ======

def load_faq(faq_path: Path) -> list[Document]:
    """FAQ 파일을 utf-8로 읽어 Document 하나짜리 목록으로 돌려준다."""
    text = faq_path.read_text(encoding="utf-8")
    return [Document(page_content=text, metadata={"source": str(faq_path)})]
