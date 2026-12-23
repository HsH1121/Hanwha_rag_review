"""하이브리드 검색: 낱말로 찾은 결과(BM25)와 뜻으로 찾은 결과(벡터)를 순위로 합친다(RRF)."""

import re

from kiwipiepy import Kiwi
from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore
from rank_bm25 import BM25Okapi


# ====== 상수 ======

# 뜻이 있는 말만 남긴다: 명사, 대명사, 동사, 형용사, 어근, 영어, 숫자, 한자 (조사·어미는 버린다)
KEEP_TAGS = ("NN", "NP", "VV", "VA", "XR", "SL", "SN", "SH")
# RRF 공식의 상수. 크게 둘수록 1위와 2위의 점수 차이가 작아진다 (보통 60을 쓴다)
RRF_C = 60


# ====== 공통 ======

def with_score(doc: Document, score: float) -> Document:
    """원본은 그대로 두고, metadata에 점수를 담은 사본을 만든다."""
    return Document(page_content=doc.page_content, metadata={**doc.metadata, "score": score})

def category_words(chunks: list[Document]) -> set[str]:
    """분류 이름을 빈칸과 가운뎃점에서 잘라 사용자 사전에 넣을 낱말을 뽑는다."""
    return {
        word
        for chunk in chunks
        for word in re.split(r"[\s·]+", chunk.metadata["category"])
        if len(word) >= 2
    }


# ====== 키워드 검색 ======

class KeywordSearch:
    """Kiwi로 낱말을 자르고 BM25로 점수를 매기는 키워드 검색."""

    def __init__(self, chunks: list[Document]) -> None:
        """청크를 모두 낱말로 잘라 BM25 색인을 메모리에 만든다."""
        self.chunks = chunks
        self.kiwi = Kiwi()
        # 같은 낱말이 문장마다 다르게 잘리지 않도록 분류 이름을 한 덩어리로 등록한다
        for word in sorted(category_words(chunks)):
            self.kiwi.add_user_word(word, "NNG")
        self.bm25 = BM25Okapi([self.tokenize(chunk.page_content) for chunk in chunks])

    def tokenize(self, text: str) -> list[str]:
        """글을 형태소로 잘라 뜻이 있는 낱말만 소문자로 돌려준다."""
        return [token.form.lower() for token in self.kiwi.tokenize(text) if token.tag.startswith(KEEP_TAGS)]

    def search(self, question: str, k: int) -> list[Document]:
        """BM25 점수가 높은 FAQ를 최대 k개 돌려준다. 겹치는 낱말이 없으면 빈 목록이다."""
        # 질문도 저장할 때와 같은 방법으로 잘라야 낱말이 맞는다
        scores = self.bm25.get_scores(self.tokenize(question))
        order = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)[:k]
        return [with_score(self.chunks[index], float(scores[index])) for index in order if scores[index] > 0]


# ====== 순위 합치기 ======

def rrf(rankings: list[list[Document]]) -> list[Document]:
    """여러 순위 목록을 FAQ 번호 기준으로 합친다. 점수 = Σ 1 / (RRF_C + 순위)"""
    scores: dict[str, float] = {}
    docs: dict[str, Document] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            faq_id = doc.metadata["faq_id"]
            scores[faq_id] = scores.get(faq_id, 0.0) + 1 / (RRF_C + rank)
            docs.setdefault(faq_id, doc)

    # 점수가 같으면 먼저 넣은 목록의 FAQ가 앞에 온다
    order = sorted(scores, key=scores.get, reverse=True)
    return [with_score(docs[faq_id], scores[faq_id]) for faq_id in order]


# ====== 하이브리드 검색 ======

def hybrid_search(
    store: QdrantVectorStore, keyword: KeywordSearch, question: str, k: int, fetch_k: int
) -> list[Document]:
    """벡터와 키워드로 fetch_k개씩 찾아 RRF로 합치고 앞의 k개를 돌려준다."""
    vector_docs = store.similarity_search(question, k=fetch_k)
    keyword_docs = keyword.search(question, k=fetch_k)
    return rrf([vector_docs, keyword_docs])[:k]
