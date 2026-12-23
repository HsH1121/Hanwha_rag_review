"""벡터 DB: FAQ 청크를 임베딩해 Qdrant 로컬 모드에 저장하고 다시 연다."""

import uuid
from pathlib import Path

from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from rag.loader import load_faq
from rag.splitter import split_by_faq


# ====== id 규칙 ======

# FAQ 번호로 항상 같은 UUID를 만들기 위한 이름공간 (Qdrant id는 숫자나 UUID만 된다)
FAQ_ID_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "rag_review/helpdesk_faq")


# ====== 임베딩 ======

def get_embeddings(model_name: str) -> OpenAIEmbeddings:
    """저장과 검색에 함께 쓰는 임베딩 모델을 만든다."""
    return OpenAIEmbeddings(model=model_name, check_embedding_ctx_length=False)

def faq_point_id(faq_id: str) -> str:
    """FAQ 번호로 항상 같은 UUID 문자열을 만든다."""
    return str(uuid.uuid5(FAQ_ID_NAMESPACE, faq_id))


# ====== 저장·열기 ======

def build_vectorstore(faq_path: Path, qdrant_path: Path, collection: str, embedding_model: str) -> QdrantVectorStore:
    """FAQ를 읽고 자르고 임베딩해서 Qdrant 컬렉션에 저장한다."""
    chunks = split_by_faq(load_faq(faq_path))
    ids = [faq_point_id(chunk.metadata["faq_id"]) for chunk in chunks]
    # 같은 id는 덮어쓰기(upsert)라서 다시 실행해도 중복 저장되지 않는다
    return QdrantVectorStore.from_documents(
        chunks,
        get_embeddings(embedding_model),
        path=str(qdrant_path),
        collection_name=collection,
        ids=ids,
    )

def get_vectorstore(faq_path: Path, qdrant_path: Path, collection: str, embedding_model: str) -> QdrantVectorStore:
    """컬렉션이 있고 비어 있지 않으면 열기만 하고, 아니면 새로 만든다."""
    client = QdrantClient(path=str(qdrant_path))
    if client.collection_exists(collection) and client.count(collection).count > 0:
        return QdrantVectorStore(client=client, collection_name=collection, embedding=get_embeddings(embedding_model))

    # 로컬 모드는 한 폴더를 클라이언트 하나만 열 수 있어서, 새로 만들기 전에 닫는다
    client.close()
    return build_vectorstore(faq_path, qdrant_path, collection, embedding_model)
