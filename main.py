from typing import List

def split_into_chunks(doc_file: str) -> List[str]:
    with open(doc_file, 'r') as file:
        content = file.read()
    return [chunk for chunk in content.split("\n\n")]



from sentence_transformers import SentenceTransformer

embedding_model = SentenceTransformer("shibing624/text2vec-base-chinese")

def embed_chunk(chunk: str) -> List[float]:
    embedding = embedding_model.encode(chunk, normalize_embeddings=True)
    return embedding.tolist()


import chromadb

client = chromadb.EphemeralClient()
collection = client.get_or_create_collection(name="default")

def save_embeddings(chunks: List[str], embeddings: List[List[float]]) -> None:
    for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
        collection.add(
            documents=[chunk],
            embeddings=[embedding],
            ids=[str(i)]
        )

# 召回
def retrieve(query: str, top_k: int) -> List[str]:
    query_embedding = embed_chunk(query)
    result = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )
    return result['documents'][0]

# 重排
from sentence_transformers import CrossEncoder

def rerank(query: str, retrieved_chunks: List[str], top_k: int) -> List[str]:
    cross_encoder = CrossEncoder('cross-encoder/mmarco-mMiniLMv2-L12-H384-v1')
    pairs = [(query, chunk) for chunk in retrieved_chunks]
    # 打分
    scores = cross_encoder.predict(pairs)

    scored_chunks = list(zip(retrieved_chunks, scores))
    scored_chunks.sort(key=lambda x: x[1], reverse=True)

    return [chunk for chunk, _ in scored_chunks][:top_k]

from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, HumanMessage
from dotenv import load_dotenv
import os
load_dotenv()

llm = init_chat_model(
    model="deepseek-chat",
    api_key=os.getenv("DEEPSEEK_API_KEY"),
)

if __name__ == "__main__":
    chunks = split_into_chunks("doc.md")
    # for i, chunk in enumerate(chunks):
    #     print(f"{i} {chunk}\n")

    # embedding = embed_chunk("测试内容")
    # print(len(embedding))
    # print(embedding)

    embeddings = [embed_chunk(chunk) for chunk in chunks]
    # print(len(embeddings))
    # print(len(embeddings[0]))

    save_embeddings(chunks=chunks, embeddings=embeddings)

    query = "多啦A梦使用的3个秘密道具分别是什么？"
    retrieved_chunks = retrieve(query=query, top_k=5)
    # for i, chunk in enumerate(retrieved_chunks):
    #     print(f"{i} {chunk}")

    reranked_chunks = rerank(query=query, retrieved_chunks=retrieved_chunks, top_k=3)
    # for i, chunk in enumerate(reranked_chunks):
    #     print(f"{i}, {chunk}")

    # messages = [
    #     SystemMessage(content=reranked_chunks),
    #     HumanMessage(content=query)
    # ]

    prompt = f"""
                你是一位知识助手，请根据用户的问题和下列片段生成准确的回答。
                用户问题: {query}
                相关片段:
                {"\n\n".join(reranked_chunks)}
                请基于上述内容作答，不要编造信息。
                """

    result = llm.invoke(input=prompt)

    result.pretty_print()
