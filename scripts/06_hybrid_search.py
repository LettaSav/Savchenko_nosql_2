import os
import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv
from pinecone import Pinecone
from transformers import AutoTokenizer
from adapters import AutoAdapterModel
from rank_bm25 import BM25Okapi

load_dotenv()

MODEL_NAME = "allenai/specter2_base"
INDEX_NAME = "arxiv-papers"

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(INDEX_NAME)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoAdapterModel.from_pretrained(MODEL_NAME)
model.load_adapter("allenai/specter2", source="hf", load_as="specter2", set_active=True)
model.eval()

df = pd.read_parquet("data/arxiv_subset.parquet")
id_to_title = dict(zip(df['id'], df['title']))

def encode_text(text: str) -> list:
    inputs = tokenizer([text], padding=True, truncation=True, return_tensors="pt", max_length=512)
    with torch.no_grad():
        outputs = model(**inputs)
        emb = outputs.last_hidden_state[:, 0, :]
        emb = torch.nn.functional.normalize(emb, p=2, dim=1)
    return emb.numpy().flatten().tolist()

corpus_texts = [f"{row['title']} {row['abstract']}" for _, row in df.iterrows()]
tokenized_corpus = [doc.lower().split() for doc in corpus_texts]
bm25 = BM25Okapi(tokenized_corpus)
doc_ids = df['id'].tolist()

def bm25_search(query: str, top_k: int = 5):
    tokenized_query = query.lower().split()
    scores = bm25.get_scores(tokenized_query)
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [(doc_ids[idx], scores[idx]) for idx in top_indices]

def vector_search(query: str, top_k: int = 5):
    query_emb = encode_text(query)
    res = index.query(
        vector=query_emb,
        top_k=top_k,
        include_metadata=True
    )
    return [(match.metadata['arxiv_id'], match.score) for match in res.matches]

def rrf(rankings, k=60):
    scores = {}
    for ranking in rankings:
        for rank, (doc_id, _) in enumerate(ranking, 1):
            scores[doc_id] = scores.get(doc_id, 0) + 1 / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)

def hybrid_search(query: str, top_k: int = 5, k_rrf: int = 60):
    bm25_results = bm25_search(query, top_k=top_k * 2)
    vector_results = vector_search(query, top_k=top_k * 2)
    
    fused = rrf([bm25_results, vector_results], k=k_rrf)
    
    final_results = []
    for doc_id, rrf_score in fused:
        if len(final_results) >= top_k:
            break
        bm25_score = next((score for did, score in bm25_results if did == doc_id), 0.0)
        vec_score = next((score for did, score in vector_results if did == doc_id), 0.0)
        final_results.append((doc_id, rrf_score, bm25_score, vec_score))
    return final_results

def print_results(query, bm25_res, vec_res, hybrid_res):
    print(f"\n--- Query: '{query}' ---")
    
    print("\n[BM25 Top-5]")
    for rank, (doc_id, score) in enumerate(bm25_res[:5], 1):
        title = id_to_title.get(doc_id, "Unknown")[:60]
        print(f"{rank}. {title} (Score: {score:.4f})")
        
    print("\n[Vector Top-5]")
    for rank, (doc_id, score) in enumerate(vec_res[:5], 1):
        title = id_to_title.get(doc_id, "Unknown")[:60]
        print(f"{rank}. {title} (Score: {score:.4f})")
        
    print("\n[Hybrid Top-5 (RRF)]")
    for rank, (doc_id, rrf_score, bm25_score, vec_score) in enumerate(hybrid_res[:5], 1):
        title = id_to_title.get(doc_id, "Unknown")[:60]
        print(f"{rank}. {title} | RRF: {rrf_score:.4f} | BM25: {bm25_score:.4f} | Vec: {vec_score:.4f}")

queries = [
    "BERT fine-tuning",
    "Yann LeCun convolutional networks",
    "making computers understand human emotions from text"
]

for q in queries:
    bm25_res = bm25_search(q, top_k=5)
    vec_res = vector_search(q, top_k=5)
    hybrid_res = hybrid_search(q, top_k=5)
    print_results(q, bm25_res, vec_res, hybrid_res)
