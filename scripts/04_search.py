# scripts/04_search.py
import os
import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv
from pinecone import Pinecone
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoTokenizer
from adapters import AutoAdapterModel

load_dotenv()

INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
TOP_K = 5

#1. Підключитися до індексу arxiv-papers у Pinecone і завантажити модель allenai/specter2_base.
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(INDEX_NAME)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoAdapterModel.from_pretrained(MODEL_NAME)
model.load_adapter("allenai/specter2", source="hf", load_as="specter2", set_active=True)
model.eval()

df = pd.read_parquet("data/arxiv_subset.parquet")


#2. Реалізувати функцію кодування запиту в ембеддинг.
def encode_query(text: str) -> np.ndarray:
    inputs = tokenizer([text], padding=True, truncation=True, 
                       return_tensors="pt", max_length=512)
    with torch.no_grad():
        outputs = model(**inputs)
        emb = outputs.last_hidden_state[:, 0, :]
        emb = torch.nn.functional.normalize(emb, p=2, dim=1)
    return emb.numpy().flatten()

#3. Виконати чистий семантичний пошук
query ="teaching machines to recognize objects in pictures"
query_vector = encode_query(query).tolist()

results = index.query(
    vector=query_vector,
    top_k=TOP_K,
    include_metadata=True
)

print(f"{'#':<3} {'Score':<8} {'Year':<6} {'Category':<10} {'Title'}")
print("-" * 90)
for rank, match in enumerate(results.matches, 1):
    meta = match.metadata
    abstract_snippet = meta['abstract'][:60].replace('\n', ' ') + "..." 

    print(f"{rank:<3} {match.score:<8.4f} {meta['year']:<6} {meta['category']:<10} {meta['title'][:50]}")
    print(f"    Abstract: {abstract_snippet}\n")

#4. Виконати пошук з фільтрацією
filter_query="reinforcement learning"
filter_query_vector = encode_query(filter_query).tolist()
a_filter = index.query(
    vector=filter_query_vector,
    top_k=TOP_K,
    include_metadata=True,
    filter={
        "$and": [
            {"category": {"$eq": "cs.LG"}},
            {"year": {"$gte": 2021}},
        ]
    },
)

b_filter = index.query(
    vector=filter_query_vector,
    top_k=TOP_K,
    include_metadata=True,
    filter={
            "year": {"$lte": 2015}
    },
)


print(f"Query for the last 5 years with category 'cs.LG': '{filter_query}'\n")
for match in a_filter.matches:
    print(f"ID:{match.id} | Score:{match.score:.4f}")
    print(f"  Title:{match.metadata['title']}")
    print(f"  Year:{match.metadata['year']}")
    print()

print(f"Query for the articles before 2015': '{filter_query}'\n")
for match in b_filter.matches:
    print(f"ID:{match.id} | Score:{match.score:.4f}")
    print(f"  Title:{match.metadata['title']}")
    print(f"  Year:{match.metadata['year']}")
    print()

#5. Порівняти різні метрики схожості на локальних ембеддингах
local_embeddings = np.load("embeddings/embeddings.npy")
query_vec_np = encode_query(query) 

cosine_scores = np.dot(local_embeddings, query_vec_np) 

dot_scores = np.dot(local_embeddings, query_vec_np)

l2_scores = np.linalg.norm(local_embeddings - query_vec_np, axis=1)


top5_cosine_idx = np.argsort(cosine_scores)[::-1][:TOP_K] 
top5_dot_idx    = np.argsort(dot_scores)[::-1][:TOP_K]   
top5_l2_idx     = np.argsort(l2_scores)[:TOP_K] 
   
print(f"\nTop-5 for Cosine Similarity:")
for idx in top5_cosine_idx:
    print(f"  [{df.iloc[idx]['year']}] {df.iloc[idx]['title'][:60]} (Score: {cosine_scores[idx]:.4f})")

print(f"\nTop-5 for Dot Product:")
for idx in top5_dot_idx:
    print(f"  [{df.iloc[idx]['year']}] {df.iloc[idx]['title'][:60]} (Score: {dot_scores[idx]:.4f})")

print(f"\nTop-5 for L2 Distance (lower = better):")
for idx in top5_l2_idx:
    print(f"  [{df.iloc[idx]['year']}] {df.iloc[idx]['title'][:60]} (Dist: {l2_scores[idx]:.4f})")


