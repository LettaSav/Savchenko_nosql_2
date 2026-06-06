import os
import time
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from transformers import AutoTokenizer
from adapters import AutoAdapterModel
from langchain_text_splitters import RecursiveCharacterTextSplitter
from typing import List

load_dotenv()

MODEL_NAME = "allenai/specter2_base"
VECTOR_DIM = 768
FIXED_SIZE_INDEX_NAME = "arxiv-chunks-fixed"
SEMANTIC_INDEX_NAME = "arxiv-chunks-semantic"

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

#  Створити окремі індекси в Pinecone для кожного типу чанків (arxiv-chunks-fixed і arxiv-chunks-semantic)
for idx_name in [FIXED_SIZE_INDEX_NAME, SEMANTIC_INDEX_NAME]:
    if idx_name not in pc.list_indexes().names():
        pc.create_index(
            name=idx_name,
            dimension=VECTOR_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1")
        )
        while not pc.describe_index(idx_name).status['ready']:
            time.sleep(1)

fixed_size_index = pc.Index(FIXED_SIZE_INDEX_NAME)
semantic_index = pc.Index(SEMANTIC_INDEX_NAME)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoAdapterModel.from_pretrained(MODEL_NAME)
model.load_adapter("allenai/specter2", source="hf", load_as="specter2", set_active=True)
model.eval()

def encode_text(text: str) -> list:
    inputs = tokenizer([text], padding=True, truncation=True, return_tensors="pt", max_length=512)
    with torch.no_grad():
        outputs = model(**inputs)
        emb = outputs.last_hidden_state[:, 0, :]
        emb = torch.nn.functional.normalize(emb, p=2, dim=1)
    return emb.numpy().flatten().tolist()

# Вибрати 30 статей із найдовшими анотаціями.
base_df = pd.read_parquet("data/arxiv_subset.parquet")
base_df['abstract_length'] = base_df['abstract'].str.split().str.len()
df = base_df.nlargest(30, 'abstract_length')

# Розбити тексти на чанки двома стратегіями: Fixed-size chunking
splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50,
    length_function=len,
    separators=["\n\n", "\n", ". ", " ", ""],
)

fixed_objects = []
print("Processing Fixed-size chunking...")
for idx, row in tqdm(df.iterrows(), total=len(df)):
    chunks = splitter.split_text(str(row['abstract']))
    
    for i, chunk in enumerate(chunks):
        emb = encode_text(chunk)
        chunk_obj = {
            "id": f"{row['id']}_fixed_{i}",
            "values": emb,
            "metadata": {
                "arxiv_id": str(row["id"]),
                "title": str(row["title"])[:500],
                "chunk_text": chunk,
                "chunk_number": int(i),
                "year": int(row["year"]),
                "category": str(row["category"])
            }
        }
        fixed_objects.append(chunk_obj)

print(f"Formed {len(fixed_objects)} fixed-size chunks.")

# Розбити тексти на чанки двома стратегіями: Semantic chunking
def semantic_chunking(text: str, threshold: float = 0.7, min_words: int = 30) -> List[str]:
    sentences = [s.strip() for s in text.replace("\n", " ").split(".") if len(s.strip()) > 10]
    if not sentences:
        return []
    
    embs = [encode_text(s) for s in sentences]
    
    chunks, current_chunk = [], [sentences[0]]
    for i in range(len(sentences) - 1):
        sim = float(np.dot(embs[i], embs[i + 1]))
        
        if sim < threshold and len(" ".join(current_chunk).split()) >= min_words:
            chunks.append(" ".join(current_chunk))
            current_chunk = [sentences[i + 1]]
        else:
            current_chunk.append(sentences[i + 1])

    if current_chunk:
        chunks.append(" ".join(current_chunk))
    return chunks

semantic_objects = []
print("Processing Semantic chunking...")

for idx, row in tqdm(df.iterrows(), total=len(df)):
    chunks = semantic_chunking(str(row['abstract']), threshold=0.7)
    
    for i, chunk in enumerate(chunks):
        emb = encode_text(chunk)
        chunk_obj = {
            "id": f"{row['id']}_semantic_{i}",
            "values": emb,
            "metadata": {
                "arxiv_id": str(row["id"]),
                "title": str(row["title"])[:500],
                "chunk_text": chunk,
                "chunk_number": int(i),
                "year": int(row["year"]),
                "category": str(row["category"])
            }
        }
        semantic_objects.append(chunk_obj)

print(f"Formed {len(semantic_objects)} semantic chunks.")

BATCH_SIZE = 100

print(f"Uploading Fixed-size chunks to {FIXED_SIZE_INDEX_NAME}...")
for i in tqdm(range(0, len(fixed_objects), BATCH_SIZE)):
    fixed_size_index.upsert(vectors=fixed_objects[i : i + BATCH_SIZE])

print(f"Uploading Semantic chunks to {SEMANTIC_INDEX_NAME}...")
for i in tqdm(range(0, len(semantic_objects), BATCH_SIZE)):
    semantic_index.upsert(vectors=semantic_objects[i : i + BATCH_SIZE])

print("All chunks successfully uploaded to Pinecone.")
def search_chunks(query_text, top_k=5):
    query_emb = encode_text(query_text)
    
    print(f"\n--- Search Query: '{query_text}' ---")
    
    print("\n[Fixed-Size Index Results]")
    res_fixed = fixed_size_index.query(vector=query_emb, top_k=top_k, include_metadata=True)
    for rank, match in enumerate(res_fixed.matches, 1):
        title = match.metadata['title'][:60]
        text_snippet = match.metadata['chunk_text'][:120]
        print(f"{rank}. Title: {title} | Text: {text_snippet}...")
        
    print("\n[Semantic Index Results]")
    res_semantic = semantic_index.query(vector=query_emb, top_k=top_k, include_metadata=True)
    for rank, match in enumerate(res_semantic.matches, 1):
        title = match.metadata['title'][:60]
        text_snippet = match.metadata['chunk_text'][:120]
        print(f"{rank}. Title: {title} | Text: {text_snippet}...")

test_queries = [
    "neural networks for image recognition",
    "reinforcement learning in robotics",
    "transformer architecture attention mechanism"
]

print("\nStarting search tests...")
for q in test_queries:
    search_chunks(q)