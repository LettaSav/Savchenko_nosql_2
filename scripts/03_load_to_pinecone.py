# scripts/03_load_to_pinecone.py
import os
import time
import numpy as np
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

INPUT_PARQUET = "data/arxiv_subset.parquet"
INPUT_EMBEDDINGS = "embeddings/embeddings.npy"
INDEX_NAME = "arxiv-papers"
VECTOR_DIM = 768
BATCH_SIZE = 200 

# Ініціалізація клієнта
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

# 1. Створити індекс arxiv-papers у Pinecone, якщо він ще не існує, і підключитися до нього.
if INDEX_NAME not in pc.list_indexes().names():
    pc.create_index(
        name=INDEX_NAME,
        dimension=VECTOR_DIM,   
        metric="cosine",
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1"
        ),
    )
    while not pc.describe_index(INDEX_NAME).status['ready']:
        time.sleep(1)
    print("✅ Індекс готовий.")

index = pc.Index(INDEX_NAME)

#2. Завантажити дані:
df = pd.read_parquet(INPUT_PARQUET)
embeddings = np.load(INPUT_EMBEDDINGS)

df['title'] = df['title'].astype(str).str[:500]
df['abstract'] = df['abstract'].astype(str).str[:500]
df['authors'] = df['authors'].astype(str).str[:200]

#3. Підготувати дані для завантаження

batches = []
for i in range(0, len(df), BATCH_SIZE):
    batch_df = df.iloc[i : i + BATCH_SIZE]
    batch_embeddings = embeddings[i : i + BATCH_SIZE]
    
    batch_records = []
    for idx, (_, row) in enumerate(batch_df.iterrows()):
        record_id = f"paper_{i + idx}"
        
        record = {
            "id": record_id,
            "values": batch_embeddings[idx].tolist(),
            "metadata": {
                "arxiv_id": str(row["id"]),
                "title": row["title"],
                "abstract": row["abstract"],
                "authors": row["authors"],
                "year": int(row["year"]),
                "category": row["category"]
            }
        }
        batch_records.append(record)
    
    batches.append(batch_records)
#4. Завантажити дані в Pinecone батчами і показувати прогрес.
for batch in tqdm(batches, desc="Uploading batches"):
    index.upsert(vectors=batch)

stats = index.describe_index_stats()
print(f"Amount of vectors in index '{INDEX_NAME}': {stats['total_vector_count']}")


