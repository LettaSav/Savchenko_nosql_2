import pandas as pd
import torch
from transformers import AutoTokenizer
from adapters import AutoAdapterModel
import numpy as np 
from tqdm import tqdm 
import os

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

model_name = "allenai/specter2_base"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoAdapterModel.from_pretrained(model_name)
model.load_adapter("allenai/specter2", source="hf", load_as="specter2", set_active=True)
model.eval()


# 1. Завантажити датасет із файлу data/arxiv_subset.parquet з використанням бібліотеки pandas.
df = pd.read_parquet("data/arxiv_subset.parquet")

print(f"Data set size: {df.shape[0]} rows, {df.shape[1]} columns")
print(f"\nColumns: {list(df.columns)}")
print(f"\nFirst 5 rows:")
print(df.head())

#2. Підготувати тексти для кодування:
df['title'] = df['title'].fillna('')
df['abstract'] = df['abstract'].fillna('')
df['text'] = df['title'] + " [SEP] " + df['abstract']
texts = df['text'].tolist()

#3. Згенерувати ембеддинги текстів за допомогою моделі allenai/specter2_base з бібліотеки sentence-transformers.
#4  Закодувати всі тексти в ембеддинги з урахуванням вимог:
batch_size = 64
all_embeddings = []

for i in tqdm(range(0, len(texts), batch_size), desc="Encoding batches"):
    batch_texts = texts[i : i + batch_size]
    
    inputs = tokenizer(batch_texts, padding=True, truncation=True, 
                       return_tensors="pt", max_length=512)
    
    with torch.no_grad():
        outputs = model(**inputs)
        batch_emb = outputs.last_hidden_state[:, 0, :] 
        batch_emb = torch.nn.functional.normalize(batch_emb, p=2, dim=1)
        
    all_embeddings.append(batch_emb.numpy())

embeddings = np.vstack(all_embeddings)

#5. Вивести в консоль
print(f"\nTotal processed texts: {embeddings.shape[0]}")
print(f"Dimensionality of the embedding vector: {embeddings.shape[1]}")
print(f"Embedding Type: {embeddings.dtype}")
print(f"First 5 components of the first embedding: {embeddings[0][:5]}")
print(f"Norm of the first embedding vector: {np.linalg.norm(embeddings[0]):.4f}")

#7. Перед збереженням переконатися, що директорія embeddings існує; за потреби створити її.
os.makedirs("embeddings", exist_ok=True)

#6. Зберегти отримані ембеддинги у файл embeddings/embeddings.npy у форматі NumPy.
np.save("embeddings/embeddings.npy", embeddings)

print(f"Embedding has been successfully saved! File size: {os.path.getsize('embeddings/embeddings.npy') / (1024*1024):.2f} MB")



