import os
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
import chromadb

DATASET_NAME = "umutertugrul/turkish-medical-articles"
EMBEDDING_MODEL_NAME = "magibu/embeddingmagibu-200m"
MAX_ARTICLES = 200
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
CHROMA_DB_DIR = "./chroma_db"
COLLECTION_NAME = "medical_articles"

print("Model ve veritabanı başlatılıyor...")
embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
chroma_client = chromadb.PersistentClient(path=CHROMA_DB_DIR)

try:
    chroma_client.delete_collection(name=COLLECTION_NAME)
except:
    pass

collection = chroma_client.create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"}
)

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=["\n\n", "\n", ".", " ", ""]
)

print(f"Veri seti indiriliyor: {DATASET_NAME}")
dataset = load_dataset(DATASET_NAME, split="train")

selected_articles = dataset.select(range(min(MAX_ARTICLES, len(dataset))))

print("Vektör veritabanı oluşturuluyor...")

global_chunk_id = 0

for idx, article in enumerate(selected_articles):
    text = article.get("text", "")
    url = article.get("url", "")
    title = article.get("title", f"doc_{idx}")
    
    if not text:
        continue
        
    chunks = text_splitter.split_text(text)
    
    for chunk_idx, chunk_text in enumerate(chunks):
        chunk_vector = embedding_model.encode(chunk_text).tolist()
        
        collection.add(
            ids=[f"doc_{idx}_chunk_{chunk_idx}"],
            embeddings=[chunk_vector],
            documents=[chunk_text],
            metadatas=[{"url": url, "title": title}]
        )
        global_chunk_id += 1

print("İşlem tamamlandı.")
print(f"Kaydedilen parça sayısı: {global_chunk_id}")
