import chromadb
from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL_NAME = "magibu/embeddingmagibu-200m"
CHROMA_DB_DIR = "./chroma_db"
COLLECTION_NAME = "medical_articles"
SIMILARITY_THRESHOLD = 0.55 

embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
chroma_client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
collection = chroma_client.get_collection(name=COLLECTION_NAME)

positive_questions = [
    "Tip 2 diyabet tedavisinde kullanılan yaygın yöntemler nelerdir?",
    "Hipertansiyon hastalarının dikkat etmesi gereken beslenme kuralları nelerdir?",
    "MR çekimi öncesi hastaların yapması gereken hazırlıklar nelerdir?",
    "Covid-19 virüsünün kuluçka süresi ortalama kaç gündür?",
    "Meme kanserinde erken teşhisin önemi nedir?",
    "Astım krizinde ilk müdahale nasıl yapılmalıdır?",
    "Anestezi komplikasyonları neler olabilir?",
    "Kan tahlilinde CRP yüksekliği ne anlama gelir?",
    "Fizik tedavi ve rehabilitasyon süreçleri ne kadar sürer?",
    "Lösemi tedavisinde kemik iliği naklinin başarı oranı nedir?",
    "Böbrek taşı oluşumunu engellemek için ne kadar su içilmelidir?",
    "Kalp krizinin (Miyokard Enfarktüsü) en belirgin semptomları nelerdir?",
    "Apandisit patlaması durumunda hangi cerrahi yöntemler uygulanır?",
    "Tiroid bezi az çalıştığında (Hipotiroidi) vücutta ne gibi değişiklikler olur?",
    "D vitamini eksikliği kemik sağlığını nasıl etkiler?",
    "Mide ülserine neden olan faktörler nelerdir?",
    "Obezite cerrahisi kimlere uygulanır?",
    "Çocuklarda yüksek ateş durumunda ne zaman acile başvurulmalıdır?",
    "Göz tansiyonu (Glokom) belirtileri nelerdir?",
    "Skolyoz hastalığının ilerlemesini durdurmak için hangi yöntemler kullanılır?"
]

negative_questions = [
    "Dizel araçlarda partikül filtresi nasıl temizlenir?",
    "Mars'ta su bulunması dünyadaki yaşamı nasıl etkiler?",
    "Kripto paralar 2026 yılında ne kadar yükselecek?",
    "Fenerbahçe'nin son transferleri kimlerdir?",
    "Makarna haşlarken suya neden yağ konulmaz?",
    "Kurgusal Zorgon virüsü insanlara nasıl bulaşır?",
    "Star Wars evreninde ışın kılıcı nasıl yapılır?",
    "E-ticaret sitesi kurarken hangi altyapıyı kullanmalıyım?",
    "Evdeki orkide çiçeğinin yaprakları neden sararır?",
    "Fransız İhtilali'nin Avrupa'ya siyasi etkileri nelerdir?"
]

test_questions = positive_questions + negative_questions

true_positives = 0
true_negatives = 0

for i, question in enumerate(test_questions):
    is_positive_set = i < 20
    
    question_vector = embedding_model.encode(question).tolist()
    
    results = collection.query(
        query_embeddings=[question_vector],
        n_results=1
    )
    
    best_distance = results['distances'][0][0] if results['distances'][0] else 1.0
    cosine_similarity = 1.0 - best_distance
    
    if cosine_similarity >= SIMILARITY_THRESHOLD:
        answer = results['documents'][0][0]
        url = results['metadatas'][0][0].get('url', '')
        status = "FOUND"
        if is_positive_set:
            true_positives += 1
    else:
        answer = "Bu sorunun cevabı dokümanlarımda yer almamaktadır."
        url = "N/A"
        status = "FILTERED"
        if not is_positive_set:
            true_negatives += 1
            
    print(f"Q{i+1}: {question}")
    print(f"Target: {'Positive' if is_positive_set else 'Negative'} | Score: {cosine_similarity:.4f} | Status: {status}")
    print(f"Result: {answer[:150]}...\n")
    
print(f"True Positives: {true_positives}/20")
print(f"True Negatives: {true_negatives}/10")
