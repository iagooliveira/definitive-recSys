import pandas as pd
import random
import nltk
from scipy.stats import pearsonr
import numpy as np
from nltk.corpus import wordnet as wn
import gensim
from sklearn.metrics.pairwise import cosine_similarity
import warnings

# --- 1. Configurando wordnet ---
nltk.download('wordnet', quiet=True)
warnings.filterwarnings("ignore", category=RuntimeWarning)

# --- 2. Função de Sinônimos (WordNet) ---
def get_synonyms(word):
    synonyms = {word}
    if isinstance(word, str):
        try:
            for syn in wn.synsets(word.lower()):
                for lemma in syn.lemmas():
                    synonyms.add(lemma.name().replace('_', ' '))
        except Exception:
            pass
    return list(synonyms)

# --- 3. PRÉ-PROCESSAMENTO ---

print("Carregando base de dados de Livros...")

try:
    books_df = pd.read_csv('livros-goodreads/livros.csv')
    ratings_df = pd.read_csv('livros-goodreads/ratings_livros.csv')
    tags_df = pd.read_csv('livros-goodreads/tags_relacionadas.csv')
    print("Arquivos carregados.")
except FileNotFoundError as e:
    print(f"ERRO: Arquivo não encontrado: {e.filename}")
    exit()

# Padronização e Limpeza
books = books_df.rename(columns={'item_id': 'bookId', 'title': 'title'})
ratings = ratings_df.rename(columns={'user_id': 'userId', 'item_id': 'bookId'})
tags = tags_df.rename(columns={'user_id': 'userId', 'item_id': 'bookId', 'tag': 'tag'})
tags['tag'] = tags['tag'].astype(str).str.lower()

print(f"Total de livros: {len(books)}")
print(f"Total de tags: {len(tags)}")

# --- 5. FILTRAGEM E PERFIS ---

user_rating_counts = ratings['userId'].value_counts()
valid_users = user_rating_counts[user_rating_counts >= 20].index
filtered_ratings = ratings[ratings['userId'].isin(valid_users)]
print(f"Usuários válidos (>= 20 avaliações): {len(valid_users)}")


# --- 6. TREINAMENTO DO WORD2VEC ---

print("\nTreinando modelo Word2Vec com as tags dos livros...")
# Agrupa as tags por livro para criar as "frases"
# Ex: Livro A -> ['romance', 'love', 'drama']
book_sentences = tags.groupby('bookId')['tag'].apply(list).tolist()
print(f"Número de livros com tags para treinamento: {len(book_sentences)}")
print(f"Listas de tags de exemplo para o primeiro livro: {book_sentences[0]}")
# Treina o modelo
# vector_size=100: Dimensão do vetor
# window=5: Janela de contexto
# min_count=1: Considera todas as tags, mesmo as raras
w2v_model = gensim.models.Word2Vec(book_sentences, vector_size=100, window=5, min_count=1, workers=8, epochs=10)
print("Modelo Word2Vec treinado.")

# Input de recomendações
while True:
    try:
        n_input = input("\n Quantos livros recomendar?: ")
        num_top_rated = int(n_input)
        if num_top_rated > 0: break
    except ValueError:
        print("Digite um número inteiro válido.")

# 5.1 Identificar favoritos (Ground Truth)
top_rated_books_per_user = {}
for user_id, group in filtered_ratings.groupby('userId'):
    top_books = group.nlargest(num_top_rated, 'rating')['bookId'].tolist()
    top_rated_books_per_user[user_id] = top_books

# 5.2 Construir Perfil do Usuário
book_tags_map = tags.groupby('bookId')['tag'].apply(list).to_dict()
user_profiles = {}

for user_id in valid_users:
    favorite_books = top_rated_books_per_user.get(user_id, [])
    current_user_tags = []
    for book_id in favorite_books:
        current_user_tags.extend(book_tags_map.get(book_id, []))
    
    if current_user_tags:
        # Amostra de 20 tags para o perfil
        selected_tags = random.sample(current_user_tags, k=min(20, len(current_user_tags)))
        user_profiles[user_id] = {'tags': selected_tags}

# --- 6. PREPARAÇÃO PARA AVALIAÇÃO ---

all_unique_tags = tags['tag'].unique()
all_book_ids = set(books['bookId'])
num_random_books = 100
candidate_books = {}
runnable_users = list(user_profiles.keys())

# Gera candidatos
for user_id in runnable_users:
    favorites = set(top_rated_books_per_user[user_id])
    available = list(all_book_ids - favorites)
    sample_size = min(num_random_books, len(available))
    candidate_books[user_id] = list(favorites) + random.sample(available, sample_size)

# --- 7. LOOP DE AVALIAÇÃO ---

metrics = {
    "Pearson": {"precision": 0, "recall": 0, "mrr": 0},
    "Synonyms": {"precision": 0, "recall": 0, "mrr": 0},
    "Word2Vec": {"precision": 0, "recall": 0, "mrr": 0} # Nova métrica
}

num_iterations = 50
print(f"\nIniciando avaliação com {num_iterations} iterações...")

# Caches para otimização
pearson_item_cache = {} # Cache para vetores binários (Pearson)
w2v_item_cache = {}     # Cache para vetores densos (Word2Vec)

for i in range(num_iterations):
    print(f"  Iteração {i+1}/{num_iterations}...", end='\r')
    
    if not runnable_users: break
    target_user_id = random.choice(runnable_users)
    
    ground_truth = set(top_rated_books_per_user[target_user_id])
    candidates = candidate_books[target_user_id]
    
    # --- ABORDAGEM 1: PEARSON (TAG-BASED) ---
    user_profile_tags = set(user_profiles[target_user_id]['tags'])
    user_vector = np.array([1 if t in user_profile_tags else 0 for t in all_unique_tags])
    
    similarities_pearson = {}
    if np.std(user_vector) > 0:
        for book_id in candidates:
            if book_id not in pearson_item_cache:
                book_item_tags = set(book_tags_map.get(book_id, []))
                pearson_item_cache[book_id] = np.array([1 if t in book_item_tags else 0 for t in all_unique_tags])
            
            book_vector = pearson_item_cache[book_id]
            
            if np.std(book_vector) > 0:
                corr, _ = pearsonr(user_vector, book_vector)
                similarities_pearson[book_id] = corr if not np.isnan(corr) else 0
            else:
                similarities_pearson[book_id] = 0
    
    recs_pearson = sorted(similarities_pearson, key=similarities_pearson.get, reverse=True)[:num_top_rated]
    
    # Métricas Pearson
    overlap = len(ground_truth.intersection(set(recs_pearson)))
    metrics["Pearson"]["precision"] += overlap / num_top_rated
    if len(ground_truth) > 0: metrics["Pearson"]["recall"] += overlap / len(ground_truth)
    for rank, book_id in enumerate(recs_pearson, 1):
        if book_id in ground_truth:
            metrics["Pearson"]["mrr"] += 1 / rank
            break

    # --- ABORDAGEM 2: SINÔNIMOS (WORDNET) ---
    expanded_tags = set()
    for tag in user_profiles[target_user_id]['tags']:
        expanded_tags.update(get_synonyms(tag))
    
    user_vector_syns = np.array([1 if t in expanded_tags else 0 for t in all_unique_tags])
    similarities_syns = {}
    
    if np.std(user_vector_syns) > 0:
        for book_id in candidates:
            book_vector = pearson_item_cache[book_id] # Reutiliza cache
            if np.std(book_vector) > 0:
                corr, _ = pearsonr(user_vector_syns, book_vector)
                similarities_syns[book_id] = corr if not np.isnan(corr) else 0
            else:
                similarities_syns[book_id] = 0
                
    recs_syns = sorted(similarities_syns, key=similarities_syns.get, reverse=True)[:num_top_rated]
    
    # Métricas Sinônimos
    overlap_syns = len(ground_truth.intersection(set(recs_syns)))
    metrics["Synonyms"]["precision"] += overlap_syns / num_top_rated
    if len(ground_truth) > 0: metrics["Synonyms"]["recall"] += overlap_syns / len(ground_truth)
    for rank, book_id in enumerate(recs_syns, 1):
        if book_id in ground_truth:
            metrics["Synonyms"]["mrr"] += 1 / rank
            break

    # --- ABORDAGEM 3: WORD2VEC (EMBEDDINGS) ---
    
    # 1. Vetor do Usuário (Média dos vetores das tags do perfil)
    user_tags_w2v = [t for t in user_profiles[target_user_id]['tags'] if t in w2v_model.wv]

    if not user_tags_w2v:
        continue
    
    if user_tags_w2v:
        # Calcula a média dos vetores das tags do usuário
        user_vector_w2v = np.mean([w2v_model.wv[t] for t in user_tags_w2v], axis=0).reshape(1, -1)
        
        similarities_w2v = {}
        for book_id in candidates:
            # 2. Vetor do Livro (Média dos vetores das tags do livro)
            if book_id not in w2v_item_cache:
                book_tags = [t for t in book_tags_map.get(book_id, []) if t in w2v_model.wv]
                if book_tags:
                    w2v_item_cache[book_id] = np.mean([w2v_model.wv[t] for t in book_tags], axis=0).reshape(1, -1)
                else:
                    w2v_item_cache[book_id] = None # Sem tags válidas no modelo
            
            book_vector_w2v = w2v_item_cache[book_id]
            
            if book_vector_w2v is not None:
                # 3. Similaridade de Cosseno
                # sim = cosine_similarity(user_vector_w2v, book_vector_w2v)[0][0]
                sim = pearsonr(user_vector_w2v.flatten(), book_vector_w2v.flatten())[0]
                similarities_w2v[book_id] = sim
            else:
                similarities_w2v[book_id] = -1 # Penaliza livros sem tags conhecidas
        
        recs_w2v = sorted(similarities_w2v, key=similarities_w2v.get, reverse=True)[:num_top_rated]
        
        # Métricas Word2Vec
        overlap_w2v = len(ground_truth.intersection(set(recs_w2v)))
        metrics["Word2Vec"]["precision"] += overlap_w2v / num_top_rated
        if len(ground_truth) > 0: metrics["Word2Vec"]["recall"] += overlap_w2v / len(ground_truth)
        for rank, book_id in enumerate(recs_w2v, 1):
            if book_id in ground_truth:
                metrics["Word2Vec"]["mrr"] += 1 / rank
                break

print("\n\nAvaliação concluída.")

# --- 8. RESULTADOS FINAIS ---

print(f"\n--- Resultados Finais (Média de {num_iterations} iterações) ---")

# Normalizando as metricas
for method in metrics:
    for metric in metrics[method]:
        metrics[method][metric] /= 100

print(f"\n1. Abordagem Tag-based (Pearson):")
print(f"   MAP:    {metrics['Pearson']['precision']:.3f}".replace('.', ','))
print(f"   Recall: {metrics['Pearson']['recall']:.3f}".replace('.', ','))
print(f"   MRR:    {metrics['Pearson']['mrr']:.3f}".replace('.', ','))

print(f"\n2. Abordagem Tag-based + Sinônimos (WordNet):")
print(f"   MAP:    {metrics['Synonyms']['precision']:.3f}".replace('.', ','))
print(f"   Recall: {metrics['Synonyms']['recall']:.3f}".replace('.', ','))
print(f"   MRR:    {metrics['Synonyms']['mrr']:.3f}".replace('.', ','))

print(f"\n3. Abordagem Word2Vec (Embeddings):")
print(f"   MAP:    {metrics['Word2Vec']['precision']:.3f}".replace('.', ','))
print(f"   Recall: {metrics['Word2Vec']['recall']:.3f}".replace('.', ','))
print(f"   MRR:    {metrics['Word2Vec']['mrr']:.3f}".replace('.', ','))