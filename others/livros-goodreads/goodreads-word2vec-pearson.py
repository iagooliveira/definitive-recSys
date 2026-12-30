import pandas as pd
import random
import nltk
from scipy.stats import pearsonr
import numpy as np
from nltk.corpus import wordnet as wn
import gensim
from sklearn.metrics.pairwise import cosine_similarity
import warnings

# --- 1. Configuração Inicial ---
nltk.download('wordnet', quiet=True)
warnings.filterwarnings("ignore", category=RuntimeWarning)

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

# --- 2. PRÉ-PROCESSAMENTO ---

print("Carregando base de dados...")
try:
    books_df = pd.read_csv('livros-goodreads/livros.csv')
    ratings_df = pd.read_csv('livros-goodreads/ratings_livros.csv')
    tags_df = pd.read_csv('livros-goodreads/tags_relacionadas.csv')
except FileNotFoundError as e:
    print(f"ERRO: {e}")
    exit()

books = books_df.rename(columns={'item_id': 'bookId', 'title': 'title'})
ratings = ratings_df.rename(columns={'user_id': 'userId', 'item_id': 'bookId'})
tags = tags_df.rename(columns={'user_id': 'userId', 'item_id': 'bookId', 'tag': 'tag'})
tags['tag'] = tags['tag'].astype(str).str.lower()

# --- 3. TREINAMENTO AVANÇADO DO WORD2VEC ---

print("\nTreinando Word2Vec (Otimizado)...")
# Cria sentenças (listas de tags por livro)
book_sentences = tags.groupby('bookId')['tag'].apply(list).tolist()

# CONFIGURAÇÕES OTIMIZADAS:
# sg=1: Usa Skip-gram (melhor para dados raros/tags que CBOW)
# window=10: Janela maior para capturar relações entre tags distantes na lista
# min_count=2: Ignora tags que apareceram apenas 1 vez (remove ruído/erros de digitação)
# epochs=30: Mais passadas para consolidar os vetores em datasets menores
# vector_size=300: Vetores maiores para capturar mais nuances
w2v_model = gensim.models.Word2Vec(
    book_sentences, 
    vector_size=300, 
    window=10, 
    min_count=2, 
    workers=4, 
    sg=1, 
    epochs=30,
    sample=1e-3 # Downsampling de tags muito frequentes
)
print("Modelo treinado.")

# --- 4. PREPARAÇÃO DO USUÁRIO ---

user_rating_counts = ratings['userId'].value_counts()
valid_users = user_rating_counts[user_rating_counts >= 20].index
filtered_ratings = ratings[ratings['userId'].isin(valid_users)]
print(f"Usuários válidos: {len(valid_users)}")

# Input fixo para teste rápido (pode mudar para input() se quiser)
num_top_rated = 5

top_rated_books_per_user = {}
for user_id, group in filtered_ratings.groupby('userId'):
    top_books = group.nlargest(num_top_rated, 'rating')['bookId'].tolist()
    top_rated_books_per_user[user_id] = top_books

# Mapeamento rápido
book_tags_map = tags.groupby('bookId')['tag'].apply(list).to_dict()

# Cria perfis
user_profiles = {}
for user_id in valid_users:
    favorite_books = top_rated_books_per_user.get(user_id, [])
    current_user_tags = []
    for book_id in favorite_books:
        current_user_tags.extend(book_tags_map.get(book_id, []))
    
    if current_user_tags:
        # Aumentamos a amostra para o perfil ficar mais rico
        sample_size = min(50, len(current_user_tags)) 
        selected_tags = random.sample(current_user_tags, k=sample_size)
        user_profiles[user_id] = {'tags': selected_tags}

# --- 5. AVALIAÇÃO ---

all_unique_tags = tags['tag'].unique()
all_book_ids = set(books['bookId'])
candidate_books = {}
runnable_users = list(user_profiles.keys())

# Gera candidatos
for user_id in runnable_users:
    favorites = set(top_rated_books_per_user[user_id])
    available = list(all_book_ids - favorites)
    candidate_books[user_id] = list(favorites) + random.sample(available, min(100, len(available)))

metrics = {
    "Pearson": {"precision": 0, "recall": 0, "mrr": 0},
    "Synonyms": {"precision": 0, "recall": 0, "mrr": 0},
    "Word2Vec": {"precision": 0, "recall": 0, "mrr": 0}
}

num_iterations = 50
print(f"\nIniciando avaliação com {num_iterations} iterações...")

# Caches
pearson_cache = {} 
w2v_cache = {} 

# Pré-calcula vetores Word2Vec dos LIVROS (para ganhar velocidade)
for book_id in all_book_ids:
    btags = [t for t in book_tags_map.get(book_id, []) if t in w2v_model.wv]
    if btags:
        # Normaliza os vetores antes de fazer a média (ajuda na similaridade de cosseno)
        vectors = w2v_model.wv[btags]
        vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        w2v_cache[book_id] = np.mean(vectors, axis=0)
    else:
        w2v_cache[book_id] = None

for i in range(num_iterations):
    print(f"  Iteração {i+1}/{num_iterations}...", end='\r')
    if not runnable_users: break
    target_user_id = random.choice(runnable_users)
    ground_truth = set(top_rated_books_per_user[target_user_id])
    candidates = candidate_books[target_user_id]
    
    # ---------------- ABORDAGEM 1 & 2 (PEARSON / SINÔNIMOS) ----------------
    # (Mantido igual para base de comparação, simplificado aqui para focar no W2V)
    
    user_tags_set = set(user_profiles[target_user_id]['tags'])
    user_vec_p = np.array([1 if t in user_tags_set else 0 for t in all_unique_tags])
    
    sims_p = {}
    if np.std(user_vec_p) > 0:
        for bid in candidates:
            if bid not in pearson_cache:
                btags = set(book_tags_map.get(bid, []))
                pearson_cache[bid] = np.array([1 if t in btags else 0 for t in all_unique_tags])
            
            bvec = pearson_cache[bid]
            if np.std(bvec) > 0:
                sims_p[bid] = pearsonr(user_vec_p, bvec)[0]
            else: sims_p[bid] = 0
            
    recs_p = sorted(sims_p, key=sims_p.get, reverse=True)[:num_top_rated]
    ov_p = len(ground_truth.intersection(set(recs_p)))
    metrics["Pearson"]["precision"] += ov_p / num_top_rated
    if len(ground_truth)>0: metrics["Pearson"]["recall"] += ov_p / len(ground_truth)
    for r, bid in enumerate(recs_p, 1):
        if bid in ground_truth: 
            metrics["Pearson"]["mrr"] += 1/r; break

    # Sinônimos (simplificado para rodar junto)
    exp_tags = set()
    for t in user_tags_set: exp_tags.update(get_synonyms(t))
    user_vec_s = np.array([1 if t in exp_tags else 0 for t in all_unique_tags])
    sims_s = {}
    if np.std(user_vec_s) > 0:
        for bid in candidates:
            bvec = pearson_cache[bid]
            if np.std(bvec) > 0: sims_s[bid] = pearsonr(user_vec_s, bvec)[0]
            else: sims_s[bid] = 0
    recs_s = sorted(sims_s, key=sims_s.get, reverse=True)[:num_top_rated]
    ov_s = len(ground_truth.intersection(set(recs_s)))
    metrics["Synonyms"]["precision"] += ov_s / num_top_rated
    if len(ground_truth)>0: metrics["Synonyms"]["recall"] += ov_s / len(ground_truth)
    for r, bid in enumerate(recs_s, 1):
        if bid in ground_truth: metrics["Synonyms"]["mrr"] += 1/r; break

    # ---------------- ABORDAGEM 3: WORD2VEC OTIMIZADO ----------------
    
    # Cria vetor do usuário (Média normalizada das tags do perfil)
    user_valid_tags = [t for t in user_profiles[target_user_id]['tags'] if t in w2v_model.wv]
    
    if user_valid_tags:
        # Pega os vetores das tags
        u_vectors = w2v_model.wv[user_valid_tags]
        # Normaliza antes da média (importante para não dar peso excessivo a vetores longos)
        u_vectors = u_vectors / np.linalg.norm(u_vectors, axis=1, keepdims=True)
        user_vector_w2v = np.mean(u_vectors, axis=0)
        
        sims_w2v = {}
        for book_id in candidates:
            book_vector_w2v = w2v_cache.get(book_id)
            
            if book_vector_w2v is not None:
                # Reshape para (1, -1) pois cosine_similarity espera matriz 2D
                #book_vec_reshaped = book_vector_w2v.reshape(1, -1)
                sims_w2v[book_id] = pearsonr(user_vector_w2v, book_vector_w2v)[0]
            else:
                sims_w2v[book_id] = -1 # Penaliza livros sem vetor
        
        recs_w2v = sorted(sims_w2v, key=sims_w2v.get, reverse=True)[:num_top_rated]
        
        # Métricas
        ov_w2v = len(ground_truth.intersection(set(recs_w2v)))
        metrics["Word2Vec"]["precision"] += ov_w2v / num_top_rated
        if len(ground_truth) > 0:
            metrics["Word2Vec"]["recall"] += ov_w2v / len(ground_truth)
        
        for r, bid in enumerate(recs_w2v, 1):
            if bid in ground_truth:
                metrics["Word2Vec"]["mrr"] += 1 / r
                break

print("\n\nAvaliação concluída.")

# --- RESULTADOS ---
for method in metrics:
    for m in metrics[method]:
        metrics[method][m] /= 100

print(f"\n--- Resultados Finais ---")
#print(f"1. Pearson (Tag-based):    MAP: {metrics['Pearson']['precision']:.3f} | Recall: {metrics['Pearson']['recall']:.3f} | MRR: {metrics['Pearson']['mrr']:.3f}")
#print(f"2. Sinônimos (WordNet):    MAP: {metrics['Synonyms']['precision']:.3f} | Recall: {metrics['Synonyms']['recall']:.3f} | MRR: {metrics['Synonyms']['mrr']:.3f}")
print(f"3. Word2Vec (Embeddings):  MAP: {metrics['Word2Vec']['precision']:.3f} | Recall: {metrics['Word2Vec']['recall']:.3f} | MRR: {metrics['Word2Vec']['mrr']:.3f}")