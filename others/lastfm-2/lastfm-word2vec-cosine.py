import pandas as pd
import random
import nltk
from scipy.stats import pearsonr
import numpy as np
from nltk.corpus import wordnet as wn
import gensim
from sklearn.metrics.pairwise import cosine_similarity
import warnings

# --- Configuração Inicial ---
warnings.filterwarnings("ignore", category=RuntimeWarning)
nltk.download('wordnet', quiet=True)
print("Bibliotecas carregadas e configuradas.")

# --- 1. PRÉ-PROCESSAMENTO DOS DADOS (LAST.FM) ---

# Nomes dos arquivos
interactions_file = 'lastfm-2/lastfm_recbole.inter_final_cortado.csv'
items_file = 'lastfm-2/lastfm_recbole-item_cut_243131.csv'

try:
    # Carrega os dados
    ratings_df = pd.read_csv(interactions_file, sep=';')
    items_df = pd.read_csv(items_file, sep=';')
    print("Arquivos de interações e itens carregados.")
except FileNotFoundError as e:
    print(f"ERRO: Arquivo não encontrado - {e.filename}. Verifique a localização dos arquivos.")
    exit()

# Filtra usuários com pelo menos 20 avaliações
user_rating_counts = ratings_df['user_id'].value_counts()
valid_users = user_rating_counts[user_rating_counts >= 20].index
filtered_ratings = ratings_df[ratings_df['user_id'].isin(valid_users)]
print(f"Filtragem concluída. {len(valid_users)} usuários válidos.")

# Define o número de faixas favoritas para o perfil e para a recomendação final
num_top_items = 10

# Encontra as N faixas favoritas de cada usuário
top_rated_items_per_user = {
    user_id: group.nlargest(num_top_items, 'rating')['track_id'].tolist()
    for user_id, group in filtered_ratings.groupby('user_id')
}

# Cria o perfil do usuário com uma amostra de tags de suas músicas favoritas
user_profiles = {}
for user_id, track_list in top_rated_items_per_user.items():
    user_items = items_df[items_df['track_id'].isin(track_list)]
    user_tags = user_items['tags'].dropna().str.split(' ').explode().tolist()
    user_profiles[user_id] = {'tags': random.sample(user_tags, k=min(20, len(user_tags)))}

# Gera o conjunto de faixas candidatas (favoritas + 100 aleatórias)
candidate_items = {}
all_track_ids = set(items_df['track_id'])
for user_id, rated_tracks in top_rated_items_per_user.items():
    rated_set = set(rated_tracks)
    available = list(all_track_ids - rated_set)
    random_sample = random.sample(available, k=min(100, len(available)))
    candidate_items[user_id] = list(rated_set) + random_sample

# --- 2. TREINAMENTO DO MODELO WORD2VEC ---

print("\nTreinando o modelo Word2Vec...")
# Trata as tags: remove nulos, converte para minúsculas e divide em listas
items_df['tags_list'] = items_df['tags'].dropna().str.lower().str.split(' ')
sentences = items_df['tags_list'].dropna().tolist()

# Treina o modelo
w2v_model = gensim.models.Word2Vec(sentences, vector_size=100, window=5, min_count=2, workers=-1, epochs=10)
print("Modelo Word2Vec treinado com sucesso.")
# Exibe palavras similares a 'rock' para verificação
try:
    print("Palavras mais similares a 'rock':", w2v_model.wv.most_similar('rock', topn=5))
except KeyError:
    print("A tag 'rock' não está no vocabulário do modelo com min_count=2.")

# --- 3. INICIALIZAÇÃO DAS MÉTRICAS ---

# Dicionários para armazenar os resultados das métricas
results = {
    "Word2Vec": {"precision": 0, "recall": 0, "mrr": 0},
    "Pearson": {"precision": 0, "recall": 0, "mrr": 0},
    "WordNet": {"precision": 0, "recall": 0, "mrr": 0}
}
all_tags_unique = items_df['tags'].dropna().str.split(' ').explode().unique()

# --- 4. LOOP DE AVALIAÇÃO ---

num_iterations = 50
print(f"\nIniciando loop de avaliação com {num_iterations} usuários aleatórios...")

for i in range(num_iterations):
    print(f"  Iteração {i+1}/{num_iterations}...", end='\r')
    target_user_id = random.choice(list(user_profiles.keys()))
    ground_truth = set(top_rated_items_per_user.get(target_user_id, []))
    if not ground_truth: continue

    # --- Abordagem 1: Word2Vec ---
    user_tags_w2v = [tag for tag in user_profiles[target_user_id]['tags'] if tag in w2v_model.wv]
    if user_tags_w2v:
        user_vector = np.mean([w2v_model.wv[tag] for tag in user_tags_w2v], axis=0).reshape(1, -1)
        
        similarities_w2v = {}
        for item_id in candidate_items[target_user_id]:
            item_tags = items_df.loc[items_df['track_id'] == item_id, 'tags_list'].values
            if len(item_tags) > 0 and isinstance(item_tags[0], list):
                item_tags_w2v = [tag for tag in item_tags[0] if tag in w2v_model.wv]
                if item_tags_w2v:
                    item_vector = np.mean([w2v_model.wv[tag] for tag in item_tags_w2v], axis=0).reshape(1, -1)
                    similarities_w2v[item_id] = cosine_similarity(user_vector, item_vector)[0][0]

        recs_w2v = sorted(similarities_w2v, key=similarities_w2v.get, reverse=True)[:num_top_items]
        
        # Calcular métricas para Word2Vec
        overlap = len(ground_truth.intersection(set(recs_w2v)))
        results["Word2Vec"]["precision"] += overlap / num_top_items
        results["Word2Vec"]["recall"] += overlap / len(ground_truth)
        for rank, item in enumerate(recs_w2v, 1):
            if item in ground_truth:
                results["Word2Vec"]["mrr"] += 1 / rank
                break

print("\nAvaliação concluída.")

# --- 5. APRESENTAÇÃO DOS RESULTADOS ---

print("\n--- Resultados Finais ---")
for method, metrics in results.items():
    if method != "Word2Vec": continue # Mostra apenas o resultado principal solicitado
    map_score = metrics["precision"] / 100
    recall_score = metrics["recall"] / 100
    mrr_score = metrics["mrr"] / 100
    print(f"\nResultados para a abordagem '{method}':")
    print(f"  - MAP (Mean Average Precision): {map_score:.3f}".replace('.',','))
    print(f"  - Recall Médio:                 {recall_score:.3f}".replace('.',','))
    print(f"  - MRR (Mean Reciprocal Rank):   {mrr_score:.3f}".replace('.',','))