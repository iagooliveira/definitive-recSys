import pandas as pd
import random
import nltk
from scipy.stats import pearsonr
import numpy as np
from nltk.corpus import wordnet as wn
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import torch
import warnings

# --- 1. CONFIGURAÇÃO INICIAL ---

nltk.download('wordnet', quiet=True)
warnings.filterwarnings("ignore", category=RuntimeWarning)

# Verifica se há uma GPU disponível
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Usando dispositivo: {device}")

# --- 2. PRÉ-PROCESSAMENTO (DATASET LAST.FM) ---

# Nomes dos arquivos de entrada
interactions_file = 'lastfm/lastfm_recbole.inter_final_cortado.csv'
items_file = 'lastfm/lastfm_recbole-item_cut_243131.csv'

try:
    # Carrega os arquivos .inter e .item, especificando o separador
    ratings = pd.read_csv(interactions_file, sep=';')
    items = pd.read_csv(items_file, sep=';')
    print("Arquivos de interações e itens (Last.fm) carregados.")
except FileNotFoundError as e:
    print(f"ERRO: Arquivo não encontrado - {e.filename}. Verifique se os arquivos estão na mesma pasta.")
    exit()

# Renomeia colunas para manter consistência com o código original
ratings.rename(columns={'user_id': 'userId', 'track_id': 'movieId'}, inplace=True)
items.rename(columns={'track_id': 'movieId'}, inplace=True)

# Limpa os dados de tags para o BERT (strings vazias ou nulas)
items['tags'] = items['tags'].fillna('').str.lower()

print(f"Número de faixas no dataset: {items.shape[0]}")

num_top_rated_items = int(input("Pressione Enter para continuar com NUM_TOP_RATED = 0.5...", ))
print(f"NUM_TOP_RATED definido como: {num_top_rated_items}")

# Filtra usuários com pelo menos 20 avaliações
user_rating_counts = ratings['userId'].value_counts()
valid_users = user_rating_counts[user_rating_counts >= 20].index
filtered_ratings = ratings[ratings['userId'].isin(valid_users)]
print(f"Usuários filtrados: {len(valid_users)} válidos.")

# Define o número de itens favoritos para o perfil e para a recomendação
#num_top_rated_items = 10

# Encontra as N faixas favoritas de cada usuário
top_rated_movies_per_user = {}
for user_id, user_group in filtered_ratings.groupby('userId'):
    top_rated_items = user_group.nlargest(num_top_rated_items, 'rating')['movieId']
    top_rated_movies_per_user[user_id] = top_rated_items.tolist()

# Extrai tags para os perfis dos usuários
user_tags_map = {}
for user_id, movie_list in top_rated_movies_per_user.items():
    tags_strings = items[items['movieId'].isin(movie_list)]['tags'].dropna().tolist()
    # Divide todas as strings de tags em uma única lista de palavras
    all_tags_list = ' '.join(tags_strings).split(' ')
    user_tags_map[user_id] = [tag for tag in all_tags_list if tag] # Remove strings vazias

# Gera perfis de usuário (apenas tags)
user_profiles = {}
for user_id in valid_users:
    all_tags = user_tags_map.get(user_id, [])
    selected_tags = random.sample(all_tags, k=min(20, len(all_tags)))
    user_profiles[user_id] = {'tags': selected_tags} # Gêneros removidos

# Gera o conjunto de itens candidatos (favoritos + 100 aleatórios)
num_random_movies = 100
candidate_movies = {}
all_movie_ids = set(items['movieId'])

for user_id, user_rated_movies in top_rated_movies_per_user.items():
    user_rated_movies_set = set(user_rated_movies)
    available_movies = list(all_movie_ids - user_rated_movies_set)
    num_samples = min(num_random_movies, len(available_movies))
    random_movies = random.sample(available_movies, num_samples)
    candidate_movies[user_id] = list(user_rated_movies) + random_movies

# --- 3. PREPARAÇÃO DOS MODELOS E VETORES ---

# Carrega o modelo BERT
print("Carregando modelo BERT (SentenceTransformer)...")
model_bert = SentenceTransformer('all-MiniLM-L6-v2', device=device)

# Prepara dados para Pearson e WordNet
print("Criando vocabulário global de tags para Pearson/WordNet...")
# .explode() transforma a lista de tags de cada linha em linhas separadas
all_unique_tags = items['tags'].str.split(' ').explode().unique()
all_unique_tags = [tag for tag in all_unique_tags if tag] # Limpa strings vazias
print(f"Vocabulário criado com {len(all_unique_tags)} tags únicas.")

# Pré-calcula os perfis (conjuntos de tags) dos itens para Pearson/WordNet
items['tags_set'] = items['tags'].str.split(' ').apply(set)
movie_tags_set_map = items.set_index('movieId')['tags_set']

# Pré-calcula os perfis (strings de tags) dos itens para BERT
movie_id_to_tags_string = items.set_index('movieId')['tags']

# --- 4. INICIALIZAÇÃO DAS MÉTRICAS ---
precision_bert, recall_bert, f1_total_bert, mrr_bert_total = 0, 0, 0, 0
precision_pearson, precision_syns = 0, 0

# --- 5. LOOP DE AVALIAÇÃO ---

num_iterations = 50
print(f"Iniciando loop de avaliação com {num_iterations} iterações...")

for i in range(num_iterations):
    print(f"  Iteração {i+1}/{num_iterations}...", end='\r')
    target_user_id = random.choice(valid_users)
    
    # Conjunto verdade (ground truth)
    top_rated_movies = set(top_rated_movies_per_user.get(target_user_id, []))
    if not top_rated_movies or target_user_id not in user_profiles:
        continue

    # --- Abordagem 1: Pearson (Tag-based) ---
    user_tags_set = set(user_profiles[target_user_id]['tags'])
    user_profile_vector = [int(tag in user_tags_set) for tag in all_unique_tags]
    
    movie_profiles = {}
    for movie_id in candidate_movies[target_user_id]:
        movie_tags = movie_tags_set_map.get(movie_id, set())
        movie_profiles[movie_id] = [int(tag in movie_tags) for tag in all_unique_tags]

    similarities_pearson = {}
    user_profile_array = np.array(user_profile_vector)
    if np.std(user_profile_array) > 0: # Verifica variância
        for movie_id, movie_profile in movie_profiles.items():
            movie_profile_array = np.array(movie_profile)
            if np.std(movie_profile_array) > 0:
                corr, _ = pearsonr(user_profile_array, movie_profile_array)
                similarities_pearson[movie_id] = corr if not np.isnan(corr) else 0
            else:
                similarities_pearson[movie_id] = 0
    
    recommendations_pearson = sorted(similarities_pearson, key=similarities_pearson.get, reverse=True)[:num_top_rated_items]
    overlap_count = len(top_rated_movies.intersection(set(recommendations_pearson)))
    precision_pearson += overlap_count / num_top_rated_items

    # --- Abordagem 2: WordNet (TB-sinônimo) ---
    def get_synonyms(word):
        synonyms = {word} # Usa set para eficiência
        if word:
            try:
                for syn in wn.synsets(word.lower()):
                    for lemma in syn.lemmas():
                        synonyms.add(lemma.name().replace('_', ' '))
            except nltk.corpus.reader.wordnet.WordNetError:
                pass # Ignora erros do WordNet
        return list(synonyms)

    expanded_tags = set()
    for tag in user_profiles[target_user_id]['tags']:
        expanded_tags.update(get_synonyms(tag)) # .update é mais rápido para sets

    user_profile_vector_syns = [int(tag in expanded_tags) for tag in all_unique_tags]
    
    similarities_syns_pearson = {}
    user_profile_array_syns = np.array(user_profile_vector_syns)
    if np.std(user_profile_array_syns) > 0:
        for movie_id, movie_profile in movie_profiles.items():
            movie_profile_array = np.array(movie_profile)
            if np.std(movie_profile_array) > 0:
                corr, _ = pearsonr(user_profile_array_syns, movie_profile_array)
                similarities_syns_pearson[movie_id] = corr if not np.isnan(corr) else 0
            else:
                similarities_syns_pearson[movie_id] = 0

    recommendations_syns_pearson = sorted(similarities_syns_pearson, key=similarities_syns_pearson.get, reverse=True)[:num_top_rated_items]
    overlap_count_syns = len(top_rated_movies.intersection(set(recommendations_syns_pearson)))
    precision_syns += overlap_count_syns / num_top_rated_items

    # --- Abordagem 3: BERT ---
    user_profile_text = ' '.join(user_profiles[target_user_id]['tags'])
    if not user_profile_text:
        continue # Pula se o perfil de tags do usuário estiver vazio

    # Codifica o perfil do usuário
    user_profile_vector_bert = model_bert.encode(user_profile_text, convert_to_tensor=True).reshape(1, -1)

    # Prepara os textos dos itens candidatos
    movie_ids_cand = candidate_movies[target_user_id]
    movie_texts = [movie_id_to_tags_string.get(movie_id, '') for movie_id in movie_ids_cand]

    # Codifica TODOS os textos dos itens candidatos de uma vez (em lote)
    movie_vectors_bert = model_bert.encode(movie_texts, convert_to_tensor=True, show_progress_bar=False)

    # Calcula a similaridade de cosseno (muito rápido em GPU)
    cosine_scores = cosine_similarity(user_profile_vector_bert.cpu(), movie_vectors_bert.cpu())[0]

    # Mapeia os scores de volta para os IDs dos itens
    similarities_bert = {movie_id: cosine_scores[j] for j, movie_id in enumerate(movie_ids_cand)}
    
    # 3. Ordena e recomenda
    recommendations_bert = sorted(similarities_bert, key=similarities_bert.get, reverse=True)[:num_top_rated_items]
    
    # 4. Calcula métricas para o BERT
    recommended_movies_bert = set(recommendations_bert)
    overlap_count_bert = len(top_rated_movies.intersection(recommended_movies_bert))

    precision_bert += overlap_count_bert / num_top_rated_items
    if len(top_rated_movies) > 0:
        recall_bert += overlap_count_bert / len(top_rated_movies)

    rr_bert = 0
    for rank, movie_id in enumerate(recommendations_bert, start=1):
        if movie_id in top_rated_movies:
            rr_bert = 1 / rank
            break
    mrr_bert_total += rr_bert

print("\n\nAvaliação concluída.")

# --- 6. RESULTADOS FINAIS ---

# Normaliza as métricas pelo número de iterações
map_pearson = precision_pearson / 100
map_syns = precision_syns / 100
map_bert = precision_bert / 100
mrr_bert = mrr_bert_total / 100

print(f"\n--- Resultados Finais (Baseado em {100} usuários) ---")
# print(f"MAP (Pearson 'Tag-based'):     {map_pearson:.3f}")
# print(f"MAP (WordNet 'TB-sinônimo'):   {map_syns:.3f}")
print(f"MAP (BERT):                    {map_bert:.3f}".replace('.',','))
print(f"MRR (BERT):                    {mrr_bert:.3f}".replace('.',','))