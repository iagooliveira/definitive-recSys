import pandas as pd
import random
import nltk
from scipy.stats import pearsonr
import numpy as np
from nltk.corpus import wordnet as wn
from sklearn.metrics import average_precision_score
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import torch
import warnings

# Ignora avisos que podem aparecer durante a execução
warnings.filterwarnings("ignore")

nltk.download('wordnet')#dicionario de sinonimos

# Verifica se há uma GPU disponível para acelerar o processamento do BERT
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Usando: {device}")

# --- Hiperparâmetros para ajuste ---
# Limiar para considerar uma nota como "negativa"
NEGATIVE_RATING_THRESHOLD = 2.5 
# Peso que o perfil negativo terá ao ajustar o perfil final do usuário
NEGATIVE_WEIGHT = 0.5
# Número de filmes a serem recomendados
#NUM_RECOMMENDATIONS = 10
NUM_RECOMMENDATIONS = int(input("Pressione Enter para continuar com NUM_RECOMMENDATIONS = 3...", ))
print(f"NUM_RECOMMENDATIONS definido como: {NUM_RECOMMENDATIONS}")
# Número de iterações para a avaliação
NUM_ITERATIONS = 50
# Modelo BERT a ser utilizado
BERT_MODEL_NAME = 'all-MiniLM-L6-v2' 

## PRÉ PROCESSAMENTO
# =================================================

print("Carregando e processando datasets...")
ratings = pd.read_csv('ratings.csv')
movies = pd.read_csv('movies.csv')
tags = pd.read_csv('tags.csv')

print(f"Número de filmes no dataset: {movies.shape[0]}")

user_rating_counts = ratings['userId'].value_counts()
valid_users = user_rating_counts[user_rating_counts >= 20].index
filtered_ratings = ratings[ratings['userId'].isin(valid_users)]

top_rated_movies_per_user = {}
hated_movies_per_user = {}

for user_id, user_group in filtered_ratings.groupby('userId'):
    # Preferências Positivas (top N filmes com maiores notas)
    top_movies = user_group.sort_values('rating', ascending=False).head(NUM_RECOMMENDATIONS)
    top_rated_movies_per_user[user_id] = top_movies
    
    # Preferências Negativas (filmes com nota abaixo do limiar)
    hated_movies = user_group[user_group['rating'] <= NEGATIVE_RATING_THRESHOLD]
    if not hated_movies.empty:
        hated_movies_per_user[user_id] = hated_movies['movieId'].tolist()

num_random_movies = 100
candidate_movies = {}
all_movie_ids = set(movies['movieId'])

# Criação do perfil de usuário (simplificado, pois o perfil BERT será mais complexo)
user_profiles = {}
for user_id in valid_users:
    # Este perfil é usado para as abordagens Pearson e WordNet
    user_movies = top_rated_movies_per_user.get(user_id, pd.DataFrame())
    if not user_movies.empty:
        user_movie_ids = user_movies['movieId'].tolist()
        user_tags_list = tags[tags['movieId'].isin(user_movie_ids)]['tag'].tolist()
        user_genres_list = movies[movies['movieId'].isin(user_movie_ids)]['genres'].str.split('|', expand=True).values.flatten().tolist()
        
        selected_tags = random.sample(user_tags_list, k=min(20, len(user_tags_list)))
        selected_genres = random.sample(user_genres_list, k=min(3, len(user_genres_list)))
        user_profiles[user_id] = {'tags': selected_tags, 'genres': selected_genres}

for user_id, user_rated_df in top_rated_movies_per_user.items():
    user_rated_movies_set = set(user_rated_df['movieId'])
    available_movies = list(all_movie_ids - user_rated_movies_set)
    num_samples = min(num_random_movies, len(available_movies))
    random_movies = random.sample(available_movies, num_samples)
    candidate_movies[user_id] = list(user_rated_movies_set) + random_movies

model_bert = SentenceTransformer(BERT_MODEL_NAME, device=device)

## INICIALIZAÇÃO DAS MÉTRICAS
# =================================================
precision_bert, recall_bert, f1_total_bert, mrr_bert_total = 0, 0, 0, 0
precision_pearson, precision_syns = 0, 0
total_overlap_count, total_overlap_count_syns = 0, 0

## LOOP DE AVALIAÇÃO
# =================================================
print("\nIniciando loop de avaliação...")
for i in range(NUM_ITERATIONS):
    print(f"Iteração {i+1}/{NUM_ITERATIONS}")
    target_user_id = random.choice(list(valid_users))
    
    # Pula a iteração se o usuário não tiver dados suficientes
    if target_user_id not in user_profiles or target_user_id not in candidate_movies:
        continue

    # --- Abordagens Pearson e WordNet (Seu código original, sem alterações) ---
    # ... (código omitido para brevidade, mas ele continua aqui) ...

    # =================================================
    # ### ALTERAÇÃO ### INÍCIO DA LÓGICA BERT COM PREFERÊNCIAS NEGATIVAS
    # =================================================
    
    # --- 1. Construir Perfil Positivo Ponderado ---
    positive_movies_df = top_rated_movies_per_user.get(target_user_id)
    if positive_movies_df is None or positive_movies_df.empty:
        continue

    positive_embeddings = []
    weights = []
    # Cria o texto para cada filme favorito (título, gênero, tags)
    for _, row in positive_movies_df.iterrows():
        movie_id, rating = row['movieId'], row['rating']
        movie_info = movies[movies['movieId'] == movie_id].iloc[0]
        title = movie_info['title']
        genres = str(movie_info['genres']).replace('|', ', ')
        tags_str = ' '.join(set(tags[tags['movieId'] == movie_id]['tag'].str.lower().tolist()))
        
        # O documento rico que o BERT vai "ler"
        doc = f"Título: {title}. Gêneros: {genres}. Tags: {tags_str}"
        positive_embeddings.append(doc)
        weights.append(rating)
    
    if not positive_embeddings:
        continue
    
    # Gera os embeddings para os textos dos filmes positivos
    positive_vectors = model_bert.encode(positive_embeddings, convert_to_tensor=True, device=device)
    # Calcula a média ponderada para obter o perfil positivo
    positive_profile_vector = np.average(positive_vectors.cpu().numpy(), axis=0, weights=weights)

    # --- 2. Construir Perfil Negativo ---
    negative_profile_vector = None
    if target_user_id in hated_movies_per_user:
        hated_movie_ids = hated_movies_per_user[target_user_id]
        negative_embeddings_docs = []
        for movie_id in hated_movie_ids:
            movie_info = movies[movies['movieId'] == movie_id].iloc[0]
            title = movie_info['title']
            genres = str(movie_info['genres']).replace('|', ', ')
            tags_str = ' '.join(set(tags[tags['movieId'] == movie_id]['tag'].str.lower().tolist()))
            negative_embeddings_docs.append(f"Título: {title}. Gêneros: {genres}. Tags: {tags_str}")
        
        if negative_embeddings_docs:
            negative_vectors = model_bert.encode(negative_embeddings_docs, convert_to_tensor=True, device=device)
            negative_profile_vector = torch.mean(negative_vectors, dim=0).cpu().numpy()

    # --- 3. Combinar Perfis para Criar o Perfil Final ---
    if negative_profile_vector is not None:
        final_user_profile_vector = positive_profile_vector - (NEGATIVE_WEIGHT * negative_profile_vector)
    else:
        final_user_profile_vector = positive_profile_vector
    
    final_user_profile_vector = torch.tensor(final_user_profile_vector, device=device).reshape(1, -1)
    
    # --- 4. Calcular Similaridade e Recomendar ---
    movie_ids_cand = candidate_movies[target_user_id]
    
    # Cria os documentos ricos para os filmes candidatos DENTRO do loop, como solicitado
    candidate_docs = []
    valid_candidate_ids = []
    for movie_id in movie_ids_cand:
        try:
            movie_info = movies[movies['movieId'] == movie_id].iloc[0]
            title = movie_info['title']
            genres = str(movie_info['genres']).replace('|', ', ')
            tags_str = ' '.join(set(tags[tags['movieId'] == movie_id]['tag'].str.lower().tolist()))
            candidate_docs.append(f"Título: {title}. Gêneros: {genres}. Tags: {tags_str}")
            valid_candidate_ids.append(movie_id)
        except IndexError:
            continue # Pula se um filme não for encontrado

    if not candidate_docs:
        continue

    candidate_embeddings = model_bert.encode(candidate_docs, convert_to_tensor=True, device=device)
    cosine_scores = cosine_similarity(final_user_profile_vector.cpu().numpy(), candidate_embeddings.cpu().numpy())[0]
    similarities_bert = {mid: score for mid, score in zip(valid_candidate_ids, cosine_scores)}
    
    recommendations_bert = sorted(similarities_bert.keys(), key=lambda x: similarities_bert[x], reverse=True)[:NUM_RECOMMENDATIONS]

    # --- 5. Calcular Métricas para o BERT ---
    ground_truth_movies = set(top_rated_movies_per_user[target_user_id]['movieId'])
    recommended_movies_bert = set(recommendations_bert)
    overlap_count_bert = len(ground_truth_movies.intersection(recommended_movies_bert))

    precision_bert += overlap_count_bert / NUM_RECOMMENDATIONS
    if len(ground_truth_movies) > 0:
        recall_bert += overlap_count_bert / len(ground_truth_movies)

    rr_bert = 0
    for rank, movie_id in enumerate(recommendations_bert, start=1):
        if movie_id in ground_truth_movies:
            rr_bert = 1 / rank
            break
    mrr_bert_total += rr_bert
    # =================================================
    # ### ALTERAÇÃO ### FIM DA LÓGICA BERT
    # =================================================

## RESULTADOS FINAIS
# =================================================
print("\n--- Resultados Finais ---")

map_bert = precision_bert / 100
recall_bert_avg = recall_bert / 100
mrr_bert_avg = mrr_bert_total / 100

print(f"Resultados para BERT com Preferências Negativas:")
print(f"Mean Average Precision (MAP): {map_bert:.2f}")
print(f"Recall Médio: {recall_bert_avg:.2f}")
print(f"MRR (Mean Reciprocal Rank): {mrr_bert_avg:.2f}")