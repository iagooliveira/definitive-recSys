import pandas as pd
import random
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import torch
import warnings

# --- 1. Configuração Inicial e Hiperparâmetros ---

# Ignora avisos de tempo de execução (ex: desvio padrão de array vazio)
warnings.filterwarnings("ignore", category=RuntimeWarning)

# Verifica se há uma GPU disponível para acelerar o processamento do BERT
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Usando dispositivo: {device}")

# --- Hiperparâmetros para ajuste ---
# Limiar para considerar uma nota como "negativa"
NEGATIVE_RATING_THRESHOLD = 2.5 
# Peso que o perfil negativo terá ao ajustar o perfil final do usuário
NEGATIVE_WEIGHT = 0.5
# Número de músicas a serem recomendadas
#NUM_RECOMMENDATIONS = 5
NUM_RECOMMENDATIONS = int(input("Pressione Enter para continuar com NUM_RECOMMENDATIONS = 0.5...", ))
print(f"NUM_RECOMMENDATIONS definido como: {NUM_RECOMMENDATIONS}")
# Número de usuários aleatórios para testar na avaliação
NUM_ITERATIONS = 50
# Modelo BERT a ser utilizado
BERT_MODEL_NAME = 'all-MiniLM-L6-v2'

# --- 2. PRÉ-PROCESSAMENTO (DATASET LAST.FM) ---

print("Carregando datasets do Last.fm...")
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

# Renomeia colunas para manter consistência
ratings.rename(columns={'user_id': 'userId', 'track_id': 'movieId'}, inplace=True)
items.rename(columns={'track_id': 'movieId'}, inplace=True)

# Limpa os dados de tags: preenche nulos com string vazia e converte para minúsculas
items['tags'] = items['tags'].fillna('').str.lower()

print(f"Número de faixas no dataset: {items.shape[0]}")

# Filtra usuários com pelo menos 20 avaliações
user_rating_counts = ratings['userId'].value_counts()
valid_users = user_rating_counts[user_rating_counts >= 20].index
filtered_ratings = ratings[ratings['userId'].isin(valid_users)]
print(f"Usuários filtrados: {len(valid_users)} válidos (com >= 20 avaliações).")

# --- 3. CRIAÇÃO DE PERFIS POSITIVOS E NEGATIVOS ---

top_rated_items_per_user = {}
hated_items_per_user = {}

print("Criando perfis de feedback positivo e negativo...")
for user_id, user_group in filtered_ratings.groupby('userId'):
    # Preferências Positivas (top N músicas com maiores notas)
    top_items = user_group.nlargest(NUM_RECOMMENDATIONS, 'rating')['movieId'].tolist()
    top_rated_items_per_user[user_id] = top_items
    
    # Preferências Negativas (músicas com nota abaixo do limiar)
    hated_items = user_group[user_group['rating'] <= NEGATIVE_RATING_THRESHOLD]['movieId'].tolist()
    if hated_items:
        hated_items_per_user[user_id] = hated_items

# --- 4. GERAÇÃO DE CANDIDATOS E PREPARAÇÃO DO BERT ---

# Gera o conjunto de itens candidatos (favoritos + 100 aleatórios)
candidate_items = {}
all_movie_ids = set(items['movieId'])
for user_id, rated_ids in top_rated_items_per_user.items():
    rated_set = set(rated_ids)
    available_movies = list(all_movie_ids - rated_set)
    num_samples = min(100, len(available_movies))
    random_movies = random.sample(available_movies, num_samples)
    candidate_items[user_id] = list(rated_set) + random_movies

# Carrega o modelo BERT
print(f"Carregando modelo BERT: '{BERT_MODEL_NAME}'...")
model_bert = SentenceTransformer(BERT_MODEL_NAME, device=device)

# Cria um "mapa" (dicionário) para consulta rápida de tags de itens
# Isso é muito mais rápido do que filtrar o DataFrame dentro do loop
item_id_to_tags_string = items.set_index('movieId')['tags']

# --- 5. INICIALIZAÇÃO DAS MÉTRICAS ---
precision_bert, recall_bert, f1_total_bert, mrr_bert_total = 0, 0, 0, 0

# --- 6. LOOP DE AVALIAÇÃO (COM LÓGICA DE FEEDBACK NEGATIVO) ---
print(f"Iniciando loop de avaliação com {NUM_ITERATIONS} iterações...")

# Lista para armazenar usuários válidos (que possuem dados suficientes)
runnable_users = [u for u in valid_users if u in top_rated_items_per_user and u in candidate_items]

for i in range(NUM_ITERATIONS):
    print(f"  Iteração {i+1}/{NUM_ITERATIONS}...", end='\r')
    target_user_id = random.choice(runnable_users)
    
    # Conjunto verdade (ground truth)
    ground_truth = set(top_rated_items_per_user[target_user_id])

    # --- Lógica central do BERT com feedback negativo ---

    # 1. Obter vetor POSITIVO
    positive_ids = top_rated_items_per_user[target_user_id]
    positive_tags_text = ' '.join(item_id_to_tags_string.reindex(positive_ids).dropna())
    
    # Pula este usuário se ele não tiver tags em suas músicas favoritas
    if not positive_tags_text.strip():
        continue
        
    pos_vector = model_bert.encode(positive_tags_text, convert_to_tensor=True, device=device)

    # 2. Obter vetor NEGATIVO (se existir)
    negative_ids = hated_items_per_user.get(target_user_id, [])
    
    if negative_ids:
        negative_tags_text = ' '.join(item_id_to_tags_string.reindex(negative_ids).dropna())
        
        if negative_tags_text.strip():
            neg_vector = model_bert.encode(negative_tags_text, convert_to_tensor=True, device=device)
            # 3. Calcular vetor final do usuário
            final_user_vector = pos_vector - (neg_vector * NEGATIVE_WEIGHT)
        else:
            final_user_vector = pos_vector # Sem tags negativas, usa apenas o positivo
    else:
        final_user_vector = pos_vector # Sem itens negativos, usa apenas o positivo

    # 4. Obter vetores dos ITENS CANDIDATOS
    movie_ids_cand = candidate_items[target_user_id]
    movie_texts = item_id_to_tags_string.reindex(movie_ids_cand).fillna('').tolist()
    
    # Codifica todos os textos dos candidatos de uma vez (em lote, muito rápido)
    movie_vectors_bert = model_bert.encode(movie_texts, convert_to_tensor=True, device=device, show_progress_bar=False)

    # 5. Calcular Similaridade de Cosseno
    # .cpu() move os tensores da GPU de volta para a CPU para cálculo de similaridade
    cosine_scores = cosine_similarity(final_user_vector.cpu().reshape(1, -1), movie_vectors_bert.cpu())[0]

    # Mapeia os scores de volta para os IDs dos itens
    similarities_bert = {movie_id: cosine_scores[j] for j, movie_id in enumerate(movie_ids_cand)}

    # 6. Ordenar e recomendar
    recommendations_bert = sorted(similarities_bert.keys(), key=lambda x: similarities_bert[x], reverse=True)[:NUM_RECOMMENDATIONS]
    
    # 7. Calcular métricas para o BERT
    recommended_movies_bert = set(recommendations_bert)
    overlap_count_bert = len(ground_truth.intersection(recommended_movies_bert))

    precision_bert += overlap_count_bert / NUM_RECOMMENDATIONS
    recall_bert += overlap_count_bert / len(ground_truth)

    rr_bert = 0
    for rank, movie_id in enumerate(recommendations_bert, start=1):
        if movie_id in ground_truth:
            rr_bert = 1 / rank
            break
    mrr_bert_total += rr_bert

print("\n\nAvaliação concluída.")

# --- 7. RESULTADOS FINAIS ---

# Normaliza as métricas pelo número de iterações
map_bert = precision_bert / 100
mrr_bert = mrr_bert_total / 100
recall_bert_avg = recall_bert / 100

print(f"\n--- Resultados Finais (Baseado em {NUM_ITERATIONS} usuários) ---")
print(f"Modelo BERT:           {BERT_MODEL_NAME}")
print(f"Limiar de Rating Negativo: {NEGATIVE_RATING_THRESHOLD}")
print(f"Peso do Feedback Negativo: {NEGATIVE_WEIGHT}")
print("-" * 35)
print(f"Mean Average Precision (MAP): {map_bert:.3f}".replace('.',','))
print(f"Recall Médio:                 {recall_bert_avg:.3f}".replace('.',','))
print(f"Mean Reciprocal Rank (MRR):   {mrr_bert:.3f}".replace('.',','))