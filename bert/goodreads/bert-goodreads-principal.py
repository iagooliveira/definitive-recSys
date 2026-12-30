"""
Re-implementação fiel do seu código original, adaptada para o dataset de LIVROS:
 - livros.csv (item_id,title)
 - ratings_livros.csv (user_id,item_id,rating)
 - tags_relacionadas.csv (user_id,item_id,tag_id,tag,score)

Mantive ao máximo a estrutura, variáveis e lógica do seu script original,
mas corrigi alguns detalhes de agregação de métricas (médias) e casos NaN
em Pearson. Não há uso de 'gênero' (como solicitado).
"""

import pandas as pd
import random
import nltk
from scipy.stats import pearsonr
import numpy as np
from nltk.corpus import wordnet as wn
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import torch

# baixar wordnet caso não exista
nltk.download('wordnet')

# Verifica se há uma GPU disponível para acelerar o processamento do BERT
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Usando: {device}")

# -----------------------
# PARÂMETROS (conservadores e fiéis ao código original)
# -----------------------
# permitir que o usuário informe NUM_TOP_RATED_BOOKS (padrão 3)
try:
    user_input = input("Digite NUM_TOP_RATED_BOOKS (pressione Enter para usar o padrão 3): ").strip()
    NUM_TOP_RATED_BOOKS = int(user_input) if user_input != "" else 3
except Exception:
    print("Entrada inválida. Usando padrão NUM_TOP_RATED_BOOKS = 3")
    NUM_TOP_RATED_BOOKS = 3
NUM_RANDOM_BOOKS = 100     # num_random_movies no original
NUM_ITERATIONS = 50
SBERT_MODEL = 'all-MiniLM-L6-v2'
RANDOM_SEED = 42

# random.seed(RANDOM_SEED)
# np.random.seed(RANDOM_SEED)

# -----------------------
# CARREGAR DADOS
# -----------------------
ratings = pd.read_csv('goodreads/ratings_livros.csv')      # colunas: user_id,item_id,rating
livros = pd.read_csv('goodreads/livros.csv')               # colunas: item_id,title
tags = pd.read_csv('goodreads/tags_relacionadas.csv')      # colunas: user_id,item_id,tag_id,tag,score

print(f"Number of books in the dataset: {livros.shape[0]}")

# -----------------------
# PRÉ-PROCESSAMENTO: filtrar usuários com >= 20 avaliações
# -----------------------
user_rating_counts = ratings['user_id'].value_counts()
valid_users = user_rating_counts[user_rating_counts >= 20].index.tolist()
filtered_ratings = ratings[ratings['user_id'].isin(valid_users)].copy()
print(f"Valid users (>=20 ratings): {len(valid_users)}")

# -----------------------
# Calcular média de rating por livro (não estritamente usado, preservado do original)
# -----------------------
book_avg_ratings = filtered_ratings.groupby('item_id')['rating'].mean()

# -----------------------
# Selecionar top-N livros por usuário (perfil "verdadeiro")
# -----------------------
top_rated_books_per_user = {}
for user_id, user_group in filtered_ratings.groupby('user_id'):
    top_books = user_group.groupby('item_id')['rating'].mean().nlargest(NUM_TOP_RATED_BOOKS).index
    top_rated_books_per_user[user_id] = top_books.tolist()

# -----------------------
# Conjunto total de livros
# -----------------------
all_book_ids = set(livros['item_id'].unique())

# -----------------------
# Extrair tags para os top-rated books (limpeza similar ao original)
# -----------------------
# normalizar tags
tags['tag'] = tags['tag'].astype(str).str.strip().str.lower()

user_tags = {}
for user_id, book_list in top_rated_books_per_user.items():
    user_tags[user_id] = tags[tags['item_id'].isin(book_list)]['tag'].tolist()

# -----------------------
# Gerar perfis de usuário (escolha aleatória de tags) - mantém lógica do código base
# -----------------------
user_profiles = {}
for user_id in valid_users:
    selected_tags = random.sample(user_tags.get(user_id, []), k=min(20, len(user_tags.get(user_id, []))))
    user_profiles[user_id] = {'tags': selected_tags}

# -----------------------
# Gerar lista de candidatos por usuário (top favorites + aleatórios)
# -----------------------
candidate_books = {}
all_book_ids = set(all_book_ids)
for user_id, user_rated_books in top_rated_books_per_user.items():
    user_rated_books_set = set(user_rated_books)
    available_books = list(all_book_ids - user_rated_books_set)
    num_samples = min(NUM_RANDOM_BOOKS, len(available_books))
    random_books = random.sample(available_books, num_samples) if num_samples > 0 else []
    candidate_books[user_id] = list(user_rated_books) + random_books

# -----------------------
# Inicializar modelo SBERT
# -----------------------
model_bert = SentenceTransformer(SBERT_MODEL, device=device)

# -----------------------
# Preparações para Pearson baseline (vetores binários de tags)
# Construir universo de tags (todas as tags únicas no dataset)
# -----------------------
unique_tags = tags['tag'].dropna().unique().tolist()

# Map de tags por livro (lista de tags)
tags_by_book = tags.groupby('item_id')['tag'].apply(lambda s: list(s.dropna().astype(str))).to_dict()

# Garantir que todo book_id tenha entrada (mesmo vazia)
for bid in all_book_ids:
    if bid not in tags_by_book:
        tags_by_book[bid] = []

# -----------------------
# Métricas acumuladas (seguindo nomes do código original)
# -----------------------
precision_bert = 0.0
recall_bert = 0.0
f1_total_bert = 0.0
mrr_bert_total = 0.0

total_overlap_count = 0
total_overlap_count_syns = 0
precision_pearson = 0.0
precision_syns = 0.0
mrr_pearson_total = 0.0
mrr_syns_total = 0.0

effective_iterations = 0  # contará quantas iterações válidas foram efetuadas

# -----------------------
# Função auxiliar: obter sinônimos via WordNet (mantida do seu código)
# -----------------------
def get_synonyms(word):
    synonyms = []
    if word is not None and str(word).strip() != "":
        word_l = str(word).lower()
        synonyms.append(word_l)
        synsets = wn.synsets(word_l)
        for syn in synsets:
            for lemma in syn.lemmas():
                synonyms.append(lemma.name().lower().replace('_', ' '))
    # remover duplicatas
    return list(dict.fromkeys(synonyms))

# -----------------------
# Loop principal: iterar NUM_ITERATIONS vezes (mantendo a ideia original)
# -----------------------
for _ in range(NUM_ITERATIONS):
    # escolher usuário alvo aleatório
    target_user_id = random.choice(valid_users)

    # construir texto do perfil para BERT (concatena tags)
    user_profile_text = ' '.join(user_profiles[target_user_id]['tags'])
    if not user_profile_text:
        # pular usuários sem tags no perfil
        continue

    # embedding do usuário (BERT)
    user_profile_vector_bert = model_bert.encode(user_profile_text, convert_to_tensor=True).reshape(1, -1)

    # construir vetor binário do usuário (para Pearson baseline)
    user_profile_vector = []
    for tag in unique_tags:
        user_profile_vector.append(int(tag in user_profiles[target_user_id]['tags']))
    user_profile_array = np.array(user_profile_vector)

    # Step 2: calcular perfis dos livros candidatos (vetor binário)
    movie_profiles = {}
    for book_id in candidate_books[target_user_id]:
        book_tags = set([str(t).lower() for t in tags_by_book.get(book_id, [])])
        profile = [int(tag in book_tags) for tag in unique_tags]
        movie_profiles[book_id] = profile

    # Step 3: Pearson similarity (baseline)
    similarities_pearson = {}
    for book_id, book_profile in movie_profiles.items():
        movie_profile_array = np.array(book_profile)
        # tratar caso de vetor constante que gera nan
        try:
            sim = pearsonr(user_profile_array, movie_profile_array)[0]
            if np.isnan(sim):
                sim = 0.0
        except Exception:
            sim = 0.0
        similarities_pearson[book_id] = sim

    # Step 4: ordenar e recomendar (Pearson)
    recommendations_pearson = sorted(similarities_pearson.keys(), key=lambda x: similarities_pearson[x], reverse=True)[:NUM_TOP_RATED_BOOKS]

    top_rated_books = set(top_rated_books_per_user[target_user_id])
    recommended_books_pearson = set(recommendations_pearson)

    overlap_count = len(top_rated_books.intersection(recommended_books_pearson))
    precision_pearson += (overlap_count / NUM_TOP_RATED_BOOKS)
    total_overlap_count += overlap_count

    # calcular MRR para Pearson (primeiro correto)
    rr_p = 0.0
    for rank, bid in enumerate(recommendations_pearson, start=1):
        if bid in top_rated_books:
            rr_p = 1.0 / rank
            break
    mrr_pearson_total += rr_p

    # -----------------------
    # BERT similarity
    # -----------------------
    similarities_bert = {}
    candidate_ids = candidate_books[target_user_id]
    # montar textos dos livros (apenas tags, lowercase)
    book_texts = []
    for bid in candidate_ids:
        text = ' '.join(tags_by_book.get(bid, []))
        book_texts.append(text if text is not None else "")

    # gerar embeddings dos livros (em batch)
    # convert_to_tensor True para performance em GPU; iremos mover para CPU para cosine_similarity com numpy
    movie_vectors_bert = model_bert.encode(book_texts, convert_to_tensor=True)

    # cosine similarity entre user e cada livro (usando .cpu().numpy())
    cosine_scores = cosine_similarity(user_profile_vector_bert.cpu().numpy(), movie_vectors_bert.cpu().numpy())[0]

    for j, bid in enumerate(candidate_ids):
        similarities_bert[bid] = float(cosine_scores[j])

    # ordenar e recomendar (BERT)
    recommendations_bert = sorted(similarities_bert.keys(), key=lambda x: similarities_bert[x], reverse=True)[:NUM_TOP_RATED_BOOKS]

    recommended_books_bert = set(recommendations_bert)
    overlap_count_bert = len(top_rated_books.intersection(recommended_books_bert))

    precision_bert += (overlap_count_bert / NUM_TOP_RATED_BOOKS)
    recall_bert += (overlap_count_bert / len(top_rated_books)) if len(top_rated_books) > 0 else 0.0

    # calcular F1 incremental (usando acumulados como no seu código original, mas mais consistente)
    # Observação: usamos F1 por iteração e somamos para depois dividir por iterações efetivas
    precision_i = (overlap_count_bert / NUM_TOP_RATED_BOOKS)
    recall_i = (overlap_count_bert / len(top_rated_books)) if len(top_rated_books) > 0 else 0.0
    if (precision_i + recall_i) > 0:
        f1_i = 2 * (precision_i * recall_i) / (precision_i + recall_i)
    else:
        f1_i = 0.0
    f1_total_bert += f1_i

    # MRR para BERT
    rr_bert = 0.0
    for rank, bid in enumerate(recommendations_bert, start=1):
        if bid in top_rated_books:
            rr_bert = 1.0 / rank
            break
    mrr_bert_total += rr_bert

    # -----------------------
    # SYNS (WordNet) — expandir tags do usuário e repetir Pearson
    # -----------------------
    expanded_tags = []
    for tag in user_profiles[target_user_id]['tags']:
        syns = get_synonyms(tag)
        expanded_tags.extend(syns)
    expanded_tags = [t for t in dict.fromkeys([str(x).lower() for x in expanded_tags])]

    user_profile_vector_syns = np.array([int(tag in expanded_tags) for tag in unique_tags])

    similarities_syns_pearson = {}
    for book_id, book_profile in movie_profiles.items():
        movie_profile_array = np.array(book_profile)
        try:
            sim = pearsonr(user_profile_vector_syns, movie_profile_array)[0]
            if np.isnan(sim):
                sim = 0.0
        except Exception:
            sim = 0.0
        similarities_syns_pearson[book_id] = sim

    recommendations_syns_pearson = sorted(similarities_syns_pearson.keys(), key=lambda x: similarities_syns_pearson[x], reverse=True)[:NUM_TOP_RATED_BOOKS]

    recommended_books_syns = set(recommendations_syns_pearson)
    overlap_count_syns = len(top_rated_books.intersection(recommended_books_syns))

    precision_syns += (overlap_count_syns / NUM_TOP_RATED_BOOKS)
    total_overlap_count_syns += overlap_count_syns

    # MRR para syns
    rr_syn = 0.0
    for rank, bid in enumerate(recommendations_syns_pearson, start=1):
        if bid in top_rated_books:
            rr_syn = 1.0 / rank
            break
    mrr_syns_total += rr_syn

    # -----------------------
    # contagem de iterações válidas
    # -----------------------
    #effective_iterations += 1

# -----------------------
# Agregar resultados (médias)
# -----------------------
#if effective_iterations == 0:
    #raise RuntimeError("Nenhuma iteração efetiva (usuários sem tags?). Verifique os dados.")

map_pearson = precision_pearson / 100
map_syns = precision_syns / 100
map_bert = precision_bert / 100

mrr_bert = mrr_bert_total / 100
mrr_pearson = mrr_pearson_total / 100
mrr_syns = mrr_syns_total / 100

mean_recall_bert = recall_bert / 100
mean_f1_bert = f1_total_bert / 100

# -----------------------
# Resultados finais (prints)
# -----------------------
#print(f"Effective iterations: {effective_iterations}/{NUM_ITERATIONS}")
# print(f"Mean Average Precision (MAP) for Pearson baseline: {map_pearson:.3f}".replace('.', ','))
# print(f"Mean Average Precision (MAP) for Pearson + Syns: {map_syns:.3f}".replace('.', ','))
print(f"Mean Average Precision (MAP) for BERT: {map_bert:.3f}".replace('.', ','))
print()
# print(f"MRR (Pearson): {mrr_pearson:.3f}".replace('.', ','))
# print(f"MRR (Pearson + Syns): {mrr_syns:.3f}".replace('.', ','))
print(f"MRR (BERT): {mrr_bert:.3f}".replace('.', ','))
print()
print(f"Recall médio (BERT): {mean_recall_bert:.3f}".replace('.', ','))
print(f"F1 médio (BERT): {mean_f1_bert:.3f}".replace('.', ','))
