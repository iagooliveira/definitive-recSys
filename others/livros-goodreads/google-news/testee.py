import pandas as pd
import numpy as np
import random
import nltk
from nltk.corpus import wordnet as wn
from scipy.stats import pearsonr

nltk.download('wordnet')

# ============================
# 1. CARREGAR BASE DE DADOS
# ============================

books = pd.read_csv("livros-goodreads/livros.csv")                     # item_id, title
ratings = pd.read_csv("livros-goodreads/ratings_livros.csv")           # user_id, item_id, rating
tags = pd.read_csv("livros-goodreads/tags_relacionadas.csv")           # user_id, item_id, tag_id, tag, score

print("Livros:", len(books))
print("Avaliacoes:", len(ratings))
print("Tags:", len(tags))


# ============================
# 2. PRE-PROCESSAMENTO
# ============================

# Manter usuários com pelo menos 20 avaliações
user_rating_counts = ratings["user_id"].value_counts()
valid_users = user_rating_counts[user_rating_counts >= 20].index

filtered_ratings = ratings[ratings["user_id"].isin(valid_users)]

# Número de livros preferidos escolhidos por usuário
num_top_rated = 5


# ============================
# 3. TOP RATED DE CADA USUARIO
# ============================

top_rated_books_per_user = {}

for user_id, group in filtered_ratings.groupby("user_id"):
    top_books = (
        group.groupby("item_id")["rating"]
             .mean()
             .nlargest(num_top_rated)
             .index
             .tolist()
    )
    top_rated_books_per_user[user_id] = top_books


# ============================
# 4. PERFIL DO USUARIO (tags)
# ============================

user_profiles = {}

for user_id, book_list in top_rated_books_per_user.items():
    user_tags = tags[tags["item_id"].isin(book_list)]["tag"].tolist()

    # limitar número de tags para evitar vetor gigante
    selected_tags = random.sample(user_tags, k=min(20, len(user_tags)))

    user_profiles[user_id] = {
        "tags": selected_tags
    }


# ============================
# 5. CRIACAO DO CONJUNTO DE LIVROS CANDIDATOS
# ============================

all_books = set(books["item_id"])
num_random = 100

candidate_books = {}

for user_id, favorites in top_rated_books_per_user.items():
    favorites_set = set(favorites)
    available_books = list(all_books - favorites_set)

    random_choices = random.sample(available_books, min(num_random, len(available_books)))

    candidate_books[user_id] = favorites + random_choices


# =========================================
# 6. FUNCAO DE SINONIMOS (WordNet)
# =========================================

def get_sinonimos(word):
    syns = [word]
    for syn in wn.synsets(word.lower()):
        for lemma in syn.lemmas():
            syns.append(lemma.name())
    return list(set(syns))


# =========================================
# 7. SISTEMA DE RECOMENDACAO
# =========================================

unique_tags = tags["tag"].unique()

precision_base = 0
precision_syn = 0
recall_base = 0
recall_syn = 0
mrr_base = 0
mrr_syn = 0

iterations = 50

for _ in range(iterations):
    user_id = random.choice(valid_users)

    # -------------------------------------
    # Vetor de perfil do usuario (sem sinonimos)
    # -------------------------------------
    user_vec = [int(tag in user_profiles[user_id]["tags"]) for tag in unique_tags]

    # -------------------------------------
    # Perfis dos livros candidatos
    # -------------------------------------
    book_profiles = {}

    for item_id in candidate_books[user_id]:
        book_tags = set(tags[tags["item_id"] == item_id]["tag"])

        profile = [int(tag in book_tags) for tag in unique_tags]
        book_profiles[item_id] = np.array(profile)

    user_vec_base = np.array(user_vec)

    # -------------------------------------
    # Similaridade de Pearson (base)
    # -------------------------------------
    similarities = {}

    for item_id, profile in book_profiles.items():
        sim = pearsonr(user_vec_base, profile)[0]
        similarities[item_id] = sim

    recommendations = sorted(similarities, key=similarities.get, reverse=True)[:num_top_rated]

    recommended_set = set(recommendations)
    true_set = set(top_rated_books_per_user[user_id])

    overlap = len(recommended_set.intersection(true_set))

    precision_base += overlap / num_top_rated
    recall_base += overlap / len(true_set)

    # MRR
    rr = 0
    for rank, item_id in enumerate(recommendations, start=1):
        if item_id in true_set:
            rr = 1 / rank
            break
    mrr_base += rr

    # -------------------------------------
    # SINONIMOS --- PERFIL EXPANDIDO
    # -------------------------------------
    expanded_tags = []
    for t in user_profiles[user_id]["tags"]:
        expanded_tags.extend(get_sinonimos(t))

    user_vec_syn = [int(tag in expanded_tags) for tag in unique_tags]
    user_vec_syn = np.array(user_vec_syn)

    similarities_syn = {}

    for item_id, profile in book_profiles.items():
        sim = pearsonr(user_vec_syn, profile)[0]
        similarities_syn[item_id] = sim

    recommendations_syn = sorted(similarities_syn, key=similarities_syn.get, reverse=True)[:num_top_rated]
    recommended_syn_set = set(recommendations_syn)

    overlap_syn = len(recommended_syn_set.intersection(true_set))

    precision_syn += overlap_syn / num_top_rated
    recall_syn += overlap_syn / len(true_set)

    rr2 = 0
    for rank, item_id in enumerate(recommendations_syn, start=1):
        if item_id in true_set:
            rr2 = 1 / rank
            break
    mrr_syn += rr2


# ============================
# 8. RESULTADOS FINAIS
# ============================

print("\n===== RESULTADOS =====")
print(f"MAP (Base): {precision_base / 100:.3f}")
print(f"MAP (Sinonimos): {precision_syn / 100:.3f}")

print(f"Recall (Base): {recall_base / 100:.3f}")
print(f"Recall (Sinonimos): {recall_syn / 100:.3f}")

print(f"MRR (Base): {mrr_base / 100:.3f}")
print(f"MRR (Sinonimos): {mrr_syn / 100:.3f}")
