import pandas as pd
import numpy as np
import random
import nltk
from nltk.corpus import wordnet as wn
from scipy.stats import pearsonr
from sklearn.metrics.pairwise import cosine_similarity
import gensim

nltk.download('wordnet')

# ============================
# 1. CARREGAR BASE DE DADOS
# ============================

books = pd.read_csv("livros-goodreads/livros.csv")                     # item_id, title
ratings = pd.read_csv("livros-goodreads/ratings_livros.csv")           # user_id, item_id, rating
tags = pd.read_csv("livros-goodreads/tags_relacionadas.csv")           # user_id, item_id, tag_id, tag, score

print("Livros:", len(books))
print("Avaliações:", len(ratings))
print("Tags:", len(tags))


# ============================
# 2. PRÉ-PROCESSAMENTO
# ============================

user_rating_counts = ratings["user_id"].value_counts()
valid_users = user_rating_counts[user_rating_counts >= 20].index
filtered_ratings = ratings[ratings["user_id"].isin(valid_users)]

num_top_rated = 5

# ============================
# 3. TOP RATED DE CADA USUÁRIO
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
# 4. PERFIL DO USUÁRIO (tags)
# ============================

user_profiles = {}

for user_id, book_list in top_rated_books_per_user.items():
    user_tags = tags[tags["item_id"].isin(book_list)]["tag"].str.lower().tolist()

    selected_tags = random.sample(user_tags, k=min(20, len(user_tags)))

    user_profiles[user_id] = {
        "tags": selected_tags
    }


# ============================
# 5. CRIAÇÃO DO CONJUNTO DE LIVROS CANDIDATOS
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
# 6. FUNÇÃO DE SINÔNIMOS (WordNet)
# =========================================

def get_synonyms(word):
    syns = [word]
    for syn in wn.synsets(word.lower()):
        for lemma in syn.lemmas():
            syns.append(lemma.name())
    return list(set(syns))


# =========================================
# 7. TREINAR MODELO WORD2VEC
# =========================================

tags["tag"] = tags["tag"].str.lower()

sentences = tags.groupby("item_id")["tag"].apply(list).values.tolist()
print("Sentences:", sentences[:5])
print("\nTreinando modelo Word2Vec...")
w2v_model = gensim.models.Word2Vec(
    sentences,
    vector_size=100,
    window=5,
    min_count=3,
    workers=8,
    epochs=100
)

print("Vocabulário:", len(w2v_model.wv.index_to_key))


# Função que gera o vetor médio de uma lista de palavras
def get_mean_vector(words, model):
    vectors = [model.wv[w] for w in words if w in model.wv]
    if not vectors:
        return np.zeros(model.vector_size).reshape(1, -1)
    return np.mean(vectors, axis=0).reshape(1, -1)


# =========================================
# 8. SISTEMA DE RECOMENDAÇÃO
# =========================================

unique_tags = tags["tag"].unique()

precision_base = 0
precision_syn = 0
precision_w2v = 0

recall_base = 0
recall_syn = 0
recall_w2v = 0

mrr_base = 0
mrr_syn = 0
mrr_w2v = 0

iterations = 50

for _ in range(iterations):
    user_id = random.choice(valid_users)

    # -----------------------------
    # BASE - Vetor binário
    # -----------------------------
    user_vec = [int(tag in user_profiles[user_id]["tags"]) for tag in unique_tags]
    user_vec_bin = np.array(user_vec)

    # -----------------------------
    # PERFIS DOS LIVROS
    book_profiles_bin = {}

    for item_id in candidate_books[user_id]:
        book_tags = set(tags[tags["item_id"] == item_id]["tag"])
        profile = [int(tag in book_tags) for tag in unique_tags]
        book_profiles_bin[item_id] = np.array(profile)

    # -----------------------------
    # SIMILARIDADE BASE PEARSON
    # -----------------------------
    similarities = {}

    for item_id, profile in book_profiles_bin.items():
        sim = pearsonr(user_vec_bin, profile)[0]
        similarities[item_id] = sim

    recommendations = sorted(similarities, key=similarities.get, reverse=True)[:num_top_rated]

    true_set = set(top_rated_books_per_user[user_id])
    rec_set = set(recommendations)

    overlap = len(true_set.intersection(rec_set))

    precision_base += overlap / num_top_rated
    recall_base += overlap / len(true_set)

    rr = 0
    for rank, item_id in enumerate(recommendations, start=1):
        if item_id in true_set:
            rr = 1 / rank
            break
    mrr_base += rr

    # -----------------------------
    # SINÔNIMOS WORDNET
    # -----------------------------
    expanded_tags = []
    for t in user_profiles[user_id]["tags"]:
        expanded_tags.extend(get_synonyms(t))

    user_vec_syn = np.array([int(tag in expanded_tags) for tag in unique_tags])

    similarities_syn = {}

    for item_id, profile in book_profiles_bin.items():
        sim = pearsonr(user_vec_syn, profile)[0]
        similarities_syn[item_id] = sim

    recommendations_syn = sorted(similarities_syn, key=similarities_syn.get, reverse=True)[:num_top_rated]

    rec_syn_set = set(recommendations_syn)
    overlap_syn = len(true_set.intersection(rec_syn_set))

    precision_syn += overlap_syn / num_top_rated
    recall_syn += overlap_syn / len(true_set)

    rr2 = 0
    for rank, item_id in enumerate(recommendations_syn, start=1):
        if item_id in true_set:
            rr2 = 1 / rank
            break
    mrr_syn += rr2

    # -----------------------------
    # WORD2VEC
    # -----------------------------
    tags_usuario = [t for t in user_profiles[user_id]["tags"] if t in w2v_model.wv]
    user_vec_w2v = get_mean_vector(tags_usuario, w2v_model)

    similarities_w2v = {}

    for item_id in candidate_books[user_id]:
        movie_tags = [t for t in tags[tags["item_id"] == item_id]["tag"] if t in w2v_model.wv]
        movie_vec = get_mean_vector(movie_tags, w2v_model)

        sim = cosine_similarity(user_vec_w2v, movie_vec)[0][0]
        #sim = pearsonr(user_vec_w2v.flatten(), movie_vec.flatten())[0]
        similarities_w2v[item_id] = sim

    recommendations_w2v = sorted(similarities_w2v, key=similarities_w2v.get, reverse=True)[:num_top_rated]

    rec_w2v_set = set(recommendations_w2v)
    overlap_w2v = len(true_set.intersection(rec_w2v_set))

    precision_w2v += overlap_w2v / num_top_rated
    recall_w2v += overlap_w2v / len(true_set)

    rr3 = 0
    for rank, item_id in enumerate(recommendations_w2v, start=1):
        if item_id in true_set:
            rr3 = 1 / rank
            break
    mrr_w2v += rr3


# ============================
# 9. RESULTADOS FINAIS
# ============================

print("\n===== RESULTADOS FINAssISs =====")
print(f"MAP (normal): {precision_base / 100:.3f}".replace('.', ','))
print(f"MAP (sinonimos-wordnet): {precision_syn / 100:.3f}".replace('.', ','))
print(f"MAP (word2vec): {precision_w2v / 100:.3f}".replace('.', ','))

print(f"Recall (normal): {recall_base / 100:.3f}".replace('.', ','))
print(f"Recall (sinonimos-wordnet): {recall_syn / 100:.3f}".replace('.', ','))
print(f"Recall (word2vec): {recall_w2v / 100:.3f}".replace('.', ','))

print(f"MRR (normal): {mrr_base / 100:.3f}".replace('.', ','))
print(f"MRR (sinonimos-wordnet): {mrr_syn / 100:.3f}".replace('.', ','))
print(f"MRR (word2vec): {mrr_w2v / 100:.3f}".replace('.', ','))