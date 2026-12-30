import pandas as pd
import random
import nltk
from scipy.stats import pearsonr
import numpy as np
from nltk.corpus import wordnet as wn
from sklearn.metrics.pairwise import cosine_similarity
import gensim

nltk.download("wordnet")

# ============================================================
# 1. CARREGAR BASE LASTFM
# ============================================================

ratings = pd.read_csv("lastfm/outro_teste/lastfm_inter_usuarios_ativos.csv", sep=";")
tags_items = pd.read_csv("lastfm/outro_teste/lastfm_recbole-item_cortado.csv", sep=";")
tags_rel = pd.read_csv("lastfm/outro_teste/tags_relacionadas_lastfm_estendido.csv")

ratings = ratings.dropna()
tags_items = tags_items.dropna()
tags_rel = tags_rel.dropna()

tags_items["tags"] = tags_items["tags"].astype(str).str.lower()
tags_rel["tag"] = tags_rel["tag"].astype(str).str.lower()

# Filtrar usuarios com 20+ avaliacoes
user_rating_counts = ratings["user_id"].value_counts()
valid_users = user_rating_counts[user_rating_counts >= 20].index
filtered_ratings = ratings[ratings["user_id"].isin(valid_users)]

print("Usuarios validos:", len(valid_users))

# ============================================================
# 2. TOP TRACKS POR USUARIO
# ============================================================

num_top_rated_tracks = 3
top_tracks_per_user = {}

for uid, group in filtered_ratings.groupby("user_id"):
    best = (
        group.groupby("track_id")["rating"]
        .mean()
        .nlargest(num_top_rated_tracks)
        .index
        .tolist()
    )
    top_tracks_per_user[uid] = best

# ============================================================
# 3. MAPEAR TAGS (por item e por usuario-item)
# ============================================================

tags_by_item = tags_items.groupby("track_id")["tags"].apply(list).to_dict()
tags_rel_by_user_item = tags_rel.groupby(["user_id", "track_id"])["tag"].apply(list)

# Criar vetor de tags para perfil de usuario
user_tags = {}

for uid in valid_users:
    tags_final = []

    for track in top_tracks_per_user[uid]:

        # Tags gerais da musica
        if track in tags_by_item:
            tags_final.extend(tags_by_item[track])

        # Tags especificas atribuidas por usuarios
        if (uid, track) in tags_rel_by_user_item:
            tags_final.extend(tags_rel_by_user_item[(uid, track)])

    user_tags[uid] = list(dict.fromkeys(tags_final))  # remove duplicadas mantendo ordem

# Perfis finais dos usuarios (sample, igual ao seu codigo original)
user_profiles = {}
for uid in valid_users:
    selected_tags = random.sample(user_tags[uid], k=min(20, len(user_tags[uid])))
    user_profiles[uid] = {"tags": selected_tags}

# ============================================================
# 4. GERAR CANDIDATOS
# ============================================================

all_tracks = set(ratings["track_id"].unique())
num_random_tracks = 100
candidate_tracks = {}

for uid in valid_users:
    rated = set(top_tracks_per_user[uid])
    available = list(all_tracks - rated)
    num_samples = min(num_random_tracks, len(available))
    random_candidates = random.sample(available, num_samples)

    candidate_tracks[uid] = list(rated) + random_candidates

# ============================================================
# 5. TREINAR WORD2VEC
# ============================================================

print("Treinando Word2Vec...")

sentences = []

# Treinar somente com tags de itens
for tid in all_tracks:
    base_tags = tags_by_item.get(tid, [])
    user_related_tags = tags_rel[tags_rel["track_id"] == tid]["tag"].tolist()
    total_tags = [t.lower() for t in base_tags + user_related_tags]
    if total_tags:
        sentences.append(total_tags)

w2v_model = gensim.models.Word2Vec(
    sentences, vector_size=100, window=5, min_count=1, workers=8, epochs=100
)

print("Vocabulario Word2Vec:", len(w2v_model.wv.index_to_key))

# ============================================================
# 6. FUNCAO PARA VETOR MEDIO
# ============================================================

def mean_vector(tags_list):
    vecs = [w2v_model.wv[t] for t in tags_list if t in w2v_model.wv]
    if not vecs:
        return np.zeros(w2v_model.vector_size)
    return np.mean(vecs, axis=0)

# ============================================================
# 7. AVALIACAO (50 ITERACOES)
# ============================================================

precision_w2v = 0
recall_w2v = 0
f1_w2v_total = 0
mrr_w2v_total = 0

for _ in range(50):
    uid = random.choice(valid_users)
    profile_tags = user_profiles[uid]["tags"]

    # Vetor do usuario
    user_vec = mean_vector(profile_tags)

    similarities = {}

    for track in candidate_tracks[uid]:

        # Coletar tags do item
        item_tags = []

        if track in tags_by_item:
            item_tags.extend(tags_by_item[track])

        for (u2, tid), tlist in tags_rel_by_user_item.items():
            if tid == track:
                item_tags.extend(tlist)

        item_tags = list(dict.fromkeys(item_tags))

        item_vec = mean_vector(item_tags)

        # Pearson entre vetores Word2Vec
        try:
            #corr, _ = pearsonr(user_vec, item_vec)
            corr = cosine_similarity([user_vec], [item_vec])[0][0]
        except:
            corr = 0

        similarities[track] = corr

    # Top N recomendacoes
    recs = sorted(similarities, key=lambda x: similarities[x], reverse=True)[:num_top_rated_tracks]

    true_set = set(top_tracks_per_user[uid])
    rec_set = set(recs)

    overlap = len(true_set.intersection(rec_set))

    precision_w2v += overlap / num_top_rated_tracks
    recall_w2v += overlap / len(true_set)

    # F1
    if precision_w2v + recall_w2v > 0:
        f1 = 2 * (precision_w2v * recall_w2v) / (precision_w2v + recall_w2v)
    else:
        f1 = 0
    f1_w2v_total += f1

    # MRR
    rr = 0
    for rank, t in enumerate(recs, start=1):
        if t in true_set:
            rr = 1 / rank
            break
    mrr_w2v_total += rr

# ============================================================
# 8. RESULTADOS
# ============================================================

print("\n==================== RESULTADOS WORD2VEC ====================")
print(f"MAP Word2Vec: {precision_w2v / 100:.3f}".replace(".", ","))
print(f"Recall medio: {recall_w2v / 100:.3f}".replace(".", ","))
print(f"F1-score medio: {f1_w2v_total / 100:.3f}".replace(".", ","))
print(f"MRR Word2Vec: {mrr_w2v_total / 100:.3f}".replace(".", ","))
print("==============================================================")
