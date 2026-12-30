import pandas as pd
import random
import nltk
from scipy.stats import pearsonr
import numpy as np
from nltk.corpus import wordnet as wn

nltk.download('wordnet')  # dicionário de sinônimos

# =====================================================
# 1. PRÉ-PROCESSAMENTO
# =====================================================

# Arquivos da base LastFM
ratings = pd.read_csv("lastfm/outro_teste/lastfm_inter_usuarios_ativos.csv", sep=";")
tags_items = pd.read_csv("lastfm/outro_teste/lastfm_recbole-item_cortado.csv", sep=";")
tags_rel = pd.read_csv("lastfm/outro_teste/tags_relacionadas_lastfm_estendido.csv")

ratings = ratings.dropna()
tags_items = tags_items.dropna()
tags_rel = tags_rel.dropna()

ratings['user_id'] = ratings['user_id'].astype(int)
ratings['track_id'] = ratings['track_id'].astype(int)

# Número de músicas no dataset
num_tracks = len(ratings['track_id'].unique())
print(f"Number of tracks in the dataset: {num_tracks}")

# Filtrar usuários que avaliaram pelo menos 20 músicas
user_rating_counts = ratings['user_id'].value_counts()
valid_users = user_rating_counts[user_rating_counts >= 20].index
filtered_ratings = ratings[ratings['user_id'].isin(valid_users)]

# =====================================================
# 2. TOP RATED TRACKS POR USUÁRIO
# =====================================================

num_top_rated_tracks = 10  # top N músicas favoritas por usuário
top_rated_tracks_per_user = {}

for user_id, user_group in filtered_ratings.groupby('user_id'):
    top_tracks = (
        user_group.groupby('track_id')['rating']
        .mean()
        .nlargest(num_top_rated_tracks)
        .index
    )
    top_rated_tracks_per_user[user_id] = top_tracks.tolist()

# =====================================================
# 3. EXTRair TAGS
# =====================================================

# Mapeamento 1: tags por item (arquivo 2)
tags_by_item = tags_items.groupby("track_id")["tags"].apply(list).to_dict()

# Mapeamento 2: tags por usuário-item (arquivo 3)
tags_rel['tag'] = tags_rel['tag'].astype(str)
tags_by_user_item = tags_rel.groupby(["user_id", "track_id"])["tag"].apply(list)

# Perfis de usuários
user_tags = {}

for user_id, track_list in top_rated_tracks_per_user.items():
    all_tags = []

    # Tags do arquivo 2
    for track in track_list:
        if track in tags_by_item:
            all_tags.extend(tags_by_item[track])

    # Tags do arquivo 3, específicas do usuário
    for track in track_list:
        key = (user_id, track)
        if key in tags_by_user_item:
            all_tags.extend(tags_by_user_item[key])

    user_tags[user_id] = all_tags

# Criar perfis finais (amostragem igual ao seu código original)
user_profiles = {}
for user_id in valid_users:
    selected_tags = random.sample(user_tags[user_id], k=min(20, len(user_tags[user_id])))
    user_profiles[user_id] = {'tags': selected_tags}

# =====================================================
# 4. CONJUNTO DE CANDIDATOS
# =====================================================

num_random_tracks = 100
candidate_tracks = {}

all_track_ids = set(ratings["track_id"].unique())

for user_id, rated_tracks in top_rated_tracks_per_user.items():
    rated_set = set(rated_tracks)
    available = list(all_track_ids - rated_set)
    num_samples = min(num_random_tracks, len(available))
    random_tracks = random.sample(available, num_samples)

    candidate_tracks[user_id] = rated_tracks + random_tracks

# =====================================================
# 5. MÉTRICAS
# =====================================================

precision_pearson = 0
precision_syns = 0

recall_pearson = 0
recall_syns = 0

f1_total_pearson = 0
f1_total_syns = 0

mrr_pearson_total = 0
mrr_syns_total = 0

total_overlap = 0
total_overlap_syns = 0

# =====================================================
# 6. AVALIAÇÃO (50 ITERAÇÕES)
# =====================================================

for _ in range(50):
    target_user_id = random.choice(valid_users)

    profile_vec = []
    unique_tags = tags_items["tags"].unique()

    # Vetor binário de perfil
    for tag in unique_tags:
        profile_vec.append(int(tag in user_profiles[target_user_id]["tags"]))

    # Criar perfil dos itens candidatos
    track_profiles = {}
    for track in candidate_tracks[target_user_id]:
        item_tags = []

        if track in tags_by_item:
            item_tags.extend(tags_by_item[track])

        key = (target_user_id, track)
        if key in tags_by_user_item:
            item_tags.extend(tags_by_user_item[key])

        vec = []
        for tag in unique_tags:
            vec.append(int(tag in item_tags))

        track_profiles[track] = vec

    # Pearson Similarity
    similarities = {}
    for track, vec in track_profiles.items():
        similarities[track] = pearsonr(np.array(profile_vec), np.array(vec))[0]

    recommended = sorted(similarities, key=lambda x: similarities[x], reverse=True)[:num_top_rated_tracks]

    top_set = set(top_rated_tracks_per_user[target_user_id])
    rec_set = set(recommended)

    # Overlap
    overlap = len(top_set.intersection(rec_set))
    total_overlap += overlap

    # Precision
    precision_pearson += overlap / num_top_rated_tracks
    recall_pearson += overlap / len(top_set)

    # F1-score
    if (precision_pearson + recall_pearson) > 0:
        f1 = 2 * (precision_pearson * recall_pearson) / (precision_pearson + recall_pearson)
    else:
        f1 = 0
    f1_total_pearson += f1

    # MRR
    rr = 0
    for rank, track in enumerate(recommended, start=1):
        if track in top_set:
            rr = 1 / rank
            break
    mrr_pearson_total += rr

    # -------- SINÔNIMOS (WORDNET) --------
    expanded = []

    def get_syns(word):
        syns = [word]
        for syn in wn.synsets(word):
            syns.extend([l.name() for l in syn.lemmas()])
        return list(set(syns))

    for tag in user_profiles[target_user_id]["tags"]:
        expanded.extend(get_syns(tag))

    # Vetor expandido
    profile_vec_syn = []
    for tag in unique_tags:
        profile_vec_syn.append(int(tag in expanded))

    similarities_syns = {}
    for track, vec in track_profiles.items():
        similarities_syns[track] = pearsonr(np.array(profile_vec_syn), np.array(vec))[0]

    recommended_syns = sorted(similarities_syns, key=lambda x: similarities_syns[x], reverse=True)[:num_top_rated_tracks]

    overlap_syn = len(top_set.intersection(recommended_syns))
    total_overlap_syns += overlap_syn
    precision_syns += overlap_syn / num_top_rated_tracks
    recall_syns += overlap_syn / len(top_set)

    # F1 para syns
    if precision_syns + recall_syns > 0:
        f1_syn = 2 * (precision_syns * recall_syns) / (precision_syns + recall_syns)
    else:
        f1_syn = 0
    f1_total_syns += f1_syn

    # MRR syns
    rr_s = 0
    for rank, track in enumerate(recommended_syns, start=1):
        if track in top_set:
            rr_s = 1 / rank
            break
    mrr_syns_total += rr_s


# =====================================================
# 7. RESULTADOS
# =====================================================

print(f"MAP-Pearson: {precision_pearson / 100:.3f}".replace('.', ','))
print(f"MAP-Syns: {precision_syns / 100:.3f}".replace('.', ','))

print(f"Recall Pearson: {recall_pearson / 50:.3f}".replace('.', ','))
print(f"Recall Syns: {recall_syns / 50:.3f}".replace('.', ','))

print(f"F1 Pearson: {f1_total_pearson / 100:.3f}".replace('.', ','))
print(f"F1 Syns: {f1_total_syns / 100:.3f}".replace('.', ','))

print(f"MRR Pearson: {mrr_pearson_total / 100:.3f}".replace('.', ','))
print(f"MRR Synonyms: {mrr_syns_total / 100:.3f}".replace('.', ','))
