"""
Recomendador baseado em SBERT para base Goodreads (livros).
Usa tags por livro e incorpora perfil negativo (notas <= NEGATIVE_RATING_THRESHOLD).
Métricas finais: MAP (BERT), MRR (BERT), Overlaps, top-N recommendations.
"""

import pandas as pd
import random
import nltk
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import torch

# baixar wordnet para compatibilidade (mantido do código original)
nltk.download('wordnet')

# -----------------------
# CONFIGURAÇÃO / HYPERPARAMS
# -----------------------

# Arquivos (ajuste caso os nomes sejam diferentes)
PATH_BOOKS = "goodreads/livros.csv"                # colunas: item_id,title
PATH_RATINGS = "goodreads/ratings_livros.csv"      # colunas: user_id,item_id,rating
PATH_TAGS = "goodreads/tags_relacionadas.csv"      # colunas: user_id,item_id,tag_id,tag,score

# Limiar para considerar uma nota "negativa"
NEGATIVE_RATING_THRESHOLD = 2.0   # conforme sua escolha

# Peso do perfil negativo ao combinar (quanto penaliza)
NEGATIVE_WEIGHT = 0.5             # 0.0 (ignora negativos) ... 1.0 (subtrai igualmente)

# Numero de recomendações e iterações
# pedir ao usuário o número de recomendações (top-N)
#NUM_RECOMMENDATIONS = 3
while True:
    try:
        raw = input("Digite NUM_RECOMMENDATIONS (top-N recomendados, inteiro >=1) [3]: ").strip()
        if raw == "":
            NUM_RECOMMENDATIONS = 3
        else:
            NUM_RECOMMENDATIONS = int(raw)
            if NUM_RECOMMENDATIONS < 1:
                print("Valor deve ser >= 1.")
                continue
        break
    except ValueError:
        print("Entrada inválida. Digite um inteiro.")
NUM_ITERATIONS = 50               # iterações para avaliação (média estatística)

# candidatos aleatórios por usuário
NUM_RANDOM_CANDIDATES = 100

# Modelo SBERT
BERT_MODEL_NAME = "all-MiniLM-L6-v2"

# -----------------------
# Inicialização e leitura
# -----------------------
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Usando device: {device}")

ratings = pd.read_csv(PATH_RATINGS)   # espera colunas user_id,item_id,rating
books = pd.read_csv(PATH_BOOKS)       # espera colunas item_id,title
tags = pd.read_csv(PATH_TAGS)         # espera colunas user_id,item_id,tag_id,tag,score

print(f"Livros: {books.shape}, Ratings: {ratings.shape}, Tags: {tags.shape}")

# normalizar tags
tags['tag'] = tags['tag'].astype(str).str.strip().str.lower()

# -----------------------
# Pré-processamento: filtrar usuários com >=20 avaliações
# -----------------------
user_counts = ratings['user_id'].value_counts()
valid_users = user_counts[user_counts >= 20].index.tolist()
filtered_ratings = ratings[ratings['user_id'].isin(valid_users)].copy()
print(f"Usuários válidos com >=20 ratings: {len(valid_users)}")

if len(valid_users) == 0:
    raise RuntimeError("Nenhum usuário com >=20 ratings. Verifique os dados.")

# -----------------------
# Construir top favoritos e hated (perfil negativo) por usuário
# -----------------------
top_favorites_per_user = {}   # armazenará DataFrame (como no seu código negativo original) ou list
hated_books_per_user = {}     # lista de item_id com rating <= NEGATIVE_RATING_THRESHOLD

# decidir quantos top favoritos usar por usuário para construir perfil (aqui usamos NUM_RECOMMENDATIONS)
TOP_N_PROFILE = NUM_RECOMMENDATIONS

for uid, grp in filtered_ratings.groupby('user_id'):
    # ordenar por rating decrescente e pegar TOP_N_PROFILE (mantendo o DataFrame caso queira meta info)
    top_df = grp.sort_values('rating', ascending=False).head(TOP_N_PROFILE)
    top_favorites_per_user[uid] = top_df  # DataFrame com colunas item_id,rating,...
    # hated (ratings <= threshold)
    hated_df = grp[grp['rating'] <= NEGATIVE_RATING_THRESHOLD]
    if not hated_df.empty:
        hated_books_per_user[uid] = hated_df['item_id'].tolist()

# -----------------------
# Construir tags por livro (mapa)
# -----------------------
all_book_ids = set(books['item_id'].unique())
tags_by_book = tags.groupby('item_id')['tag'].apply(list).to_dict()

# garantir key para todos os livros
for bid in all_book_ids:
    if bid not in tags_by_book:
        tags_by_book[bid] = []

# -----------------------
# Construir perfil textual por usuário (apenas tags dos top favoritos)
# -----------------------
user_pos_text = {}  # texto concatenado das tags dos livros favoritos
user_neg_text = {}  # texto concatenado das tags dos livros odiados (hated)

for uid in valid_users:
    top_df = top_favorites_per_user.get(uid, pd.DataFrame())
    if top_df is None or top_df.empty:
        user_pos_text[uid] = ""
    else:
        top_ids = top_df['item_id'].tolist()
        # coletar tags dos top favoritos
        pos_tags = []
        for bid in top_ids:
            pos_tags.extend(tags_by_book.get(bid, []))
        # remover duplicatas preservando ordem
        seen = set()
        pos_tags_unique = [x for x in pos_tags if not (x in seen or seen.add(x))]
        user_pos_text[uid] = " ".join(pos_tags_unique)

    # perfil negativo
    hated_ids = hated_books_per_user.get(uid, [])
    if not hated_ids:
        user_neg_text[uid] = ""
    else:
        neg_tags = []
        for bid in hated_ids:
            neg_tags.extend(tags_by_book.get(bid, []))
        seen = set()
        neg_tags_unique = [x for x in neg_tags if not (x in seen or seen.add(x))]
        user_neg_text[uid] = " ".join(neg_tags_unique)

# -----------------------
# Construir candidatos por usuário (top favoritos + aleatórios)
# -----------------------
candidate_books = {}
for uid, top_df in top_favorites_per_user.items():
    top_ids = set(top_df['item_id'].tolist())
    available = list(all_book_ids - top_ids)
    k = min(NUM_RANDOM_CANDIDATES, len(available))
    random_candidates = random.sample(available, k) if k > 0 else []
    candidate_books[uid] = list(top_ids) + random_candidates

# -----------------------
# Inicializar modelo SBERT
# -----------------------
model = SentenceTransformer(BERT_MODEL_NAME, device=device)
print("Modelo SBERT carregado.")

# -----------------------
# Avaliação: iterar NUM_ITERATIONS vezes em usuários aleatórios
# -----------------------
sum_precision = 0.0
sum_rr = 0.0
sum_overlap = 0
effective_iters = 0

K = NUM_RECOMMENDATIONS

for it in range(NUM_ITERATIONS):
    uid = random.choice(valid_users)

    # garantir que temos perfil positivo e candidatos
    pos_text = user_pos_text.get(uid, "").strip()
    if pos_text == "":
        # sem tags positivas, pular
        continue
    if uid not in candidate_books:
        continue

    # embedding positivo
    pos_vec = model.encode(pos_text, convert_to_tensor=True)
    # embedding negativo (pode ser vazio)
    neg_text = user_neg_text.get(uid, "").strip()
    if neg_text:
        neg_vec = model.encode(neg_text, convert_to_tensor=True)
        # combinamos: subtrai o vetor negativo ponderado
        user_vec = pos_vec - (NEGATIVE_WEIGHT * neg_vec)
    else:
        user_vec = pos_vec

    # preparar textos dos candidatos (apenas tags concatenadas)
    cand_ids = candidate_books[uid]
    cand_texts = [' '.join(tags_by_book.get(b, [])) for b in cand_ids]

    # gerar embeddings dos candidatos em batch
    # note: convert_to_tensor True para eficiência na GPU; convert to numpy ao usar cosine_similarity
    cand_vecs = model.encode(cand_texts, convert_to_tensor=True)

    # transformar para numpy (CPU) para sklearn cosine_similarity
    user_arr = user_vec.cpu().numpy().reshape(1, -1)
    cand_arr = cand_vecs.cpu().numpy()

    # calcular cosine similarity
    scores = cosine_similarity(user_arr, cand_arr)[0]  # shape (n_candidates,)

    # montar dict id->score e ordenar
    scored = list(zip(cand_ids, scores))
    scored_sorted = sorted(scored, key=lambda x: x[1], reverse=True)
    recommendations = [bid for bid, sc in scored_sorted[:K]]

    # comparar com o conjunto "verdade" (top favorites)
    true_set = set(top_favorites_per_user[uid]['item_id'].tolist())
    rec_set = set(recommendations)

    overlap = len(true_set.intersection(rec_set))
    precision_i = overlap / K
    # reciprocal rank
    rr_i = 0.0
    for rank, bid in enumerate(recommendations, start=1):
        if bid in true_set:
            rr_i = 1.0 / rank
            break

    # acumular
    sum_precision += precision_i
    sum_rr += rr_i
    sum_overlap += overlap
    effective_iters += 1

# -----------------------
# Resultados agregados
# -----------------------
if effective_iters == 0:
    print("Nenhuma iteração efetiva (usuários com dados insuficientes).")
else:
    MAP_BERT = sum_precision / 100   # aproximação prática do MAP via média das precisions
    MRR_BERT = sum_rr / 100
    AVG_OVERLAP = sum_overlap / 100

    print("=== Resultados (SBERT com perfil negativo) ===")
    #print(f"Iterações efetivas: {effective_iters}/{NUM_ITERATIONS}")
    print(f"MAP (BERT): {MAP_BERT:.3f}".replace('.', ','))
    print(f"MRR (BERT): {MRR_BERT:.3f}".replace('.', ','))
    print(f"Overlap médio (nº de verdadeiros recuperados por iteração): {AVG_OVERLAP:.3f}")
    print(f"Recomendações por iteração (top-{K})")

# -----------------------
# Observações / sugestões rápidas
# -----------------------
print("\nObservações:")
print("- Se muitos usuários pulados (effective_iters << NUM_ITERATIONS), considere reduzir MIN_RATINGS ou enriquecer perfis (incluir títulos).")
print("- NEGATIVE_WEIGHT controla quanto o perfil negativo reduz similaridade com itens semanticamente semelhantes aos odiados.")
print("- Para produção: cachear embeddings de livros para evitar re-encode repetido.")
