#!/usr/bin/env python3
"""
Evaluation of lexical and semantic strategies for tag-based recommendation
on MovieLens, LastFM, and Goodreads, under a single protocol.

Protocol:
  1. The ratings of each user are divided at random into training (60%), validation (20%), and test (20%).
     No test item takes part in the user profile.
  2. All configurations use the same users, items, profiles, and candidates.
  3. All items with tags that the user has not rated in the known sets are ranked; candidates are not sampled.
  4. Precision, Recall, MAP, MRR, and NDCG are averaged over the evaluated users.
  5. Ties are broken at random.
  6. alpha, the weight of the negative profile, is selected on the validation set.
  7. Each embedding model is also evaluated after subtracting the mean vector of the catalog ("-centered").
  8. The metrics of each user are saved for the statistical tests.

Usage:
  python experimento.py --repo .. --saida resultados --sem-bpr
See README.md for the options.
"""
import argparse, os, sys, time, zlib
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np, pandas as pd, scipy.sparse as sp

KS = (3, 5, 10)
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
MIN_RATINGS = 20
POS = {"MovieLens": 4.0, "LastFM": 4.0, "Goodreads": 4.0}      # minimum rating of a relevant item
NEG = {"MovieLens": 2.5, "LastFM": 2.5, "Goodreads": 2.0}      # maximum rating of a rejected item
W2V = dict(vector_size=100, window=5, min_count=1, epochs=10)  # main configuration
W2V_FORTE = dict(vector_size=300, window=10, min_count=1, sg=1, epochs=30, sample=1e-3)  # sensitivity analysis
SBERT = "sentence-transformers/all-MiniLM-L6-v2"


def carregar(base, repo):
    b = os.path.join(repo, "bert")
    if base == "MovieLens":
        r = pd.read_csv(f"{b}/ratings.csv")[["userId", "movieId", "rating"]]
        t = pd.read_csv(f"{b}/tags.csv")[["movieId", "tag"]].dropna()
    elif base == "Goodreads":
        r = pd.read_csv(f"{b}/goodreads/ratings_livros.csv")
        t = pd.read_csv(f"{b}/goodreads/tags_relacionadas.csv", encoding="utf-8-sig")[["item_id", "tag"]].dropna()
    else:
        r = pd.read_csv(f"{b}/lastfm/lastfm_recbole.inter_final_cortado.csv", sep=";")[["user_id", "track_id", "rating"]]
        t = pd.read_csv(f"{b}/lastfm/lastfm_recbole-item_cut_243131.csv", sep=";")[["track_id", "tags"]].dropna()
        t["tags"] = t["tags"].str.split()
        t = t.explode("tags").dropna()
    r.columns, t.columns = ["u", "i", "r"], ["i", "tag"]
    t["tag"] = t["tag"].astype(str).str.strip().str.lower()
    t = t[t.tag != ""]
    return r.drop_duplicates(["u", "i"]), t


def preparar(base, repo, max_usuarios, seed):
    """Catalog = items with at least one tag and at least one rating."""
    r, t = carregar(base, repo)
    itens = np.array(sorted(set(t.i) & set(r.i)))
    pos = {x: k for k, x in enumerate(itens)}
    r = r[r.i.isin(pos)].copy(); t = t[t.i.isin(pos)].copy()
    r["i"] = r.i.map(pos); t["i"] = t.i.map(pos)
    rel = r.r >= POS[base]
    n, npos = r.groupby("u").size(), r[rel].groupby("u").size()
    ok = np.array(sorted(set(n[n >= MIN_RATINGS].index) & set(npos[npos >= 5].index)))
    elegiveis = len(ok)
    if max_usuarios and len(ok) > max_usuarios:
        ok = np.sort(np.random.default_rng(seed).choice(ok, max_usuarios, replace=False))
    tags = t.groupby("i").tag.apply(list).reindex(range(len(itens))).tolist()
    info = dict(base=base, itens=len(itens), tags=t.tag.nunique(), usuarios_elegiveis=elegiveis, usuarios=len(ok),
                avaliacoes_no_catalogo=len(r), avaliacoes_dos_usuarios=int(r.u.isin(ok).sum()))
    return r, tags, ok, info


# ---------- representations ----------
def l2(x):
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, n, out=np.zeros_like(x), where=n > 0)


def rep_w2v(tags, seed):
    if W2V.get("aleatorio"):                      # control: random vectors, without training
        rg = np.random.default_rng(seed); voc = sorted({t for tl in tags for t in tl})
        wv = dict(zip(voc, rg.normal(size=(len(voc), 100)).astype(np.float32)))
        return np.array([np.mean([wv[t] for t in tl], axis=0) for tl in tags], dtype=np.float32)
    from gensim.models import Word2Vec
    wv = Word2Vec(tags, workers=1, seed=seed, **W2V).wv
    return np.array([np.mean([wv[t] for t in tl], axis=0) for tl in tags], dtype=np.float32)


def rep_sbert(tags):
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(SBERT)
    return m.encode([" ".join(dict.fromkeys(tl)) for tl in tags], batch_size=256, convert_to_numpy=True,
                    show_progress_bar=False).astype(np.float32)


def matriz_tags(tags):
    voc = {t: k for k, t in enumerate(sorted({t for tl in tags for t in tl}))}
    lin = [i for i, tl in enumerate(tags) for _ in set(tl)]
    col = [voc[t] for tl in tags for t in sorted(set(tl))]
    return sp.csr_matrix((np.ones(len(lin), np.float32), (lin, col)), shape=(len(tags), len(voc))), voc


def matriz_sinonimos(voc):
    """S[a,b]=1 if b is a WordNet synonym of a and both are tags of the dataset."""
    from nltk.corpus import wordnet as wn
    lin, col = [], []
    for t, k in voc.items():
        s = {l.name().replace("_", " ").lower() for x in wn.synsets(t.replace(" ", "_")) for l in x.lemmas()} - {t}
        for x in s:
            if x in voc:
                lin.append(k); col.append(voc[x])
    return sp.csr_matrix((np.ones(len(lin), np.float32), (lin, col)), shape=(len(voc), len(voc)))


def pearson_esparso(P, X):
    """Pearson correlation between each profile (dense row of P) and each item (sparse row of X)."""
    V = X.shape[1]
    mx = np.asarray(X.mean(1)).ravel(); sx = np.sqrt(np.maximum(np.asarray(X.multiply(X).sum(1)).ravel() / V - mx ** 2, 0))
    mp = P.mean(1); s_p = P.std(1)
    cov = (X @ P.T).T / V - np.outer(mp, mx)
    d = np.outer(s_p, sx)
    return np.divide(cov, d, out=np.zeros_like(cov), where=d > 1e-12)


# ---------- evaluation ----------
def avaliar(S, excluir, alvo, rng, ks=KS):
    """S: users x items. excluir/alvo: sparse boolean matrices (excluded/target). Returns dict metric@K -> vector over users."""
    S = S.astype(np.float64)
    ex = excluir.tocoo(); S[ex.row, ex.col] = -np.inf
    K = max(ks); n = S.shape[1]
    perm = rng.permutation(n)                     # random tie-breaking
    Sp = S[:, perm]
    top = np.argsort(-Sp, axis=1, kind="stable")[:, :K] if n < 5000 else None
    if top is None:
        c = np.argpartition(-Sp, 4 * K, axis=1)[:, :4 * K]; c.sort(axis=1)
        top = np.take_along_axis(c, np.argsort(-np.take_along_axis(Sp, c, 1), axis=1, kind="stable")[:, :K], 1)
    top = perm[top]
    A = alvo.tocsr(); nrel = np.asarray(A.sum(1)).ravel()
    h = np.array([np.isin(top[k], A.indices[A.indptr[k]:A.indptr[k + 1]]) for k in range(len(top))], float)
    out, desc = {}, 1 / np.log2(np.arange(2, K + 2))
    for k in ks:
        hk = h[:, :k]; m = np.minimum(nrel, k).astype(int)
        out[f"P@{k}"] = hk.mean(1); out[f"R@{k}"] = hk.sum(1) / nrel
        out[f"MAP@{k}"] = (hk * np.cumsum(hk, 1) / np.arange(1, k + 1)).sum(1) / m
        out[f"MRR@{k}"] = np.where(hk.any(1), 1 / (hk.argmax(1) + 1), 0)
        out[f"NDCG@{k}"] = (hk * desc[:k]).sum(1) / np.cumsum(desc)[m - 1]
    return out


def esparsa(df, uidx, n_i, val=None):
    v = np.ones(len(df), np.float32) if val is None else val
    return sp.csr_matrix((v, (df.u.map(uidx), df.i)), shape=(len(uidx), n_i))


def media(M, X):
    """Mean of the rows of X for the items marked in M (zero for users without items)."""
    n = np.maximum(np.asarray(M.sum(1)).ravel(), 1)[:, None]
    return np.asarray((M @ X) / n, dtype=np.float32) if not sp.issparse(X) else np.asarray((M @ X).todense(), np.float32) / n


def rodar(base, a, seed, r, tags, users, reps):
    rng = np.random.default_rng([seed, zlib.crc32(base.encode())])
    n_i = len(tags); uidx = {u: k for k, u in enumerate(users)}
    meu = r[r.u.isin(uidx)].copy(); outros = r[~r.u.isin(uidx)]
    meu["pos"] = meu.r >= POS[base]
    # 60/20/20 division per user, stratified by relevant / nonrelevant
    meu["x"] = rng.random(len(meu)); g = meu.sort_values(["u", "pos", "x"]).groupby(["u", "pos"])
    meu = meu.sort_values(["u", "pos", "x"]); q = (g.cumcount() + 0.5) / g.r.transform("size")
    meu["parte"] = np.where(q <= .6, 0, np.where(q <= .8, 1, 2))
    tem = meu[meu.pos].groupby("u").parte.nunique(); bons = tem[tem == 3].index
    uidx = {u: k for k, u in enumerate(sorted(bons))}; meu = meu[meu.u.isin(uidx)]
    # batches that keep memory use low in LastFM
    lotes = np.array_split(np.arange(len(uidx)), max(1, int(len(uidx) * n_i / 4e7) + 1))
    fase = {}
    for nome, conhecidas, alvo in (("val", (0,), 1), ("teste", (0, 1), 2)):
        c = meu[meu.parte.isin(conhecidas)]
        fase[nome] = dict(fav=esparsa(c[c.pos], uidx, n_i), neg=esparsa(c[c.r <= NEG[base]], uidx, n_i),
                          exc=esparsa(meu[meu.parte != alvo] if nome == "teste" else c, uidx, n_i),
                          alvo=esparsa(meu[(meu.parte == alvo) & meu.pos], uidx, n_i))
    X, SYN = reps["tags"], reps["syn"]

    def medir(f, score):
        F = fase[f]; partes = []; rr = np.random.default_rng(seed)
        for l in lotes:
            partes.append(avaliar(score(F, l), F["exc"][l], F["alvo"][l], rr))
        return {k: np.concatenate([p[k] for p in partes]) for k in partes[0]}

    conf = {}
    conf["Pearson-only"] = lambda F, l: pearson_esparso(media(F["fav"][l], X), X)
    def syn(F, l):
        P = media(F["fav"][l], X); return pearson_esparso(P + np.asarray((SYN.T @ P.T).T), X)
    conf["Pearson-WordNet"] = syn
    idf = np.log((1 + n_i) / (1 + np.asarray(X.sum(0)).ravel())) + 1
    Xi = X @ sp.diags(idf); Xi = sp.diags(1 / np.sqrt(np.asarray(Xi.multiply(Xi).sum(1)).ravel())) @ Xi
    conf["TF-IDF-cosine"] = lambda F, l: np.asarray((Xi @ media(F["fav"][l], Xi.tocsr()).T).T)

    def denso(E, centrar, alpha):
        Z = l2(E - E.mean(1, keepdims=True)) if centrar else l2(E)
        def f(F, l):
            p = media(F["fav"][l], E)
            if alpha: p = p - alpha * media(F["neg"][l], E)
            return (p - p.mean(1, keepdims=True) if centrar else p) @ Z.T / np.maximum(np.linalg.norm(p, axis=1, keepdims=True), 1e-12)
        return f
    alphas = {}
    for nome, E in reps["densas"].items():
        conf[f"{nome}-cosine"] = denso(E, False, 0); conf[f"{nome}-Pearson"] = denso(E, True, 0)
        v = {al: medir("val", denso(E, False, al))["NDCG@10"].mean() for al in ALPHAS}
        alphas[nome] = max(v, key=v.get)
        conf[f"{nome}-negative"] = denso(E, False, alphas[nome])
        conf[f"{nome}-negative-0.5"] = denso(E, False, 0.5)   # fixed weight

    # collaborative baselines: other users + known ratings of the evaluated users
    op = outros[outros.r >= POS[base]]; ou = {u: k for k, u in enumerate(op.u.unique())}
    O = esparsa(op, ou, n_i) if len(op) else sp.csr_matrix((0, n_i), dtype=np.float32)
    T = sp.vstack([fase["teste"]["fav"], O]).tocsr()
    pop = np.asarray(T.sum(0)).ravel()
    conf["Popularity"] = lambda F, l: np.tile(pop, (len(l), 1))
    conf["Random"] = lambda F, l: np.random.default_rng(seed + 1).random((len(l), n_i))
    C = (T.T @ T).tocsr(); C.setdiag(0); C.eliminate_zeros()
    d = 1 / np.sqrt(np.maximum(pop, 1)); C = sp.diags(d) @ C @ sp.diags(d)
    conf["ItemKNN"] = lambda F, l: np.asarray((F["fav"][l] @ C).todense())
    if not a.sem_bpr:
        from implicit.cpu.bpr import BayesianPersonalizedRanking as BPR
        m = BPR(factors=64, learning_rate=0.05, regularization=0.01, iterations=100, random_state=seed, num_threads=1)
        m.fit(T.astype(np.float32), show_progress=False)
        conf["BPR"] = lambda F, l: m.user_factors[l] @ m.item_factors.T

    saida = []
    for nome, f in conf.items():
        x = pd.DataFrame(medir("teste", f)); x.insert(0, "usuario", sorted(uidx))
        x.insert(0, "config", nome); x.insert(0, "seed", seed); x.insert(0, "base", base); saida.append(x)
    return pd.concat(saida), alphas, len(uidx)


def main():
    p = argparse.ArgumentParser(); p.add_argument("--repo", required=True); p.add_argument("--saida", default="resultados")
    p.add_argument("--bases", nargs="+", default=["MovieLens", "LastFM", "Goodreads"])
    p.add_argument("--seeds", type=int, default=5); p.add_argument("--max-usuarios", type=int, default=5000)
    p.add_argument("--sem-bert", action="store_true"); p.add_argument("--sem-bpr", action="store_true")
    p.add_argument("--w2v-forte", action="store_true", help="skip-gram, 300 dimensions, 30 epochs (sensitivity analysis)")
    p.add_argument("--so-bert", action="store_true", help="runs BERT without Word2Vec")
    p.add_argument("--w2v-aleatorio", action="store_true", help="control: random tag vectors, without training")
    a = p.parse_args()
    if a.w2v_aleatorio: W2V.clear(); W2V.update(aleatorio=True)
    if a.w2v_forte: W2V.clear(); W2V.update(W2V_FORTE)
    os.makedirs(a.saida, exist_ok=True)
    try:
        from nltk.corpus import wordnet as wn; wn.synsets("car")
    except LookupError:
        import nltk; nltk.download("wordnet")
    infos, tudo, al = [], [], []
    for base in a.bases:
        r, tags, users, info = preparar(base, a.repo, a.max_usuarios, 0)
        X, voc = matriz_tags(tags); S = matriz_sinonimos(voc)
        info["pares_de_sinonimos"] = S.nnz; print(info, flush=True)
        E = None if a.sem_bert else rep_sbert(tags)
        for seed in range(a.seeds):
            t0 = time.time(); reps = dict(tags=X, syn=S, densas={"Word2Vec": rep_w2v(tags, seed + 1)})
            if E is not None: reps["densas"]["BERT"] = E
            if a.so_bert: del reps["densas"]["Word2Vec"]
            for k in list(reps["densas"]):        # subtracts the mean vector of the catalog (no user data)
                reps["densas"][k + "-centered"] = reps["densas"][k] - reps["densas"][k].mean(0)
            d, alphas, n = rodar(base, a, seed, r, tags, users, reps)
            tudo.append(d); info["usuarios_avaliados"] = n; al += [dict(base=base, seed=seed, modelo=k, alpha=v) for k, v in alphas.items()]
            print(f"  seed {seed}: {n} usuarios, alpha {alphas}, {time.time() - t0:.0f} s", flush=True)
        infos.append(info)
    d = pd.concat(tudo); met = [c for c in d.columns if "@" in c]
    d.groupby(["base", "config", "usuario"], sort=False)[met].mean().round(5).to_csv(f"{a.saida}/por_usuario.csv.gz")
    m = d.groupby(["base", "config", "seed"], sort=False)[met].mean()
    m.to_csv(f"{a.saida}/por_seed.csv")
    m.groupby(["base", "config"], sort=False).mean().round(4).to_csv(f"{a.saida}/medias.csv")
    pd.DataFrame(infos).to_csv(f"{a.saida}/bases.csv", index=False); pd.DataFrame(al).to_csv(f"{a.saida}/alphas.csv", index=False)
    print(m.groupby(["base", "config"], sort=False).mean()[["P@10", "R@10", "MAP@3", "MAP@5", "MAP@10", "MRR@10", "NDCG@10"]].round(4).to_string())


if __name__ == "__main__":
    main()
