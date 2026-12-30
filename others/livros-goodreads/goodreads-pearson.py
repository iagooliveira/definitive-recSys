import pandas as pd
import random
import nltk
from scipy.stats import pearsonr
import numpy as np
from nltk.corpus import wordnet as wn
import warnings

# --- 1. configs iniciais ---
nltk.download('wordnet', quiet=True)
warnings.filterwarnings("ignore", category=RuntimeWarning)

# --- 2. func sinonimos  (WordNet) ---
def get_synonyms(word):
    """Retorna uma lista de sinônimos para uma tag usando o WordNet."""
    synonyms = {word} # Usa set para evitar duplicados e incluir a proprria palavra
    if isinstance(word, str):
        try:
            # Busca sinonimos, que sao (lemmas) no WordNet
            for syn in wn.synsets(word.lower()):
                for lemma in syn.lemmas():
                    # adiciona substituindo _ por espaco (ex: science_fiction -> science fiction) normalizar
                    synonyms.add(lemma.name().replace('_', ' '))
                    if len(synonyms) > 1:
                        print(f"Tag original: {word} -> Expandida para: {synonyms}")
        except Exception:
            pass
    return list(synonyms)

# --- 3. parte de limpeza e pre-processamento ---

print("Carregando base de dados de Livros...")

try:
    # Carregando os arquivos
    books_df = pd.read_csv('livros-goodreads/livros.csv')
    ratings_df = pd.read_csv('livros-goodreads/ratings_livros.csv')
    tags_df = pd.read_csv('livros-goodreads/tags_relacionadas.csv')
    
    print("Arquivos carregados.")
except FileNotFoundError as e:
    print(f"ERRO: Arquivo nao encontrado: {e.filename}")
    exit()

# Padronizando nomes das colunas para facilitar o codigo
# ex--> item_id -> bookId
books = books_df.rename(columns={'item_id': 'bookId', 'title': 'title'})
ratings = ratings_df.rename(columns={'user_id': 'userId', 'item_id': 'bookId'})
tags = tags_df.rename(columns={'user_id': 'userId', 'item_id': 'bookId', 'tag': 'tag'})

# limpa nas tags (minusculo e converter para string)
tags['tag'] = tags['tag'].astype(str).str.lower()

print(f"Total de livros: {len(books)}")
print(f"Total de avaliacoes: {len(ratings)}")
print(f"Total de tags atribuidas: {len(tags)}")

# --- 4. FILTRAGEM DE USUARIOS E PERFIS ---

# Filtra usuarios com pelo menos 20 avaliacoes (para garantir consistencia do perfil)
user_rating_counts = ratings['userId'].value_counts()
valid_users = user_rating_counts[user_rating_counts >= 20].index
filtered_ratings = ratings[ratings['userId'].isin(valid_users)]

print(f"Usuários considerados validos (>= 20 avaliacoes): {len(valid_users)}")

# Input do usuário para o número de recomendacoes
while True:
    try:
        n_input = input("\nQuantos livros recomendar: ")
        num_top_rated = int(n_input)
        if num_top_rated > 0: break
    except ValueError:
        print("Digite um número inteiro válido.")

# 4.1 Identificar os livros favoritos de cada usuário (Ground Truth)
top_rated_books_per_user = {}
# Agrupa por usuário e pega os N livros com maior nota
for user_id, group in filtered_ratings.groupby('userId'):
    top_books = group.nlargest(num_top_rated, 'rating')['bookId'].tolist()
    top_rated_books_per_user[user_id] = top_books

# 4.2 Construir o Perfil do Usuário (Baseado APENAS em Tags)
# Coleta todas as tags dos livros que o usuário gostou
user_tags_collection = {}

# Mapeia tags por livro para acesso rápido
# Cria um dicionário: {bookId: ['tag1', 'tag2', ...]}
book_tags_map = tags.groupby('bookId')['tag'].apply(list).to_dict()

print("Construindo perfis de usuários...")
for user_id, favorite_books in top_rated_books_per_user.items():
    current_user_tags = []
    for book_id in favorite_books:
        # Pega as tags desse livro (se existirem)
        book_tags = book_tags_map.get(book_id, [])
        current_user_tags.extend(book_tags)
    
    user_tags_collection[user_id] = current_user_tags

# Gera o perfil final (Amostra de 20 tags para nao ficar muito pesado)
user_profiles = {}
for user_id in valid_users:
    tags_list = user_tags_collection.get(user_id, [])
    if tags_list:
        # Pega até 20 tags aleatórias dos favoritos do usuário
        selected_tags = random.sample(tags_list, k=min(20, len(tags_list)))
        user_profiles[user_id] = {'tags': selected_tags}

# --- 5. preparando O ALGORITMO ---

# Cria o vocabulario global de tags (todas as tags unicas existentes)
all_unique_tags = tags['tag'].unique()
print(f"Vocabulário de tags único: {len(all_unique_tags)}")

# Conjunto de todos os IDs de livros
all_book_ids = set(books['bookId'])

# Define quantos livros aleatórios adicionar aos candidatos
num_random_books = 100
candidate_books = {}

# Lista de usuários prontos para teste
runnable_users = list(user_profiles.keys())

# Gera candidatos para cada usuário (Favoritos + Aleatórios)
for user_id in runnable_users:
    favorites = set(top_rated_books_per_user[user_id])
    available = list(all_book_ids - favorites)
    
    # Se houver livros suficientes, pega 100 aleatórios, senao pega todos
    sample_size = min(num_random_books, len(available))
    random_selection = random.sample(available, sample_size)
    
    candidate_books[user_id] = list(favorites) + random_selection

# --- 6. loop de avaliacaop ---

# Métricas
metrics = {
    "Pearson": {"precision": 0, "recall": 0, "mrr": 0},
    "Synonyms": {"precision": 0, "recall": 0, "mrr": 0}
}

num_iterations = 50
print(f"\nIniciando avaliacao com {num_iterations} iteracoes...")

# Cache simples para vetores de itens (para nao recalcular toda vez)
# {bookId: numpy_array}
item_vector_cache = {}

for i in range(num_iterations):
    print(f"  Iteracao {i+1}/{num_iterations}...", end='\r')
    
    if not runnable_users: break
    target_user_id = random.choice(runnable_users)
    
    # Conjunto verdade (Livros que o usuário realmente gosta)
    ground_truth = set(top_rated_books_per_user[target_user_id])
    candidates = candidate_books[target_user_id]
    
    # --- ABORDAGEM 1: PEARSON (TAG-BASED) ---
    
    # 1. Vetor do Usuário (Binário: 1 se tem a tag, 0 se nao)
    user_profile_tags = set(user_profiles[target_user_id]['tags'])
    user_vector = np.array([1 if t in user_profile_tags else 0 for t in all_unique_tags])
    
    similarities_pearson = {}
    
    # Só calcula se o vetor do usuário nao for tudo zero ou tudo um (desvio padrao > 0)
    if np.std(user_vector) > 0:
        for book_id in candidates:
            # 2. Vetor do Livro
            if book_id not in item_vector_cache:
                book_item_tags = set(book_tags_map.get(book_id, []))
                book_vector = np.array([1 if t in book_item_tags else 0 for t in all_unique_tags])
                item_vector_cache[book_id] = book_vector
            else:
                book_vector = item_vector_cache[book_id]
            
            # 3. Cálculo de Pearson
            if np.std(book_vector) > 0:
                corr, _ = pearsonr(user_vector, book_vector)
                similarities_pearson[book_id] = corr if not np.isnan(corr) else 0
            else:
                similarities_pearson[book_id] = 0
    
    # Ordenar e Recomendar
    recs_pearson = sorted(similarities_pearson, key=similarities_pearson.get, reverse=True)[:num_top_rated]
    
    # metricas com pearson
    overlap = len(ground_truth.intersection(set(recs_pearson)))
    metrics["Pearson"]["precision"] += overlap / num_top_rated
    if len(ground_truth) > 0:
        metrics["Pearson"]["recall"] += overlap / len(ground_truth)
    
    for rank, book_id in enumerate(recs_pearson, 1):
        if book_id in ground_truth:
            metrics["Pearson"]["mrr"] += 1 / rank
            break

    # --- ABORDAGEM 2: pearson CoM sinonimos ---
    
    # 1. Expandir perfil do usuário com sinônimos
    expanded_tags = set()
    for tag in user_profiles[target_user_id]['tags']:
        expanded_tags.update(get_synonyms(tag)) # Adiciona tag original + sinonimos
    
    # Vetor do usuario expeandido
    user_vector_syns = np.array([1 if t in expanded_tags else 0 for t in all_unique_tags])
    
    similarities_syns = {}
    
    if np.std(user_vector_syns) > 0:
        for book_id in candidates:
            # Reutiliza o vetor do livro do cache (o livro nao muda, so o usuário q expandiu)
            book_vector = item_vector_cache[book_id]
            
            if np.std(book_vector) > 0:
                corr, _ = pearsonr(user_vector_syns, book_vector)
                similarities_syns[book_id] = corr if not np.isnan(corr) else 0
            else:
                similarities_syns[book_id] = 0
                
    # Ordenar e recomendar os sinonimosds
    recs_syns = sorted(similarities_syns, key=similarities_syns.get, reverse=True)[:num_top_rated]
    
    # metricas e sinonimos
    overlap_syns = len(ground_truth.intersection(set(recs_syns)))
    metrics["Synonyms"]["precision"] += overlap_syns / num_top_rated
    if len(ground_truth) > 0:
        metrics["Synonyms"]["recall"] += overlap_syns / len(ground_truth)
        
    for rank, book_id in enumerate(recs_syns, 1):
        if book_id in ground_truth:
            metrics["Synonyms"]["mrr"] += 1 / rank
            break

print("\n\nAvaliacao concluida.")

# resultados

print(f"\n--- Resultados Finais interacoes: {num_iterations}) ---")

# Normaliza as métricas
for method in metrics:
    for metric in metrics[method]:
        metrics[method][metric] /= 100

print(f"\n1. Abordagem padrao:")
print(f"   MAP:    {metrics['Pearson']['precision']:.3f}".replace('.', ','))
print(f"   Recall: {metrics['Pearson']['recall']:.3f}".replace('.', ','))
print(f"   MRR:    {metrics['Pearson']['mrr']:.3f}".replace('.', ','))

print(f"\n2. Abordagem padrao + sinonimos (WordNet (conforme explicado em reuniao)):")
print(f"   MAP:    {metrics['Synonyms']['precision']:.3f}".replace('.', ','))
print(f"   Recall: {metrics['Synonyms']['recall']:.3f}".replace('.', ','))
print(f"   MRR:    {metrics['Synonyms']['mrr']:.3f}".replace('.', ','))