import pandas as pd
import random
import nltk
from scipy.stats import pearsonr
import numpy as np
from nltk.corpus import wordnet as wn
from sklearn.metrics import average_precision_score
import glob #é uma biblioteca para manipulação de pastas
import gensim
from sklearn.metrics.pairwise import cosine_similarity

nltk.download('wordnet')#dicionario de sinonimos

## PRÉ PROCESSAMENTO

# https://grouplens.org/datasets/movielens/latest/ ml-latest-small
# Load the MovieLens small dataset (ratings, movies, tags)

ratings = pd.read_csv('ratings.csv')#lendo CSV's
movies = pd.read_csv('movies.csv')
tags = pd.read_csv('tags.csv')

# ratings = pd.read_csv('movie_lens_maior/ml-latest/ratings.csv')#lendo CSV's
# movies = pd.read_csv('movie_lens_maior/ml-latest/movies.csv')
# tags = pd.read_csv('movie_lens_maior/ml-latest/tags.csv')

num_movies = movies.shape[0]#pega numero de filmes

# Alternatively, you can use the len function
# num_movies = len(movies)

print(f"Number of movies in the dataset: {num_movies}")

# Filter users who have rated at least 20 movies
#aqui ele filtra usuario com pelomenos 20 filmes avaliados e os considera como users validos
user_rating_counts = ratings['userId'].value_counts()
valid_users = user_rating_counts[user_rating_counts >= 20].index
filtered_ratings = ratings[ratings['userId'].isin(valid_users)]#filtrando avaliações para usuarios com mais de 20 filmes avaliados

#fim pré processamento

# Calculate average ratings for each movie
movie_avg_ratings = filtered_ratings.groupby('movieId')['rating'].mean()#pega a media de avaliação de cada filme

# Define the number of top-rated movies to consider
num_top_rated_movies = 10#define quantos filmes preferidos por usuarios serao usados (5)

# Initialize dictionaries to store top-rated movies and user profiles
top_rated_movies_per_user = {}
user_profiles = {}
better = worse = 0

# Iterate over users and select their top-rated movies
#para cada usuario, pegar pegar 3 filmes preferidos dele e adicionar ao vetor
for user_id, user_group in filtered_ratings.groupby('userId'):
    top_rated_movies = user_group.groupby('movieId')['rating'].mean().nlargest(num_top_rated_movies).index
    top_rated_movies_per_user[user_id] = top_rated_movies.tolist()

# Create a set of all movie IDs in the dataset
all_movie_ids = set(movies['movieId'])

# Extract tags and genres for top-rated movies
user_tags = {}
user_genres = {}
#pega o vetor de todos os filmes e para cada filme favorito ele cria as tags
#que serao usadas para popular o modelo do usuarios
for user_id, movie_list in top_rated_movies_per_user.items():
    user_tags[user_id] = tags[tags['movieId'].isin(movie_list)]['tag'].tolist()
    user_genres[user_id] = movies[movies['movieId'].isin(movie_list)]['genres'].str.split('|', expand=True).values.flatten().tolist()

# Generate user profiles for all valid users
#cria o modelo do usuario para todos os usuarios validos. ele adiciona tags e generos ao perfil do cara
for user_id in valid_users:
    #pega tags e generos aleatorios e o modelo final é a lista de tags e a lista de generos
    selected_tags = random.sample(user_tags[user_id], k=min(20, len(user_tags[user_id])))
    selected_genres = random.sample(user_genres[user_id], k=min(3, len(user_genres[user_id])))
    user_profiles[user_id] = {'tags': selected_tags, 'genres': selected_genres}


#abordagem 2
arraySentencas = []

for user_id in valid_users:
    tags_list = user_tags.get(user_id, [])
    genres_list = user_genres.get(user_id, [])
    sentenca = tags_list + genres_list
    #print(user_tags, user_genres)
    # if sentenca:
    #     arraySentencas.append([token.lower() for token in sentenca])
    if sentenca and isinstance(sentenca, list):
        arraySentencas.append([token.lower() for token in sentenca if isinstance(token, str)])

modelo_w2v_abordagem_2 = gensim.models.Word2Vec(arraySentencas, vector_size=100, window=5, min_count=1, workers=8, epochs=10)
#######abordagem 2#############


# Define the number of random movies to add
num_random_movies = 100

# Initialize the candidate_movies dictionary
candidate_movies = {}

# Add random movies to candidate_movies for each user
# Ensure all_movie_ids is a set
all_movie_ids = set(all_movie_ids)
#adiciona os filmes favoritos e aleatorios no conjunto de filmes candidatos
for user_id, user_rated_movies in top_rated_movies_per_user.items():
    # Ensure user_rated_movies is a set
    #"conjunto verdade"
    user_rated_movies_set = set(user_rated_movies)

    # Get available movies for sampling
    available_movies = list(all_movie_ids - user_rated_movies_set)

    # Ensure we don't sample more than what's available
    num_samples = min(num_random_movies, len(available_movies))

    # Sample random movies
    random_movies = random.sample(available_movies, num_samples)

    # Store result
    #a lista de filmes candidatos é a lista de filmes aleatorios e a lista do conjunto verdade (user_rated_movies)
    #user_rated_movies é a lista que realmente foi preterida pelo usuario
    candidate_movies[user_id] = list(user_rated_movies) + random_movies


print("\nTreinando o modelo Word2Vec...")

# Criamos "frases" onde cada frase é a lista de tags de um filme
tags['tag'] = tags['tag'].str.lower()
print("tags:", tags.head())
sentences = tags.groupby('movieId')['tag'].apply(list).values.tolist()
print("Sentences:", sentences[:5])
# Treina o modelo Word2Vec
# vector_size: dimensão dos vetores
# window: quantas tags vizinhas considerar
# min_count: ignora tags que aparecem menos que X vezes
# workers: número de threads para acelerar o treinamento
w2v_model = gensim.models.Word2Vec(sentences, vector_size=100, window=5, min_count=1, workers=8, epochs=10) #fazer interações modificando os hiperparâmetros. (ajuste de hiperparâmetros)
print("Modelo Word2Vec:", w2v_model)
print("Vocabulário do modelo Word2Vec:", w2v_model.wv.index_to_key[:10])  # Exibe as 10 primeiras palavras do vocabulário
print("Palavras mais similares a 'superhero':", w2v_model.wv.most_similar(positive='superhero', topn=10))

# Initialize variables to store the overall results
total_overlap_count = 0#filmes que foram favoritos(conjunto verdade) e que tambem foram indicados pelo modelo de recomedação
total_overlap_count_syns = 0#mesmo de cima porem rodando com sinonimo
precision_pearson = 0
precision_syns = 0

precision_w2v = 0
recall_w2v = 0
f1_total_w2v = 0
mrr_w2v_total = 0

mrr_pearson_total = 0
mrr_syns_total = 0
# Iterate over users
for _ in range(50):
    # Choose a random user ID from the valid users
    target_user_id = random.choice(valid_users)

    user_profile_vector = []
    #preenchendo perfil de usuário
    for tag in tags['tag'].unique():
        user_profile_vector.append(int(tag in user_profiles[target_user_id]['tags']))
    for genre in movies['genres'].str.split('|', expand=True).stack().unique():
        user_profile_vector.append(int(genre in user_profiles[target_user_id]['genres']))

    # Step 2: Calculate Movie Profiles for Candidate Movies
    #pega os dados do filme e adiciona ao dicionario
    movie_profiles = {}  # Dictionary to store movie profiles
    for movie_id in candidate_movies[target_user_id]:
        movie_row = movies[movies['movieId'] == movie_id].iloc[0]
        movie_tags = set(tags[tags['movieId'] == movie_id]['tag'])
        movie_genres = set(movie_row['genres'].split('|'))
        profile = []
        for tag in tags['tag'].unique():
            profile.append(int(tag in movie_tags))
        for genre in movies['genres'].str.split('|', expand=True).stack().unique():
            profile.append(int(genre in movie_genres))
        movie_profiles[movie_id] = profile

    # Step 3: Calculate Pearson Similarity with Movie Profiles
    #fazendo comparação de similiradade entre o perfil do filme e o perfil do usuario usando similaridade de pearson
    similarities_pearson = {}
    for movie_id, movie_profile in movie_profiles.items():
        user_profile_array = np.array(user_profile_vector)
        movie_profile_array = np.array(movie_profile)

        # Calculate Pearson Similarity
        pearson_similarity = pearsonr(user_profile_array, movie_profile_array)[0]
        similarities_pearson[movie_id] = pearson_similarity

    # Step 4: Sort and Recommend
    #ordena e organiza a lista
    recommendations_pearson = sorted(similarities_pearson.keys(), key=lambda x: similarities_pearson[x], reverse=True)[:3]

    # Get the top-rated movies for the target user
    #faz um set para pegar os filmes unicos
    top_rated_movies = set(top_rated_movies_per_user[target_user_id])

    # Get the recommended movies for the target user
    recommended_movies_pearson = set(recommendations_pearson)

    # Calculate the overlapping movies
    #conta quantos tem na intersecção entre os filmes preferidos do usuario e os que foram recomendados
    overlap_count = len(top_rated_movies.intersection(recommended_movies_pearson))

    # Calculate precision for Pearson
    precision_pearson += overlap_count / num_top_rated_movies

    total_overlap_count += overlap_count

    rr_pearson = 0
    for rank, movie_id in enumerate(recommendations_pearson, start=1):
        if movie_id in top_rated_movies:
            rr_pearson = 1 / rank
        break
    mrr_pearson_total += rr_pearson

    # ----------- SYNS -----------

    expanded_tags = []
    expanded_genres = []

    # Function to find synonyms of a word using NLTK's WordNet
    #pra cada palavra jogada, é criada uma lista de sinonimos
    def get_synonyms(word):
        synonyms = []
        if word is not None:
            synonyms.append(word)
            synsets = wn.synsets(word.lower())  # Convert word to lowercase and get synsets
            for syn in synsets:
                for lemma in syn.lemmas():
                    synonyms.append(lemma.name())
        return list(set(synonyms))
    

    ##############abordagem 2###############
    def get_mean_vector(words, model):
        #vectors = [model.wv[word.lower()] for word in words if word.lower() in model.wv]
        vectors = [
            model.wv[word.lower()]
            for word in words
            if isinstance(word, str) and word.lower() in model.wv
        ]
        if vectors:
            return np.mean(vectors, axis=0).reshape(1, -1)
        #np.mean([w2v_model.wv[tag] for tag in user_profile_tags_w2v], axis=0).reshape(1, -1)
        else:
            return np.zeros(model.vector_size)
    ##############abordagem 2###########


    #faz o tratamento de sinonimos nas tags e nos generos
    #a proposta aqui é tratar o problema das sinonimias, ele tem a lista de tags
    #no modelo do usuario, para cada tag ele pegava a lista de sinonimos e adicionava
    #essa lista de sinonimos ao que ele chamou de modelo expandido, que é a lista de tags/generos + seus sinonimos
    #Entao, ele sabe que tags e generos sinonimas serao usadas a fim de aumentar a similaridade
    for tag in user_profiles[target_user_id]['tags']:
        synonyms = get_synonyms(tag)
        expanded_tags.extend(synonyms)
        
    #criando perfil expandido so que com os sinonimos
    for genre in user_profiles[target_user_id]['genres']:
        synonyms = get_synonyms(genre)
        expanded_genres.extend(synonyms)

    user_profile_vector_syns = []
    for tag in tags['tag'].unique():
        user_profile_vector_syns.append(int(tag in expanded_tags))
    for genre in movies['genres'].str.split('|', expand=True).stack().unique():
        user_profile_vector_syns.append(int(genre in expanded_genres))

    # Step 3: Calculate Pearson Similarity with Movie Profiles (for synonyms)
    similarities_syns_pearson = {}
    for movie_id, movie_profile in movie_profiles.items():
        user_profile_array = np.array(user_profile_vector_syns)
        movie_profile_array = np.array(movie_profile)

        # Calculate Pearson Similarity
        pearson_similarity = pearsonr(user_profile_array, movie_profile_array)[0]
        similarities_syns_pearson[movie_id] = pearson_similarity

    # Step 4: Sort and Recommend (for synonyms)
    recommendations_syns_pearson = sorted(similarities_syns_pearson.keys(), key=lambda x: similarities_syns_pearson[x], reverse=True)[:3]

    # Get the top-rated movies for the target user
    top_rated_movies_syns = set(top_rated_movies_per_user[target_user_id])

    # Get the recommended movies for the target user (for synonyms)
    recommended_movies_syns_pearson = set(recommendations_syns_pearson)

    # Calculate the overlapping movies (for synonyms)
    overlap_count_syns = len(top_rated_movies_syns.intersection(recommended_movies_syns_pearson))

    # Calculate precision for Synonyms Pearson
    precision_syns += overlap_count_syns / num_top_rated_movies

    total_overlap_count_syns += overlap_count_syns

    rr_syns = 0
    for rank, movie_id in enumerate(recommendations_syns_pearson, start=1):
        if movie_id in top_rated_movies_syns:
            rr_syns = 1 / rank
        break
    mrr_syns_total += rr_syns
    ################### Word2Vec Implementation
    # Calculate word2vec recommendations
    user_profile_tags_w2v = [tag for tag in user_profiles[target_user_id]['tags'] if tag in w2v_model.wv]
    if not user_profile_tags_w2v:
        continue # Pula o usuário se nenhuma de suas tags está no vocabulário do modelo
    
    user_profile_vector_w2v = np.mean([w2v_model.wv[tag] for tag in user_profile_tags_w2v], axis=0)
    
    # 2. Calcular similaridade com os filmes candidatos
    similarities_w2v = {}
    for movie_id in candidate_movies[target_user_id]:
        movie_tags_w2v = [tag for tag in tags[tags['movieId'] == movie_id]['tag'].tolist() if tag in w2v_model.wv]
        
        if movie_tags_w2v:
            movie_vector_w2v = np.mean([w2v_model.wv[tag] for tag in movie_tags_w2v], axis=0)
            # Garante que os vetores não sejam constantes (desvio padrão zero), o que causa erro em pearsonr
        #    if np.std(user_profile_vector_w2v) > 0 and np.std(movie_vector_w2v) > 0:
                # *** ALTERAÇÃO PRINCIPAL AQUI ***
                # Usamos pearsonr. Ele retorna (coeficiente, p-valor). Pegamos apenas o coeficiente.
                # Os vetores já são 1D, então não precisam de reshape.
            pearson_corr, _ = pearsonr(user_profile_vector_w2v, movie_vector_w2v)
            similarities_w2v[movie_id] = pearson_corr
        #    else:
        #        similarities_w2v[movie_id] = 0 # Similaridade nula se um dos vetores for constante
        else:
            similarities_w2v[movie_id] = 0
            
    # 3. Ordenar e recomendar
    recommendations_w2v = sorted(similarities_w2v.keys(), key=lambda x: similarities_w2v[x], reverse=True)[:num_top_rated_movies]
    
    # 4. Calcular métricas para o Word2Vec
    top_rated_movies = set(top_rated_movies_per_user[target_user_id])
    recommended_movies_w2v = set(recommendations_w2v)
    
    overlap_count_w2v = len(top_rated_movies.intersection(recommended_movies_w2v))
    
    precision_w2v += overlap_count_w2v / num_top_rated_movies
    recall_w2v += overlap_count_w2v / len(top_rated_movies)
    
    if (precision_w2v + recall_w2v) > 0:
        f1_w2v = 2 * (precision_w2v * recall_w2v) / (precision_w2v + recall_w2v)
    else:
        f1_w2v = 0
    f1_total_w2v += f1_w2v
    
    rr_w2v = 0
    for rank, movie_id in enumerate(recommendations_w2v, start=1):
        if movie_id in top_rated_movies:
            rr_w2v = 1 / rank
            break
    mrr_w2v_total += rr_w2v
    #fim word2vec 


######abordagem 2###############
user_vector_abordagem_2 = get_mean_vector(user_profiles[target_user_id]['tags'] + user_profiles[target_user_id]['genres'], modelo_w2v_abordagem_2)

movie_vectors_abordagem_2 = {}
for movie_id in candidate_movies[target_user_id]:
    movie_tags = tags[tags['movieId'] == movie_id]['tag'].tolist()
    movie_genres = movies[movies['movieId'] == movie_id]['genres'].iloc[0].split('|')
    movie_vectors_abordagem_2[movie_id] = get_mean_vector(movie_tags + movie_genres, modelo_w2v_abordagem_2)
######abordagem 2###############

#######abordagem 2###############
# similarities_w2v_abordagem_2 = {}
# for movie_id, vector in movie_vectors_abordagem_2.items():
#     similarity = cosine_similarity([user_vector_abordagem_2], [vector])[0][0]
#     similarities_w2v_abordagem_2[movie_id] = similarity

# recommendations_w2v_abordagem_2 = sorted(similarities_w2v_abordagem_2, key=similarities_w2v_abordagem_2.get, reverse=True)[:num_top_rated_movies]

top_rated_movies_abordagem_2 = set(top_rated_movies_per_user[target_user_id])
#recommended_movies_w2v_abordagem_2 = set(recommendations_w2v_abordagem_2)
print("\n")
print(f"Top rated movies for user {target_user_id}: {top_rated_movies_abordagem_2}")
# print(f"Recommended movies for user {target_user_id} using Word2Vec: {recommended_movies_w2v_abordagem_2}")
# overlap_count_w2v_abordagem_2 = len(top_rated_movies_abordagem_2.intersection(recommended_movies_w2v_abordagem_2))
# print(f"Overlap count for user {target_user_id}: {overlap_count_w2v_abordagem_2}")
# print("\n")

# precision_w2v_abordagem_2 = overlap_count_w2v_abordagem_2 / num_top_rated_movies
#######abordagem 2###############

# Calculate Mean Average Precision (MAP) for both Pearson and Synonyms
map_pearson = precision_pearson / 100
map_syns = precision_syns / 100

print(f"Mean Average Precision (MAP) for recommended_movies_pearson: {map_pearson:.2f}")
print(f"Mean Average Precision (MAP) for recommended_movies_syns_pearson: {map_syns:.2f}")
print(f"MRR (Pearson) recommended_movies_pearson: {mrr_pearson_total / 100:.2f}")
print(f"MRR (Pearson com sinônimos) recommended_movies_syns_pearson: {mrr_syns_total / 100:.2f}")
############
map_w2v = precision_w2v / 100
recall_w2v_avg = recall_w2v / 100
f1_w2v_avg = f1_total_w2v / 100
mrr_w2v_avg = mrr_w2v_total / 100

print("\nResultados com Word2Vec:")
print(f"Mean Average Precision (MAP): {map_w2v:.2f}")
print(f"Recall Médio: {recall_w2v_avg:.2f}")
print(f"F1-score Médio: {f1_w2v_avg:.2f}")
print(f"MRR (Mean Reciprocal Rank): {mrr_w2v_avg:.2f}")

#############abordagem 2
#map_w2v_abordagem_2 = precision_w2v_abordagem_2 / 100
#print(f"Mean Average Precision (MAP) for recommended_movies_w2v_abordagem_2: {map_w2v_abordagem_2:.2f}")