import pandas as pd
import random
import nltk
from scipy.stats import pearsonr
import numpy as np
from nltk.corpus import wordnet as wn
from sklearn.metrics import average_precision_score
from scipy.spatial.distance import jaccard

nltk.download('wordnet')#dicionario de sinonimos
## PRÉ PROCESSAMENTO

# https://grouplens.org/datasets/movielens/latest/ ml-latest-small
# Load the MovieLens small dataset (ratings, movies, tags)

ratings = pd.read_csv('ratings.csv')#lendo CSV's
movies = pd.read_csv('movies.csv')
tags = pd.read_csv('tags.csv')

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
num_top_rated_movies = 10 #define quantos filmes preferidos por usuarios serao usados (3)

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


# Initialize variables to store the overall results
total_overlap_count = 0#filmes que foram favoritos(conjunto verdade) e que tambem foram indicados pelo modelo de recomedação
total_overlap_count_syns = 0#mesmo de cima porem rodando com sinonimo

total_overlap_count_jaccard = 0
total_overlap_count_jaccard_syns = 0

precision_pearson = 0
precision_syns = 0

precision_jaccard = 0
precision_jaccard_syns = 0

recall_jaccard = 0
recall_jaccard_syns = 0

f1_total_jaccard = 0
f1_total_jaccard_syns = 0

mrr_jaccard = 0
mrr_jaccard_syns = 0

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

    #### JACCARD ###

    def jaccard_similarity(set1, set2):
        set1 = set(set1)
        set2 = set(set2)
        return len(set1.intersection(set2)) / len(set1.union(set2)) if set1 or set2 else 0

    similarities_jaccard = {}
    for movie_id, movie_profile in movie_profiles.items():
        user_profile_array_jaccard = np.array(user_profile_vector)
        movie_profile_array_jaccard = np.array(movie_profile)
        # Calculate jaccard Similarity
        jaccard_similarity_index = jaccard(user_profile_array_jaccard, movie_profile_array_jaccard)#jaccard_similarity(user_profile_array_jaccard, movie_profile_array_jaccard)#[0]
        similarities_jaccard[movie_id] = jaccard_similarity_index

    #### --- JACCARD --- ###

    # Step 4: Sort and Recommend
    #ordena e organiza a lista
    recommendations_pearson = sorted(similarities_pearson.keys(), key=lambda x: similarities_pearson[x], reverse=True)[:num_top_rated_movies]

    #### JACCARD ###
    recommendations_jaccard = sorted(similarities_jaccard.keys(), key=lambda x: similarities_jaccard[x], reverse=True)[:num_top_rated_movies]

    # Get the top-rated movies for the target user
    #faz um set para pegar os filmes unicos
    top_rated_movies = set(top_rated_movies_per_user[target_user_id])

    # Get the recommended movies for the target user
    recommended_movies_pearson = set(recommendations_pearson)

    #### JACCARD ###
    recommended_movies_jaccard = set(recommendations_jaccard)

    # Calculate the overlapping movies
    #conta quantos tem na intersecção entre os filmes preferidos do usuario e os que foram recomendados
    overlap_count = len(top_rated_movies.intersection(recommended_movies_pearson))

    #### JACCARD ###
    overlap_count_jaccard = len(top_rated_movies.intersection(recommended_movies_jaccard))

    # Calculate precision for Pearson
    precision_pearson += overlap_count / num_top_rated_movies

    #### JACCARD ###
    precision_jaccard += overlap_count_jaccard / num_top_rated_movies

    recall_jaccard += overlap_count_jaccard / len(top_rated_movies)

    total_overlap_count += overlap_count

    #### JACCARD ###
    total_overlap_count_jaccard += overlap_count_jaccard

    if precision_jaccard + recall_jaccard > 0:
        f1_score_jaccard = 2 * (precision_jaccard * recall_jaccard) / (precision_jaccard + recall_jaccard)
    else:
        f1_score_jaccard = 0
    f1_total_jaccard += f1_score_jaccard

    rr_jaccard = 0
    for i, movie_id in enumerate(recommendations_jaccard):
        if movie_id in top_rated_movies:
            rr_jaccard = 1 / (i + 1)
            break
    mrr_jaccard += rr_jaccard

    # ----------- SYNS SINONIMOS-----------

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


    similarities_jaccard_syns = {}
    for movie_id, movie_profile in movie_profiles.items():
        user_profile_array_jaccard_syns = np.array(user_profile_vector_syns)
        movie_profile_array_jaccard_syns = np.array(movie_profile)

        # Calculate Pearson Similarity
        jaccard_similarity_syns = jaccard(user_profile_array_jaccard_syns, movie_profile_array_jaccard_syns)
        similarities_jaccard_syns[movie_id] = jaccard_similarity_syns
    # Step 4: Sort and Recommend (for synonyms)
    recommendations_syns_pearson = sorted(similarities_syns_pearson.keys(), key=lambda x: similarities_syns_pearson[x], reverse=True)[:num_top_rated_movies]

    recommendations_jaccard_syns = sorted(similarities_jaccard_syns.keys(), key=lambda x: similarities_jaccard_syns[x], reverse=True)[:num_top_rated_movies]
    # Get the top-rated movies for the target user
    top_rated_movies_syns = set(top_rated_movies_per_user[target_user_id])

    # Get the recommended movies for the target user (for synonyms)
    recommended_movies_syns_pearson = set(recommendations_syns_pearson)

    recommended_movies_jaccard_syns = set(recommendations_jaccard_syns)
    # Calculate the overlapping movies (for synonyms)
    overlap_count_syns = len(top_rated_movies_syns.intersection(recommended_movies_syns_pearson))

    overlap_count_jaccard_syns = len(top_rated_movies_syns.intersection(recommended_movies_jaccard_syns))
    # Calculate precision for Synonyms Pearson
    precision_syns += overlap_count_syns / num_top_rated_movies

    precision_jaccard_syns += overlap_count_jaccard_syns / num_top_rated_movies

    recall_jaccard_syns += overlap_count_jaccard_syns / len(top_rated_movies_syns)

    total_overlap_count_syns += overlap_count_syns

    total_overlap_count_jaccard_syns += overlap_count_jaccard_syns

    if precision_jaccard_syns + recall_jaccard_syns > 0:
        f1_score_jaccard_syns = 2 * (precision_jaccard_syns * recall_jaccard_syns) / (precision_jaccard_syns + recall_jaccard_syns)
    else:
        f1_score_jaccard_syns = 0
    f1_total_jaccard_syns += f1_score_jaccard_syns

    rr_jaccard_syns = 0
    for i, movie_id in enumerate(recommendations_jaccard_syns):
        if movie_id in top_rated_movies_syns:
            rr_jaccard_syns = 1 / (i + 1)
            break
    mrr_jaccard_syns += rr_jaccard_syns

# Calculate Mean Average Precision (MAP) for both Pearson and Synonyms
map_pearson = precision_pearson / 100
map_syns = precision_syns / 100

# print(f"Mean Average Precision (MAP) for recommended_movies_pearson: {map_pearson:.2f}")
# print(f"Mean Average Precision (MAP) for recommended_movies_syns_pearson: {map_syns:.2f}")

map_jaccard = precision_jaccard / 100
print(f"Mean Average Precision (MAP) for recommended_movies_jaccard: {map_jaccard:.2f}")

map_jaccard_syns = precision_jaccard_syns / 100
print(f"Mean Average Precision (MAP) for recommended_movies_jaccard_syns: {map_jaccard_syns:.2f}")

print(f"Recall Jaccard: {recall_jaccard / 50:.2f}")
print(f"Recall Jaccard Syns: {recall_jaccard_syns / 50:.2f}")

print(f"F1 Score Jaccard: {f1_total_jaccard / 100:.2f}")
print(f"F1 Score Jaccard Syns: {f1_total_jaccard_syns / 100:.2f}")

print(f"Mean Reciprocal Rank (MRR) Jaccard: {mrr_jaccard / 100:.2f}")
print(f"Mean Reciprocal Rank (MRR) Jaccard Syns: {mrr_jaccard_syns / 100:.2f}")