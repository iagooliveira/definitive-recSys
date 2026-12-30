import pandas as pd

# --- Configuração ---
# Nome do arquivo de entrada
input_file = 'lastfm/lastfm_recbole.inter.csv'
# Nome que o novo arquivo terá
output_file = 'lastfm_inter_usuarios_ativos.csv'
# Número mínimo de avaliações para um usuário ser considerado ativo
min_ratings_count = 20

print(f"Iniciando o processo de filtragem para o arquivo: '{input_file}'")

try:
    # Passo 1: Carregar o arquivo CSV, especificando o separador de ponto e vírgula.
    ratings_df = pd.read_csv(input_file, sep=';')
    print(f"Arquivo original carregado com sucesso. Contém {len(ratings_df)} interações.")

    # Passo 2: Contar o número de avaliações (faixas) para cada usuário.
    # A função .value_counts() já faz isso de forma eficiente.
    user_rating_counts = ratings_df['user_id'].value_counts()
    print(f"Total de usuários únicos no arquivo original: {len(user_rating_counts)}")

    # Passo 3: Identificar os usuários que têm 20 ou mais avaliações.
    # Filtramos a contagem para pegar apenas os que atendem ao critério.
    # O .index nos dá a lista de IDs desses usuários.
    valid_users = user_rating_counts[user_rating_counts >= min_ratings_count].index
    print(f"Número de usuários com {min_ratings_count} ou mais avaliações: {len(valid_users)}")

    # Passo 4: Filtrar o DataFrame original para manter apenas as linhas dos usuários válidos.
    # A função .isin() verifica, para cada linha, se o 'user_id' pertence à nossa lista de usuários válidos.
    filtered_ratings_df = ratings_df[ratings_df['user_id'].isin(valid_users)]
    print(f"O novo arquivo conterá {len(filtered_ratings_df)} interações.")

    # Passo 5: Salvar o DataFrame filtrado em um novo arquivo CSV.
    # - 'sep=';' garante que o arquivo de saída use o mesmo separador.
    # - 'index=False' evita que o índice do pandas seja salvo como uma coluna no arquivo.
    filtered_ratings_df.to_csv(output_file, sep=';', index=False)

    print(f"\nProcesso concluído! O arquivo com os usuários ativos foi salvo como: '{output_file}'")
    
    # Mostra as primeiras linhas do resultado para verificação
    print("\nAmostra do novo arquivo:")
    print(filtered_ratings_df.head())

except FileNotFoundError:
    print(f"\nERRO: O arquivo '{input_file}' não foi encontrado.")
    print("Por favor, verifique se o nome do arquivo está correto e se ele está na mesma pasta que o script.")
except Exception as e:
    print(f"\nOcorreu um erro inesperado: {e}")