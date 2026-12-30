import pandas as pd

# Defina o nome do seu arquivo de entrada e o nome desejado para o arquivo de saída
input_file = 'lastfm\lastfm_recbole-item.csv'
output_file = 'lastfm_item_tags_processado.csv'

print(f"Iniciando o processamento do arquivo: {input_file}")

try:
    # Passo 1: Carregar o arquivo CSV, especificando o separador de ponto e vírgula.
    df = pd.read_csv(input_file, sep=';')
    print("Arquivo carregado com sucesso.")

    # Passo 2: Limpar e processar a coluna 'tags'.
    # - Remove linhas onde a coluna 'tags' está vazia para evitar erros.
    df.dropna(subset=['tags'], inplace=True)
    
    # - Divide a string de tags (separada por espaços) em uma lista de tags.
    #   Ex: "folk folk country" -> ['folk', 'folk', 'country']
    df['tags'] = df['tags'].str.split(' ')
    print("Coluna 'tags' dividida em listas.")

    # Passo 3: "Explodir" (explode) o DataFrame.
    # - Esta é a etapa principal. A função .explode() cria uma nova linha para cada 
    #   item na lista da coluna 'tags', duplicando os valores das outras colunas 
    #   (track_id, artist_id, album_id) em cada nova linha.
    df_exploded = df.explode('tags')
    print("DataFrame 'explodido' para ter uma tag por linha.")

    # Passo 4: Remover as duplicatas.
    # - Após a explosão, teremos linhas repetidas (ex: duas linhas para a mesma música com a tag 'folk').
    # - .drop_duplicates() remove essas linhas, garantindo que cada tag apareça apenas 
    #   uma vez para cada música.
    df_processed = df_exploded.drop_duplicates().reset_index(drop=True)
    print("Linhas duplicadas removidas, mantendo apenas tags únicas por música.")

    # Passo 5: Salvar o DataFrame processado em um novo arquivo CSV.
    # - 'sep=';' garante que o arquivo de saída use o mesmo separador.
    # - 'index=False' evita que o índice do pandas seja salvo como uma coluna no arquivo.
    df_processed.to_csv(output_file, sep=';', index=False)

    print(f"\nProcessamento concluído! O arquivo foi salvo como: '{output_file}'")
    
    # Mostra as primeiras linhas do resultado para verificação
    print("\nAmostra do resultado:")
    print(df_processed.head(10))

except FileNotFoundError:
    print(f"\nERRO: O arquivo '{input_file}' não foi encontrado.")
    print("Por favor, verifique se o nome do arquivo está correto e se ele está na mesma pasta que o script.")
except Exception as e:
    print(f"\nOcorreu um erro inesperado: {e}")