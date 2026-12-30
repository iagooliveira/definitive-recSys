import pandas as pd

# --- Configuração ---
# Nome do arquivo de entrada
input_file = 'lastfm\lastfm_item_tags_processado.csv'
# Nome do novo arquivo que será gerado após o corte
output_file = 'lastfm_recbole-item_cortado-2.csv'
# O valor máximo do track_id que queremos manter no arquivo
cutoff_track_id = 35381

print(f"Iniciando o corte do arquivo: '{input_file}'")
print(f"O critério de corte é manter todas as linhas com track_id <= {cutoff_track_id}")

try:
    # Passo 1: Carregar o arquivo CSV original, especificando o separador.
    df = pd.read_csv(input_file, sep=';')
    print(f"Arquivo original carregado com sucesso. Número total de linhas: {len(df)}")

    # Passo 2: Aplicar o filtro para "cortar" o DataFrame.
    # Esta linha seleciona todas as rows onde o valor da coluna 'track_id' 
    # é menor ou igual ao valor de corte que definimos.
    df_cortado = df[df['track_id'] <= cutoff_track_id]
    print(f"Arquivo filtrado. Número de linhas no novo arquivo: {len(df_cortado)}")

    # Passo 3: Salvar o novo DataFrame (a parte cortada) em um novo arquivo CSV.
    # - 'sep=';' garante que o formato do separador seja mantido.
    # - 'index=False' evita que uma coluna extra de índice seja salva no arquivo.
    df_cortado.to_csv(output_file, sep=';', index=False)

    print(f"\nProcesso concluído! O arquivo cortado foi salvo como: '{output_file}'")
    
    # Mostra as últimas linhas do resultado para que você possa verificar o ponto de corte
    print("\nÚltimas 5 linhas do novo arquivo (para verificar o ponto de corte):")
    print(df_cortado.tail())

except FileNotFoundError:
    # Mensagem de erro amigável caso o arquivo de entrada não seja encontrado.
    print(f"\nERRO: O arquivo '{input_file}' não foi encontrado.")
    print("Por favor, verifique se o nome do arquivo está correto e se ele está na mesma pasta que o script.")
except KeyError:
    # Mensagem de erro caso a coluna 'track_id' não exista no arquivo.
    print(f"\nERRO: A coluna 'track_id' não foi encontrada no arquivo '{input_file}'.")
    print("Por favor, verifique se o nome da coluna está correto no arquivo de entrada.")
except Exception as e:
    # Captura outros erros que possam ocorrer durante o processo.
    print(f"\nOcorreu um erro inesperado: {e}")