import pandas as pd

def converter_metadata_livros(arquivo_entrada, arquivo_saida):
    """
    Lê o arquivo metadata.json e extrai apenas o 'item_id' e o 'title'.
    Salva o resultado em livros.csv.
    """
    print(f"🔄 Iniciando processamento de '{arquivo_entrada}'...")

    try:
        # 1. Carregar o arquivo JSON
        # Assumindo que o metadata.json também está no formato JSON Lines (um objeto por linha)
        # Se for um JSON padrão (lista de objetos), basta remover o parâmetro lines=True
        df = pd.read_json(arquivo_entrada, lines=True)

        # 2. Selecionar apenas as colunas desejadas
        colunas_desejadas = ['item_id', 'title']
        
        # Verifica se as colunas existem para evitar erro
        if set(colunas_desejadas).issubset(df.columns):
            df_final = df[colunas_desejadas]
        else:
            print("❌ Erro: O arquivo não contém as colunas 'item_id' ou 'title'.")
            return

        # 3. Ordenar por item_id (Opcional, mas recomendado para organização)
        df_final.sort_values(by='item_id', inplace=True)

        # 4. Salvar em CSV
        # encoding='utf-8-sig' é essencial para títulos com caracteres especiais/acentos
        df_final.to_csv(arquivo_saida, index=False, encoding='utf-8-sig')

        print(f"✅ Sucesso! Arquivo salvo como '{arquivo_saida}'.")
        print(f"📝 Total de livros processados: {len(df_final)}")
        print("\n--- Amostra do Arquivo Gerado ---")
        print(df_final.head().to_string(index=False))

    except ValueError:
        print("❌ Erro: Falha ao ler o JSON. Verifique o formato.")
    except FileNotFoundError:
        print(f"❌ Erro: O arquivo '{arquivo_entrada}' não foi encontrado.")
    except Exception as e:
        print(f"❌ Ocorreu um erro inesperado: {e}")

# --- Configuração ---
ARQUIVO_ENTRADA = 'livros-goodreads/metadata.json'
ARQUIVO_SAIDA = 'livros-goodreads/livros.csv'

# --- Execução ---
if __name__ == "__main__":
    converter_metadata_livros(ARQUIVO_ENTRADA, ARQUIVO_SAIDA)