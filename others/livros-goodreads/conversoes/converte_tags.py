import pandas as pd

def converter_tags_livros(arquivo_entrada, arquivo_saida):
    """
    Converte o arquivo tags.json (dicionário de tags) para CSV.
    Organiza as colunas colocando o ID primeiro, para facilitar a leitura.
    """
    print(f"🔄 Iniciando processamento de '{arquivo_entrada}'...")

    try:
        # 1. Carregar o arquivo JSON
        df = pd.read_json(arquivo_entrada, lines=True)

        # 2. Renomear e Reordenar Colunas
        # O arquivo original tem 'id' e 'tag'.
        # Vamos renomear 'id' para 'tag_id' para ficar explícito e alinhar com o padrão SQL/Pandas.
        df.rename(columns={'id': 'tag_id'}, inplace=True)
        
        # Reordena para o ID vir primeiro: tag_id, tag
        df = df[['tag_id', 'tag']]

        # 3. Ordenar os dados pelo ID numérico
        df.sort_values(by='tag_id', inplace=True)

        # 4. Salvar em CSV
        # encoding='utf-8-sig' é importante aqui pois tags podem ter acentos ou caracteres especiais
        df.to_csv(arquivo_saida, index=False, encoding='utf-8-sig')

        print(f"✅ Sucesso! Arquivo salvo como '{arquivo_saida}'.")
        print(f"📝 Total de tags processadas: {len(df)}")
        print("\n--- Amostra do Arquivo Gerado ---")
        print(df.head().to_string(index=False))

    except ValueError:
        print("❌ Erro: Falha ao ler o JSON. Verifique se o formato está correto (JSON Lines).")
    except FileNotFoundError:
        print(f"❌ Erro: O arquivo '{arquivo_entrada}' não foi encontrado.")
    except Exception as e:
        print(f"❌ Ocorreu um erro inesperado: {e}")

# --- Configuração ---
ARQUIVO_ENTRADA = 'livros-goodreads/tags.json'
ARQUIVO_SAIDA = 'livros-goodreads/tags_livros.csv'

# --- Execução ---
if __name__ == "__main__":
    converter_tags_livros(ARQUIVO_ENTRADA, ARQUIVO_SAIDA)