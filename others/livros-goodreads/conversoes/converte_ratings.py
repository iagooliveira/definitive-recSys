import pandas as pd
import sys

def converter_ratings_livros(arquivo_entrada, arquivo_saida):
    """
    Converte o arquivo ratings.json para CSV, seguindo o padrão MovieLens:
    - Colunas ordenadas: user_id, item_id, rating
    - Linhas ordenadas por user_id (agrupando todas as avaliações de um usuário).
    """
    print(f"🔄 Iniciando processamento de '{arquivo_entrada}'...")

    try:
        # 1. Carregar o arquivo JSON (formato JSON Lines)
        # O pandas infere os tipos de dados automaticamente.
        df = pd.read_json(arquivo_entrada, lines=True)

        # 2. Reordenar as colunas
        # O pedido foi para focar no usuário, então colocamos user_id primeiro.
        # Estrutura final: user_id, item_id, rating
        colunas_ordenadas = ['user_id', 'item_id', 'rating']
        
        # Verifica se todas as colunas existem antes de reordenar
        if set(colunas_ordenadas).issubset(df.columns):
            df = df[colunas_ordenadas]
        else:
            print("❌ Erro: O arquivo JSON não contém as colunas esperadas (user_id, item_id, rating).")
            return

        # 3. Ordenar os dados
        # "Mantenha o usuário e coloque todos os filmes [livros] que esse usuário avaliou"
        # Isso significa ordenar o DataFrame primariamente por user_id.
        print("📊 Ordenando dados por user_id...")
        df.sort_values(by=['user_id', 'item_id'], inplace=True)

        # 4. Salvar em CSV
        # index=False: Não salva o índice numérico do Pandas (0, 1, 2...)
        df.to_csv(arquivo_saida, index=False)

        print(f"✅ Sucesso! Arquivo salvo como '{arquivo_saida}'.")
        print(f"📝 Total de avaliações processadas: {len(df)}")
        print("\n--- Amostra do Arquivo Gerado ---")
        print(df.head().to_string(index=False))

    except ValueError as e:
        print(f"❌ Erro de Valor (pode ser formato JSON inválido): {e}")
    except FileNotFoundError:
        print(f"❌ Erro: O arquivo '{arquivo_entrada}' não foi encontrado.")
    except Exception as e:
        print(f"❌ Ocorreu um erro inesperado: {e}")

# --- Configuração ---
ARQUIVO_ENTRADA = 'livros-goodreads/ratings.json'
ARQUIVO_SAIDA = 'livros-goodreads/ratings_livros.csv'

# --- Execução ---
if __name__ == "__main__":
    converter_ratings_livros(ARQUIVO_ENTRADA, ARQUIVO_SAIDA)