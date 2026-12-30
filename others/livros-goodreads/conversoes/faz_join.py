import pandas as pd

def gerar_tags_relacionadas(arquivo_answers, arquivo_tags, arquivo_saida):
    """
    1. Lê as respostas (survey_answers.json).
    2. Filtra apenas scores iguais a 5.
    3. Lê os nomes das tags (tags_livros.csv).
    4. Cruza as tabelas pelo 'tag_id'.
    5. Gera o arquivo final CSV.
    """
    print("🔄 Iniciando o cruzamento de dados...")

    try:
        # 1. Carregar as Respostas (survey_answers.json)
        print(f"📖 Lendo '{arquivo_answers}'...")
        df_answers = pd.read_json(arquivo_answers, lines=True)

        # 2. Filtrar Score == 5
        # Fazemos isso ANTES do merge para economizar memória e processamento.
        print("🔍 Filtrando apenas registros com score == 5...")
        df_answers_filtered = df_answers[df_answers['score'] == 5].copy()

        if df_answers_filtered.empty:
            print("⚠️ Aviso: Nenhum registro com score 5 encontrado. O arquivo final será vazio.")

        # 3. Carregar o Dicionário de Tags (tags_livros.csv)
        print(f"📖 Lendo '{arquivo_tags}'...")
        df_tags = pd.read_csv(arquivo_tags)

        # 4. Realizar o Merge (Join)
        # Unimos a tabela de respostas com a tabela de tags usando 'tag_id' como chave.
        # how='left' mantém as respostas mesmo que (por algum erro) a tag não tenha nome,
        # mas 'inner' seria seguro se garantirmos que todas as tags existem. Vamos de 'inner' por segurança dos dados.
        print("🔗 Realizando o merge (cruzamento) dos dados...")
        df_merged = pd.merge(df_answers_filtered, df_tags, on='tag_id', how='inner')

        # 5. Selecionar e Ordenar Colunas
        # O pedido foi: user_id, item_id, tag_id, tag, score
        colunas_finais = ['user_id', 'item_id', 'tag_id', 'tag', 'score']
        df_final = df_merged[colunas_finais]

        # Opcional: Ordenar por user_id e item_id para ficar bonito
        df_final.sort_values(by=['user_id', 'item_id'], inplace=True)

        # 6. Salvar em CSV
        df_final.to_csv(arquivo_saida, index=False, encoding='utf-8-sig')

        print(f"✅ Sucesso! Arquivo gerado: '{arquivo_saida}'")
        print(f"📝 Total de linhas geradas: {len(df_final)}")
        print("\n--- Amostra do Arquivo Final ---")
        print(df_final.head().to_string(index=False))

    except FileNotFoundError as e:
        print(f"❌ Erro: Arquivo não encontrado - {e.filename}")
        print("Certifique-se de que rodou o script anterior para gerar o 'tags_livros.csv'.")
    except Exception as e:
        print(f"❌ Ocorreu um erro inesperado: {e}")

# --- Configuração ---
FILE_ANSWERS = 'livros-goodreads/survey_answers.json'
FILE_TAGS = 'livros-goodreads/tags_livros.csv'     # Arquivo gerado no passo anterior
FILE_OUTPUT = 'livros-goodreads/tags_relacionadas.csv'

# --- Execução ---
if __name__ == "__main__":
    gerar_tags_relacionadas(FILE_ANSWERS, FILE_TAGS, FILE_OUTPUT)