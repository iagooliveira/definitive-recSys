import pandas as pd

def gerar_tags_relacionadas_lastfm(arquivo_interacoes, arquivo_tags, arquivo_saida):
    """
    Gera um arquivo relacionando usuários, músicas e tags, considerando apenas
    as músicas que receberam nota 5.0.
    
    Entradas:
    - arquivo_interacoes: user_id;track_id;rating
    - arquivo_tags: track_id;tags
    
    Saída:
    - CSV com: user_id,track_id,tag
    """
    print("🔄 Iniciando o processamento do LastFM...")

    try:
        # 1. Carregar e Filtrar Interações (Nota 5.0)
        print(f"📖 Lendo e filtrando '{arquivo_interacoes}'...")
        
        # Lê o CSV usando ';' como separador
        df_inter = pd.read_csv(arquivo_interacoes, sep=';')
        
        # Filtra apenas onde rating é igual a 5.0
        # A conversão para float garante que '5' ou '5.0' sejam tratados iguais
        df_favoritas = df_inter[df_inter['rating'].astype(float) == 5.0].copy()
        
        if df_favoritas.empty:
            print("⚠️ Aviso: Nenhuma avaliação com nota 5.0 encontrada.")
            return

        # Seleciona apenas as colunas necessárias para o merge
        df_favoritas = df_favoritas[['user_id', 'track_id']]

        # 2. Carregar as Tags
        print(f"📖 Lendo '{arquivo_tags}'...")
        df_tags = pd.read_csv(arquivo_tags, sep=';')

        # 3. Realizar o Merge (Cruzamento)
        print("🔗 Cruzando músicas favoritas com suas tags...")
        
        # Faz o merge usando 'track_id'. 
        # 'inner' garante que só teremos linhas se a música existir nos dois arquivos.
        df_final = pd.merge(df_favoritas, df_tags, on='track_id', how='inner')

        # 4. Ajustar Colunas e Formato
        # Renomeia a coluna 'tags' para 'tag' conforme solicitado no output
        df_final.rename(columns={'tags': 'tag'}, inplace=True)
        
        # Garante a ordem solicitada: user_id, track_id, tag
        df_final = df_final[['user_id', 'track_id', 'tag']]

        # 5. Salvar o Resultado
        # Salvamos com separador vírgula (padrão CSV) conforme a estrutura solicitada no exemplo
        df_final.to_csv(arquivo_saida, index=False, sep=',', encoding='utf-8-sig')

        print(f"✅ Sucesso! Arquivo gerado: '{arquivo_saida}'")
        print(f"📝 Total de relações encontradas: {len(df_final)}")
        print("\n--- Amostra do Arquivo Final ---")
        print(df_final.head().to_string(index=False))

    except FileNotFoundError as e:
        print(f"❌ Erro: Arquivo não encontrado - {e.filename}")
    except KeyError as e:
        print(f"❌ Erro: Coluna não encontrada - {e}. Verifique o cabeçalho dos seus arquivos.")
    except Exception as e:
        print(f"❌ Ocorreu um erro inesperado: {e}")

# --- Configuração ---
ARQUIVO_INTERACOES = 'lastfm/lastfm_inter_usuarios_ativos.csv'
ARQUIVO_ITENS_TAGS = 'lastfm/lastfm_recbole-item_cortado.csv'
ARQUIVO_SAIDA = 'lastfm/outro_teste/tags_relacionadas_lastfm_estendido.csv'

# --- Execução ---
if __name__ == "__main__":
    gerar_tags_relacionadas_lastfm(ARQUIVO_INTERACOES, ARQUIVO_ITENS_TAGS, ARQUIVO_SAIDA)