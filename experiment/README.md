# Semantic strategies and similarity metrics in tag-based recommendation

Code of the experiments of the article *Evaluation of Semantic Strategies and Similarity Metrics in Tag-Based Recommendation Systems*, by Iago Oliveira Nascimento, Matheus Sousa Lima, Denis Robson Dantas Boaventura, and Frederico Araujo Durão (Institute of Computing, Federal University of Bahia).

`experimento.py` evaluates exact tags, TF-IDF, WordNet, Word2Vec, and Sentence-BERT on MovieLens, LastFM, and Goodreads, with popularity and item-based collaborative filtering as references.

## Data

The script reads the files in the `bert/` folder of this repository.

## Running

```bash
git clone https://github.com/iagooliveira/definitive-recSys
cd definitive-recSys/experiment
pip install numpy pandas scipy scikit-learn gensim nltk sentence-transformers
python experimento.py --repo .. --saida resultados --sem-bpr
```

The article used Gensim 4.4 and Sentence Transformers 5.7, with the model `all-MiniLM-L6-v2`.

| Option | Effect |
|---|---|
| `--bases` | datasets to run (default: all three) |
| `--seeds` | number of repetitions (default: 5) |
| `--max-usuarios` | maximum number of evaluated users per dataset (default: 5000) |
| `--sem-bert` | skips Sentence-BERT |
| `--so-bert` | runs Sentence-BERT without Word2Vec |
| `--w2v-forte` | skip-gram Word2Vec with 300 dimensions (sensitivity analysis) |
| `--w2v-aleatorio` | random tag vectors (control) |
| `--sem-bpr` | skips BPR, which is not reported in the article; without this option, also install `implicit` |

## Output

`medias.csv` (means), `por_seed.csv` (each repetition), `por_usuario.csv.gz` (each user, averaged over the repetitions), `alphas.csv` (selected weights), and `bases.csv` (dataset statistics).
