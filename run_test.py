from word2vec.corpus import CorpusLoader
from word2vec.vocabulary import Vocabulary
from word2vec.dataset import Word2VecDataset
from word2vec.model import SkipGramNegativeSampling
from word2vec.trainer import Trainer

print("--- Starting End-to-End Test ---")

# 1. Load Data
loader = CorpusLoader(raw_dir="data/raw")
tokens = loader.load_tokens("text8.zip")

# For testing, slice the corpus to just 1 million tokens so it runs fast on CPU
tokens = tokens[:1000000] 

# 2. Build Vocabulary & Subsample
vocab = Vocabulary(min_count=5)
vocab.build_vocab(tokens)
subsampled_tokens = vocab.apply_subsampling(tokens)

# 3. Create Dataset
dataset = Word2VecDataset(subsampled_tokens, vocab, window_size=2, num_negatives=5)

# 4. Initialize Model (using a small dim of 50 for speed)
model = SkipGramNegativeSampling(vocab_size=vocab.vocab_size, embed_dim=50)

# 5. Train for 1 quick epoch
# UPDATE: Passed 'vocab=vocab' into the Trainer here
trainer = Trainer(model, dataset, vocab=vocab, batch_size=256, lr=0.025)
trainer.train(epochs=1)
trainer.save_embeddings()

print("--- Test Complete. Embeddings generated! ---")