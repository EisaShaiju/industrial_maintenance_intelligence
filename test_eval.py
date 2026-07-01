from word2vec.embeddings import EmbeddingEvaluator
from word2vec.vocabulary import Vocabulary
from word2vec.corpus import CorpusLoader

# 1. We need the vocabulary dictionary to translate words to IDs
loader = CorpusLoader()
tokens = loader.load_tokens()
vocab = Vocabulary(min_count=5)
vocab.build_vocab(tokens)

# 2. Load your freshly trained weights
evaluator = EmbeddingEvaluator(embeddings_path="data/processed/embeddings.pt", vocab=vocab)

# 3. Test a similarity search!
print("\n--- Testing Similarity ---")
query = "engine" # Change this to any mechanical term in your PDFs!
results = evaluator.get_similar_words(query, top_k=5)
print(f"Words closest to '{query}':")
for word, score in results:
    print(f" -> {word} (Score: {score:.4f})")