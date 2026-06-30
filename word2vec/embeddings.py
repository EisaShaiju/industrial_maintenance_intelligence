import torch
import numpy as np

class EmbeddingEvaluator:
    def __init__(self, embeddings_path="data/processed/embeddings.pt", vocab=None):
        self.vocab = vocab
        # Load weights shape: [vocab_size, embed_dim]
        self.weights = torch.load(embeddings_path)
        # Normalize weights to unit vectors for easy cosine similarity calculations via dot product
        self.norm_weights = self.weights / (torch.norm(self.weights, dim=1, keepdim=True) + 1e-9)

    def get_vector(self, word):
        """Retrieves raw vector representation of a word."""
        if word not in self.vocab.word2index:
            word = '<UNK>'
        idx = self.vocab.word2index[word]
        return self.weights[idx]

    def get_similar_words(self, word, top_k=5):
        """Finds top-K nearest neighbors based on cosine similarity."""
        if word not in self.vocab.word2index:
            return []
        
        word_idx = self.vocab.word2index[word]
        word_vec = self.norm_weights[word_idx].unsqueeze(0) # [1, embed_dim]
        
        # Matrix multiplication against all normalized embeddings
        similarities = torch.mm(word_vec, self.norm_weights.T).squeeze(0) # [vocab_size]
        
        # Sort indices descending
        top_indices = torch.argsort(similarities, descending=True)[:top_k + 1]
        
        results = []
        for idx in top_indices:
            idx_item = idx.item()
            if idx_item == word_idx:
                continue # Skip the query word itself
            results.append((self.vocab.index2word[idx_item], similarities[idx_item].item()))
            
        return results[:top_k]

    def run_analogy(self, word_a, word_b, word_c, top_k=1):
        """Calculates: vector(word_a) - vector(word_b) + vector(word_c)"""
        for w in [word_a, word_b, word_c]:
            if w not in self.vocab.word2index:
                print(f"[-] Evaluation warning: '{w}' is missing from vocabulary bounds.")
                return []
                
        vec_a = self.norm_weights[self.vocab.word2index[word_a]]
        vec_b = self.norm_weights[self.vocab.word2index[word_b]]
        vec_c = self.norm_weights[self.vocab.word2index[word_c]]
        
        target_vec = (vec_a - vec_b + vec_c).unsqueeze(0) # [1, embed_dim]
        similarities = torch.mm(target_vec, self.norm_weights.T).squeeze(0)
        
        top_indices = torch.argsort(similarities, descending=True)
        exclude_indices = {self.vocab.word2index[w] for w in [word_a, word_b, word_c]}
        
        results = []
        for idx in top_indices:
            idx_item = idx.item()
            if idx_item in exclude_indices:
                continue
            results.append((self.vocab.index2word[idx_item], similarities[idx_item].item()))
            if len(results) == top_k:
                break
                
        return results