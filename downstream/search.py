import torch
from word2vec.embeddings import EmbeddingEvaluator

class SemanticSearch:
    def __init__(self, embeddings_path, vocab):
        self.evaluator = EmbeddingEvaluator(embeddings_path, vocab)

    def search(self, query_text, top_k=5):
        """
        Performs semantic search. Note: For a real industrial system, 
        you would average the vectors of the query words.
        """
        query_words = query_text.lower().split()
        
        # Collect valid vectors for words in the query
        valid_vecs = [self.evaluator.get_vector(w) for w in query_words if w in self.evaluator.vocab.word2index]
        
        if not valid_vecs:
            return "No matching terminology found in vocabulary."

        # Average the vectors to get a 'query vector' representing the search intent
        query_vec = torch.stack(valid_vecs).mean(dim=0).unsqueeze(0)
        
        # Calculate similarity against the entire normalized weight matrix
        similarities = torch.mm(query_vec, self.evaluator.norm_weights.T).squeeze(0)
        
        # Sort and return top-k matches
        top_indices = torch.argsort(similarities, descending=True)[:top_k]
        
        results = []
        for idx in top_indices:
            word = self.evaluator.vocab.index2word[idx.item()]
            score = similarities[idx.item()].item()
            results.append((word, score))
            
        return results