import torch

class AnomalyDetector:
    # 1. Add vocab to the arguments
    def __init__(self, embeddings_path, vocab):
        self.weights = torch.load(embeddings_path)
        self.vocab = vocab  # 2. Store the vocab object
        self.centroid = self.weights.mean(dim=0)

    def calculate_anomaly_score(self, word):
        if word not in self.vocab.word2index:
            return 1.0 
            
        word_vec = self.weights[self.vocab.word2index[word]]
        distance = torch.norm(word_vec - self.centroid)
        return distance.item()