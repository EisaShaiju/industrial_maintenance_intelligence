import faiss
import numpy as np
import torch

class FaissSearch:
    def __init__(self, embeddings_path):
        # FAISS expects float32 numpy arrays
        weights = torch.load(embeddings_path).float().numpy()
        self.dimension = weights.shape[1]
        
        # Build index: IndexFlatL2 is exact search
        self.index = faiss.IndexFlatL2(self.dimension)
        self.index.add(weights)
        
    def search(self, query_vec, top_k=5):
        # query_vec must be [1, 300]
        distances, indices = self.index.search(query_vec.numpy().astype('float32'), top_k)
        return distances, indices