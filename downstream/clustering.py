import torch
from sklearn.cluster import KMeans

class ClusterAnalyzer:
    # 1. Standardized to accept vocab on initialization
    def __init__(self, embeddings_path, vocab):
        # Added .cpu() just in case weights were saved on a GPU
        self.weights = torch.load(embeddings_path).cpu().numpy()
        self.vocab = vocab
        self.labels = None

    def perform_clustering(self, n_clusters=5):
        """Groups words into thematic clusters and stores the labels."""
        kmeans = KMeans(n_clusters=n_clusters, n_init=10)
        self.labels = kmeans.fit_predict(self.weights)
        return self.labels

    def get_cluster_members(self, cluster_id, top_n=20):
        """Returns the top N words belonging to a specific cluster ID."""
        if self.labels is None:
            raise ValueError("Must call perform_clustering() before getting members.")
            
        # 2. Uses the internally stored vocab
        members = [self.vocab.index2word[i] for i, label in enumerate(self.labels) if label == cluster_id]
        return members[:top_n]