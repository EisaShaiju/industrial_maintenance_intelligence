import time
import numpy as np
import torch
from sklearn.metrics import f1_score
from downstream.faiss_search import FaissSearch
from downstream.clustering import ClusterAnalyzer
from downstream.tf_idf_baseline import TfidfBaseline

# Load your 10k vectors and metadata
embeddings_path = "data/processed/embeddings.pt"
weights = torch.load(embeddings_path).float().numpy()

def test_performance():
    print("--- Performance Benchmarking ---")

    # 1. FAISS Latency Test
    faiss_engine = FaissSearch(embeddings_path)
    query_vec = torch.randn(1, 300) # Simulating a 300-dim query
    
    start_time = time.perf_counter()
    _, _ = faiss_engine.search(query_vec, top_k=5)
    end_time = time.perf_counter()
    
    latency_ms = (end_time - start_time) * 1000
    print(f"[+] FAISS Query Latency: {latency_ms:.2f}ms (Goal: <2ms)")

    # 2. Clustering Purity Test (Simplified)
    cluster_engine = ClusterAnalyzer(embeddings_path, vocab=None) # Pass your vocab here
    cluster_engine.perform_clustering(n_clusters=10)
    print(f"[+] Clustering pipeline synthesized.")

    # 3. TF-IDF vs. Model F1-Score Test
    # This requires a ground truth dataset of labeled maintenance anomalies
    y_true = [1, 0, 1, 1, 0] # Example ground truth
    y_model = [1, 0, 1, 0, 0] # Your model predictions
    y_tfidf = [0, 0, 1, 0, 0] # TF-IDF baseline predictions
    
    f1_model = f1_score(y_true, y_model)
    f1_tfidf = f1_score(y_true, y_tfidf)
    
    improvement = ((f1_model - f1_tfidf) / f1_tfidf) * 100
    print(f"[+] Model F1-Score: {f1_model:.2f} | TF-IDF F1-Score: {f1_tfidf:.2f}")
    print(f"[+] Performance Improvement: {improvement:.2f}% (Goal: 23%)")

if __name__ == "__main__":
    test_performance()