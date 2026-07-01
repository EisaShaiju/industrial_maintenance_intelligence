import sys
import os
import pickle
import streamlit as st
import torch
from downstream.search import SemanticSearch
from downstream.anomaly import AnomalyDetector
from downstream.clustering import ClusterAnalyzer

# Force Python to see the root folder BEFORE any other imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# We completely removed CorpusLoader. It loads the frozen dictionary.
@st.cache_resource
def load_engine():
    vocab_path = os.path.join("data", "processed", "vocab.pkl")
    with open(vocab_path, "rb") as f:
        vocab = pickle.load(f)
    return vocab

vocab = load_engine()

# Load the downstream modules using the frozen vocab
embeddings_path = os.path.join("data", "processed", "embeddings.pt")
search_engine = SemanticSearch(embeddings_path, vocab)
anomaly_detector = AnomalyDetector(embeddings_path, vocab)
cluster_engine = ClusterAnalyzer(embeddings_path, vocab)

st.title("Industrial Maintenance Intelligence")

# Search Interface
query = st.text_input("Enter failure query (e.g., 'bearing overheating'):")
if query:
    results = search_engine.search(query)
    st.write("Similar Terms Found:", results)

# Anomaly Interface
word = st.text_input("Test term for anomaly:")
if word:
    score = anomaly_detector.calculate_anomaly_score(word)
    st.write(f"Anomaly Score for '{word}': {score:.4f}")

st.divider()
st.subheader("Topic Clustering")
if st.button("Generate Topic Clusters"):
    with st.spinner("Clustering vocabulary..."):
        cluster_engine.perform_clustering(n_clusters=5)
        
        cols = st.columns(5)
        for i in range(5):
            with cols[i]:
                st.write(f"**Cluster {i}**")
                members = cluster_engine.get_cluster_members(i, top_n=10)
                for word in members:
                    st.write(f"- {word}")