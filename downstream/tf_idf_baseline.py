from sklearn.feature_extraction.text import TfidfVectorizer

class TfidfBaseline:
    def __init__(self, corpus):
        self.vectorizer = TfidfVectorizer(stop_words='english')
        self.tfidf_matrix = self.vectorizer.fit_transform(corpus)
        
    def get_top_terms(self, document_idx, top_n=5):
        feature_names = self.vectorizer.get_feature_names_out()
        row = self.tfidf_matrix[document_idx]
        # Sort by score
        indices = row.indices[np.argsort(row.data)[::-1][:top_n]]
        return [feature_names[i] for i in indices]