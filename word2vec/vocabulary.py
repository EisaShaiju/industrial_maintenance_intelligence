import numpy as np
from collections import Counter

class Vocabulary:
    def __init__(self, min_count=5, subsample_threshold=1e-5):
        self.min_count = min_count
        self.threshold = subsample_threshold
        self.word2index = {}
        self.index2word = {}
        self.word_counts = {}
        self.vocab_size = 0
        self.total_words_seen = 0

    def build_vocab(self, tokens):
        """Builds word mapping lists filtering out elements below min_count threshold."""
        print("[+] Calculating token frequencies...")
        raw_counts = Counter(tokens)
        self.total_words_seen = len(tokens)

        # Filter rare terms out to minimize computational footprint
        filtered_counts = {w: c for w, c in raw_counts.items() if c >= self.min_count}
        
        # Add special Unknown token for items omitted or unseen
        self.word2index['<UNK>'] = 0
        self.index2word[0] = '<UNK>'
        self.word_counts['<UNK>'] = sum(raw_counts.values()) - sum(filtered_counts.values())

        for idx, (word, count) in enumerate(sorted(filtered_counts.items(), key=lambda x: -x[1]), start=1):
            self.word2index[word] = idx
            self.index2word[idx] = word
            self.word_counts[word] = count

        self.vocab_size = len(self.word2index)
        print(f"[+] Vocabulary compression complete. Retained unique tokens: {self.vocab_size}")

    def apply_subsampling(self, tokens):
        """Probabilistically discards highly frequent tokens to maximize semantic signal."""
        if not self.word2index:
            raise ValueError("Vocabulary mapping must be constructed before running subsampling layers.")

        print("[+] Applying frequent word subsampling layer...")
        total_filtered_sum = sum(self.word_counts.values())
        subsampled_tokens = []

        for token in tokens:
            if token not in self.word2index:
                token = '<UNK>'
            
            freq = self.word_counts[token] / total_filtered_sum
            # Mikolov paper formula calculation
            p_drop = 1.0 - np.sqrt(self.threshold / (freq + 1e-9))
            
            if p_drop > 0:
                rand_val = np.random.rand()
                if rand_val < p_drop:
                    continue # Discard this high-frequency token instance
            
            subsampled_tokens.append(token)

        print(f"[+] Subsampling executed. Kept {len(subsampled_tokens)} / {len(tokens)} tokens.")
        return subsampled_tokens

# Verify execution logic on test baseline if run directly
if __name__ == "__main__":
    sample_text = "bearing overheat fracture anomaly vibration bearing bearing bearing engine system checking"
    test_tokens = sample_text.split()
    
    vocab = Vocabulary(min_count=1, subsample_threshold=1e-2)
    vocab.build_vocab(test_tokens)
    kept = vocab.apply_subsampling(test_tokens)
    print("Top words:", [vocab.index2word[i] for i in range(min(5, vocab.vocab_size))])