import torch
from torch.utils.data import Dataset
import numpy as np

class Word2VecDataset(Dataset):
    def __init__(self, tokens, vocab, window_size=5, num_negatives=10):
        self.vocab = vocab
        self.window_size = window_size
        self.num_negatives = num_negatives
        
        # Convert all tokens to vocabulary indices
        print("[+] Encoding tokens to vocabulary indices...")
        self.encoded_tokens = [vocab.word2index.get(token, vocab.word2index['<UNK>']) for token in tokens]
        
        # Build the noise distribution table for Negative Sampling (Unigram raised to 3/4 power)
        print("[+] Pre-computing negative sampling unigram distribution (pow 0.75)...")
        self.neg_draw_weights = self._compute_neg_weights()
        
    def _compute_neg_weights(self):
        """Computes and normalizes the unigram distribution table for sampling noise words."""
        weights = np.zeros(self.vocab.vocab_size)
        for idx in range(self.vocab.vocab_size):
            word = self.vocab.index2word[idx]
            weights[idx] = self.vocab.word_counts[word]
            
        # Raise to 3/4 power to boost rare terms out of obscurity
        weights = np.power(weights, 0.75)
        sum_weights = np.sum(weights)
        
        if sum_weights > 0:
            weights = weights / sum_weights
        else:
            weights = np.ones(self.vocab.vocab_size) / self.vocab.vocab_size
            
        return weights

    def __len__(self):
        return len(self.encoded_tokens)

    def __getitem__(self, idx):
        """
        Returns pairs for training:
        Center word index, Positive context word index, and K Negative word indices.
        """
        center_word = self.encoded_tokens[idx]
        
        # Define dynamic window boundaries
        start = max(0, idx - self.window_size)
        end = min(len(self.encoded_tokens), idx + self.window_size + 1)
        
        # Collect context indexes excluding the center token itself
        context_indices = [self.encoded_tokens[i] for i in range(start, end) if i != idx]
        
        # If edge case causes empty context, fallback gracefully to a random word
        if not context_indices:
            pos_word = np.random.randint(0, self.vocab.vocab_size)
        else:
            pos_word = np.random.choice(context_indices)
            
        # Draw K random negative samples from the pre-computed distribution
        neg_words = np.random.choice(
            self.vocab.vocab_size, 
            size=self.num_negatives, 
            replace=True, 
            p=self.neg_draw_weights
        )
        
        return (
            torch.tensor(center_word, dtype=torch.long),
            torch.tensor(pos_word, dtype=torch.long),
            torch.tensor(neg_words, dtype=torch.long)
        )