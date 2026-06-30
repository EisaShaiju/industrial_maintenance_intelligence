import torch
import torch.nn as nn
import torch.nn.functional as F

class SkipGramNegativeSampling(nn.Module):
    def __init__(self, vocab_size, embed_dim):
        super().__init__()
        # Initialize the two embedding matrices
        self.center_embed = nn.Embedding(vocab_size, embed_dim, sparse=True)
        self.context_embed = nn.Embedding(vocab_size, embed_dim, sparse=True)
        
        # Initialize weights with small random values to break symmetry
        initrange = 1.0 / embed_dim
        nn.init.uniform_(self.center_embed.weight.data, -initrange, initrange)
        nn.init.constant_(self.context_embed.weight.data, 0)

    def forward(self, center_words, context_words, negative_words):
        """
        Calculates the Negative Sampling Loss.
        center_words: [batch_size]
        context_words: [batch_size]
        negative_words: [batch_size, num_negatives]
        """
        # Get embeddings: [batch_size, embed_dim]
        v_c = self.center_embed(center_words)
        u_o = self.context_embed(context_words)
        u_k = self.context_embed(negative_words) # [batch_size, K, embed_dim]
        
        # Positive score: Log Sigmoid of (u_o dot v_c)
        pos_score = torch.sum(u_o * v_c, dim=1) # [batch_size]
        pos_loss = F.logsigmoid(pos_score)
        
        # Negative score: Log Sigmoid of (-u_k dot v_c)
        # We use bmm (batch matrix multiplication) to handle the K negative samples
        v_c_unsqueeze = v_c.unsqueeze(2) # [batch_size, embed_dim, 1]
        neg_score = torch.bmm(u_k, v_c_unsqueeze).squeeze(2) # [batch_size, K]
        neg_loss = F.logsigmoid(-neg_score).sum(1) # Sum across the K negative samples
        
        # Total loss is the negative sum of positive and negative expectations
        total_loss = -(pos_loss + neg_loss).mean()
        return total_loss