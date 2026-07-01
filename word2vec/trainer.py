import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import pickle
import os
from .model import SkipGramNegativeSampling

class Trainer:
    def __init__(self, model, dataset, vocab, batch_size=512, lr=0.025):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[+] Initializing training on: {self.device}")
        
        self.model = model.to(self.device)
        self.dataset = dataset
        self.vocab = vocab  # Store the dictionary
        
        self.dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        self.optimizer = optim.SparseAdam(self.model.parameters(), lr=lr)
        
    def train(self, epochs=5):
        self.model.train()
        for epoch in range(epochs):
            total_loss = 0
            for batch_idx, (center, positive, negative) in enumerate(self.dataloader):
                center = center.to(self.device)
                positive = positive.to(self.device)
                negative = negative.to(self.device)
                
                self.optimizer.zero_grad()
                loss = self.model(center, positive, negative)
                loss.backward()
                self.optimizer.step()
                
                total_loss += loss.item()
                
                if batch_idx % 1000 == 0:
                    print(f"Epoch {epoch+1}/{epochs} | Batch {batch_idx} | Loss: {loss.item():.4f}")
                    
            print(f"[*] Epoch {epoch+1} completed. Average Loss: {total_loss / len(self.dataloader):.4f}")
            
    def save_embeddings(self, filepath="data/processed/embeddings.pt", vocab_path="data/processed/vocab.pkl"):
        # Ensure directory exists
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # Save the tensor weights
        torch.save(self.model.center_embed.weight.data.cpu(), filepath)
        print(f"[+] Embeddings saved to {filepath}")
        
        # Save the frozen vocabulary state
        with open(vocab_path, "wb") as f:
            pickle.dump(self.vocab, f)
        print(f"[+] Vocabulary mapping saved to {vocab_path}")