import torch
import torch.nn as nn
import torch.optim as optim
from model import TherapeuticPredictor

def train_demo():
    print("--- Therapeutic Memory AI: Eğitim Simülasyonu ---")
    
    # Hiperparametreler
    input_dim = 4
    batch_size = 8
    seq_len = 10
    epochs = 5
    
    model = TherapeuticPredictor(input_dim)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.BCELoss() # Yanıt 0-1 arası olduğu için
    
    # Sahte Eğitim Verisi
    # Geçmiş tedaviler
    train_history = torch.rand(batch_size, seq_len, input_dim)
    # Mevcut tedavi
    train_treatment = torch.rand(batch_size, input_dim)
    # Hedef yanıt (0 veya 1)
    target_responses = torch.randint(0, 2, (batch_size, 1)).float()
    
    print(f"Eğitim başlıyor ({epochs} epoch)...")
    model.train()
    
    for epoch in range(epochs):
        optimizer.zero_grad()
        
        # Öngörü
        output = model(train_history, train_treatment)
        
        # Kayıp hesaplama
        loss = criterion(output, target_responses)
        
        # Geri yayılım
        loss.backward()
        optimizer.step()
        
        print(f"Epoch [{epoch+1}/{epochs}], Kayıp: {loss.item():.4f}")
    
    print("\nEğitim tamamlandı. Model artık 'hafıza' ve 'transformer' ağırlıklarını güncelledi.")
    print("-------------------------------------------------")

if __name__ == "__main__":
    train_demo()
