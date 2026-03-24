import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple

class PositionalEncoding(nn.Module):
    """
    Transformer için zaman sırası bilgisini (pozisyonel kodlama) ekler.
    Vücudun tedavilerin sırasını hatırlaması için kritiktir.
    """
    def __init__(self, d_model: int, max_len: int = 5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch_size, seq_len, d_model)
        """
        return x + self.pe[:, :x.size(1), :]

class MemoryAugmentedNetwork(nn.Module):
    """
    Dinamik hafıza ağı: Geçmiş tedavileri bir 'anahtar-değer' deposu olarak kullanır.
    Mevcut tedaviyi geçmişteki benzer anılarla karşılaştırır.
    """
    def __init__(self, d_model: int):
        super(MemoryAugmentedNetwork, self).__init__()
        self.d_model = d_model
        self.query_proj = nn.Linear(d_model, d_model)
        self.key_proj = nn.Linear(d_model, d_model)
        self.value_proj = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, query: torch.Tensor, memory_bank: torch.Tensor) -> torch.Tensor:
        """
        query: Mevcut tedavi (batch_size, d_model)
        memory_bank: Geçmiş tedavilerin embeddingleri (batch_size, seq_len, d_model)
        """
        # Sorgu, anahtar ve değerleri projeksiyonla
        q = self.query_proj(query).unsqueeze(1) # (B, 1, D)
        k = self.key_proj(memory_bank)          # (B, S, D)
        v = self.value_proj(memory_bank)        # (B, S, D)

        # Ölçeklendirilmiş Nokta Çarpım Dikkat (Scaled Dot-Product Attention)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_model)
        weights = F.softmax(scores, dim=-1)
        
        # Hafızadan ilgili bilgiyi çek
        context = torch.matmul(weights, v).squeeze(1) # (B, D)
        return self.norm(context + query)

class LongHorizonTransformer(nn.Module):
    """
    Uzun süreli tıbbi geçmişi işlemek için geliştirilmiş Transformer.
    """
    def __init__(self, d_model: int, nhead: int, num_layers: int, dropout: float = 0.1):
        super(LongHorizonTransformer, self).__init__()
        self.pos_encoder = PositionalEncoding(d_model)
        encoder_layers = nn.TransformerEncoderLayer(d_model, nhead, d_model * 4, dropout, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, src: torch.Tensor) -> torch.Tensor:
        """
        src: (batch_size, seq_len, d_model)
        """
        src = self.pos_encoder(src)
        output = self.transformer_encoder(src)
        return self.norm(output)

class TherapeuticPredictor(nn.Module):
    """
    Therapeutic Memory AI: Vücudun geçmiş tedavileri "hatırlama" yeteneğini modeller.
    
    ÖNEMLİ: Bu model tedavi SEÇMEZ. Sadece dışarıdan verilen bir tedavinin,
    hastanın geçmişine (vücut hafızasına) dayanarak nasıl bir sonuç vereceğini ÖNGÖRÜR.
    """
    def __init__(self, input_dim: int, d_model: int = 128, nhead: int = 8, num_layers: int = 3, dropout: float = 0.1):
        super(TherapeuticPredictor, self).__init__()
        self.embedding = nn.Linear(input_dim, d_model)
        self.transformer = LongHorizonTransformer(d_model, nhead, num_layers, dropout)
        self.memory = MemoryAugmentedNetwork(d_model)
        
        # Tahmin katmanları
        self.fc1 = nn.Linear(d_model * 2, d_model)
        self.fc2 = nn.Linear(d_model, 1)
        self.dropout = nn.Dropout(dropout)

        # Latent Embedding Reuse (Önbellek)
        self._latent_cache: Optional[torch.Tensor] = None

    def forward(self, history: torch.Tensor, current_treatment: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
        """
        history: (batch_size, seq_len, input_dim) - Hastanın geçmiş tıbbi kayıtları
        current_treatment: (batch_size, input_dim) - Öngörülecek olan tedavi
        use_cache: Önbellekteki latent durumu kullan (Hızlı öngörü için)
        """
        # 1. Hasta Geçmişini İşleme veya Önbellekten Getirme
        if use_cache and self._latent_cache is not None:
            # Batch size kontrolü (Önbellek geçerliliği için)
            if self._latent_cache.size(0) == history.size(0):
                patient_history_context = self._latent_cache
            else:
                history_emb = self.embedding(history)
                patient_history_context = self.transformer(history_emb)
                self._latent_cache = patient_history_context.detach()
        else:
            history_emb = self.embedding(history)
            patient_history_context = self.transformer(history_emb)
            self._latent_cache = patient_history_context.detach()

        # Son durum (Latent state) - Vücudun anlık durumu
        patient_state = patient_history_context[:, -1, :]

        # 2. Mevcut Tedavi ve Hafıza Sorgusu
        treatment_emb = self.embedding(current_treatment)
        # Hafıza, tüm geçmiş bağlamı kullanarak mevcut tedaviye yanıtı şekillendirir
        memory_context = self.memory(treatment_emb, patient_history_context)

        # 3. Birleştirme ve Tahmin
        combined = torch.cat((patient_state, memory_context), dim=-1)
        x = F.relu(self.fc1(combined))
        x = self.dropout(x)
        predicted_response = torch.sigmoid(self.fc2(x))

        return predicted_response

    def save_model(self, path: str):
        """Modeli belirtilen yola kaydeder."""
        torch.save(self.state_dict(), path)
        print(f"[Model] Model kaydedildi: {path}")

    def load_model(self, path: str):
        """Modeli belirtilen yoldan yükler."""
        self.load_state_dict(torch.load(path))
        print(f"[Model] Model yüklendi: {path}")

    def clear_cache(self):
        """Önbelleği temizler."""
        self._latent_cache = None
