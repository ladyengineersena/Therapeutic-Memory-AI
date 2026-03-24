import torch
import numpy as np
import time
from model import TherapeuticPredictor
from config import CONFIG
# Not: Görselleştirme için 'matplotlib' yüklü değilse hata vermemesi için
try:
    from utils import plot_responses
    VISUALIZATION_READY = True
except ImportError:
    VISUALIZATION_READY = False

def simulate_patient_history(batch_size=1, seq_len=10, input_dim=4, history_type='random'):
    """
    Tıbbi özellikler: [İlaç Türü (0-5), Dozaj (mg), Süre (gün), Önceki Yanıt (0-1)]
    """
    history = torch.rand(batch_size, seq_len, input_dim)
    
    # İlaç türlerini tam sayıya yakın simüle et
    history[:, :, 0] = torch.randint(0, 6, (batch_size, seq_len)).float() / 5.0
    
    if history_type == 'good':
        # Başarılı geçmiş: Yanıtlar 0.7 - 1.0 arası
        history[:, :, -1] = 0.7 + (0.3 * torch.rand(batch_size, seq_len))
    elif history_type == 'bad':
        # Başarısız geçmiş: Yanıtlar 0.0 - 0.3 arası
        history[:, :, -1] = 0.3 * torch.rand(batch_size, seq_len)
    return history

def run_simulation():
    print("--- Therapeutic Memory AI: Gelişmiş Vücut Hafızası Simülasyonu ---")
    
    # Konfigürasyondan yükle
    m_cfg = CONFIG["model"]
    s_cfg = CONFIG["simulation"]
    
    model = TherapeuticPredictor(
        input_dim=m_cfg["input_dim"],
        d_model=m_cfg["d_model"],
        nhead=m_cfg["nhead"],
        num_layers=m_cfg["num_layers"],
        dropout=m_cfg["dropout"]
    )
    model.eval() 
    
    # 1. İki Farklı Hasta Karşılaştırması
    seq_len = s_cfg["seq_len"]
    # Hasta 1: Tedavilere olumlu yanıt geçmişi olan bir vücut
    patient_1_history = simulate_patient_history(seq_len=seq_len, history_type='good')
    # Hasta 2: Tedavilere olumsuz yanıt geçmişi olan bir vücut
    patient_2_history = simulate_patient_history(seq_len=seq_len, history_type='bad')
    
    # 2. Ortak Bir Yeni Tedavi Önerisi
    # [İlaç: 3, Dozaj: 0.5, Süre: 0.8, Başlangıç Durumu: 0.5]
    common_treatment = torch.tensor([[3/5.0, 0.5, 0.8, 0.5]])
    
    print(f"Yeni Tedavi (X) her iki hastaya da simüle ediliyor...")
    
    # 3. Öngörüleri Hesapla
    with torch.no_grad():
        # Hasta 1 analizi
        res_1 = model(patient_1_history, common_treatment)
        # Hasta 2 analizi
        res_2 = model(patient_2_history, common_treatment)
    
    print(f"\n--- AI Analizi (Vücut Hafızası Sonuçları) ---")
    print(f"HASTA 1 (Pozitif Geçmiş): 'Bu hasta geçmiş tedaviye göre farklı cevap verecek.'")
    print(f"   => Öngörülen Başarı Olasılığı: %{res_1.item()*100:.2f}")
    
    print(f"HASTA 2 (Negatif Geçmiş): 'Bu hasta geçmiş tedaviye göre farklı cevap verecek.'")
    print(f"   => Öngörülen Başarı Olasılığı: %{res_2.item()*100:.2f}")
    
    print(f"\n[SİSTEM NOTU]: AI tedavi seçimi yapmamıştır. Sadece verilen tedavinin vücut hafızasındaki karşılığını hesaplamıştır.")
    
    # 4. Performans ve Hafıza Kontrolü
    diff = abs(res_1.item() - res_2.item())
    print(f"\nVücut Hafızası Kaynaklı Fark: {diff:.4f}")
    
    start_time = time.time()
    # Latent Reuse (Önbellek) testi
    _ = model(patient_1_history, common_treatment, use_cache=True)
    cached_time = time.time() - start_time
    print(f"Latent Reuse (Hızlı Öngörü) Süresi: {cached_time:.6f} sn")

    # 5. Görselleştirme
    if VISUALIZATION_READY:
        plot_responses(res_1.item(), res_2.item(), "Tedavi X", save_path=s_cfg["save_path"])
    else:
        print("\n[Bilgi] 'matplotlib' yüklü olmadığı için grafik atlandı.")

    print("\n--- Simülasyon Başarıyla Tamamlandı ---")
    print("-------------------------------------------------")

if __name__ == "__main__":
    run_simulation()
