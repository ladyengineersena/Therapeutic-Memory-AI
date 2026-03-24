import matplotlib.pyplot as plt
import numpy as np

def plot_responses(patient_a_res, patient_b_res, treatment_label, save_path='therapeutic_response.png'):
    """
    İki farklı hastanın aynı tedaviye verdiği tepkiyi görselleştirir.
    'Vücut hatırlar' ilkesini göstermek için.
    """
    labels = ['Hasta 1 (Pozitif Geçmiş)', 'Hasta 2 (Negatif Geçmiş)']
    responses = [patient_a_res, patient_b_res]
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(labels, responses, color=['#4CAF50', '#F44336'], alpha=0.8)
    
    plt.ylabel('Öngörülen Tedavi Başarı Olasılığı (0.0 - 1.0)', fontsize=12)
    plt.title(f'Aynı Tedaviye Farklı Vücut Yanıtları ({treatment_label})\n"Vücut Geçmişi Hatırlar"', fontsize=14, pad=20)
    plt.ylim(0, 1.0)
    
    # Değerleri barların üzerine ekle
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 0.02, f'{yval:.4f}', 
                 ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    plt.grid(axis='y', linestyle='--', alpha=0.3)
    
    # Dosyaya kaydet (Görünürlük için en güvenli yol)
    plt.savefig(save_path)
    plt.close()
    print(f"\n[Görselleştirme] Grafik dosyası oluşturuldu: {save_path}")
