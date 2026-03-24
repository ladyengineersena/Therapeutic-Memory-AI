# Therapeutic Memory AI

**Therapeutic Memory AI**, vücudun geçmiş tedavileri "hatırlama" yeteneğini modelleyen bir yapay zeka sistemidir. Bu sistem, hastanın geçmiş tedavi geçmişine dayanarak yeni bir tedaviye nasıl tepki vereceğini öngörür.

### Temel Özellikler
- **Hafıza Odaklı Tahmin**: AI, hastanın geçmiş tedavilerini analiz eder ve vücudun bu tedavilere verdiği tepkileri hatırlar.
- **Karar Verici Değil, Öngörücü**: Sistem hangi tedavinin uygulanacağını seçmez; sadece seçilen tedavinin olası sonucunu tahmin eder.
- **Teknik Altyapı**:
    - **Long-horizon Transformer**: Uzun süreli tıbbi geçmiş verilerini işlemek için `Positional Encoding` ile zaman sıralı analiz yapar.
    - **Memory-augmented Networks**: Dinamik hafıza bankası kullanarak, mevcut tedaviyi geçmişteki tüm tedavi anılarıyla `Attention` mekanizması üzerinden karşılaştırır.
    - **Latent Embedding Reuse**: Aynı hasta için farklı senaryolar test edilirken, Transformer'ın çıkardığı hasta profilini (latent state) önbelleğe alır ve performansı ~%60-70 oranında artırır.

## Kurulum
```bash
pip install -r requirements.txt
```

## Kullanım
Projeyi çalıştırmak ve farklı hasta geçmişlerinin etkisini görmek için:
```bash
python src/main.py
```

Modelin nasıl eğitilebileceğini görmek için örnek eğitim döngüsünü çalıştırın:
```bash
python src/train_example.py
```

## Dosya Yapısı
- `src/model.py`: Transformer ve Memory-augmented mimarisi.
- `src/main.py`: "Vücut hatırlar" senaryosu ve performans testleri.
- `src/train_example.py`: Modelin eğitim mantığını gösteren örnek kod.
- `src/utils.py`: Yardımcı araçlar ve görselleştirme fonksiyonları.
