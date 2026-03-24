# Proje Konfigürasyonu
CONFIG = {
    "model": {
        "input_dim": 4,  # [İlaç Türü, Dozaj, Süre, Önceki Yanıt]
        "d_model": 128,
        "nhead": 8,
        "num_layers": 3,
        "dropout": 0.1
    },
    "simulation": {
        "seq_len": 20,
        "batch_size": 1,
        "save_path": "therapeutic_response.png"
    },
    "training": {
        "lr": 0.001,
        "epochs": 10,
        "batch_size": 16
    }
}
