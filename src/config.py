"""Projenin tüm sabitleri tek yerde.

Bir değeri değiştirmek istediğinde (ör. test oranı) sadece burayı düzenlemen yeterli.
"""
from pathlib import Path

# Repo kök klasörü (bu dosya src/ içinde olduğu için bir üst klasör)
ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "Clean_Dataset.csv"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

# Uygulamanın kullandığı model ve onun yanındaki bilgiler (seçenek listeleri, metrikler)
MODEL_PATH = MODELS_DIR / "model.joblib"
METADATA_PATH = MODELS_DIR / "metadata.json"

# Tekrarlanabilirlik: aynı tohum (seed) her çalıştırmada aynı bölünmeyi ve aynı sonuçları verir
RANDOM_STATE = 42

# Verinin %20'si test seti. Test seti en sona kadar hiç kullanılmaz (veri sızıntısını önlemek için).
TEST_SIZE = 0.2

# Hiperparametre araması 300 bin satırda çok uzun sürer.
# Bu yüzden arama, eğitim setinden alınan 60 bin satırlık bir alt örneklemde yapılır;
# en iyi ayarlar bulunduktan sonra model TÜM eğitim setinde yeniden eğitilir.
SEARCH_SAMPLE_SIZE = 60_000
CV_FOLDS = 3

# GitHub 100 MB'tan büyük dosyayı kabul etmez; güvenli sınır olarak 90 MB
MAX_MODEL_MB = 90

# Hedef değişken
TARGET = "price"

# Sütun grupları (veri setindeki adlarıyla birebir)
CATEGORICAL_COLS = [
    "airline",
    "source_city",
    "destination_city",
    "departure_time",
    "arrival_time",
    "route",  # source_city + "_" + destination_city, features.add_route ile üretilir
]
NUMERIC_COLS = ["duration", "days_left"]

# Sıralı (ordinal) kategoriler: sıranın bir anlamı olduğu için one-hot yerine sayıya çevrilir
STOPS_ORDER = ["zero", "one", "two_or_more"]  # -> 0, 1, 2
CLASS_ORDER = ["Economy", "Business"]  # -> 0, 1

# Modele girecek ham sütunlar (route bunlardan türetiliyor, o yüzden listede yok)
INPUT_COLS = [
    "airline",
    "source_city",
    "destination_city",
    "departure_time",
    "arrival_time",
    "stops",
    "class",
    "duration",
    "days_left",
]
