"""Üç model ve her birinin hiperparametre arama alanı.

Modeller basitten güçlüye bir merdiven kuruyor:
  Ridge (doğrusal) -> Random Forest (bagging) -> LightGBM (boosting)
Böylece "karmaşıklık ne kadar kazandırdı?" sorusu net cevaplanabiliyor.
"""
import numpy as np
from lightgbm import LGBMRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

from src import config
from src.features import build_pipeline


def make_ridge():
    """Ridge regresyon: L2 düzenlileştirmeli doğrusal regresyon.

    Fiyat sağa çarpık (Business biletler çok pahalı). Doğrusal model log ölçekte
    çok daha iyi çalışır, bu yüzden hedefi log1p ile dönüştürüp eğitiyoruz.
    TransformedTargetRegressor tahmin ederken expm1 ile otomatik olarak rupiye geri çevirir,
    yani metrikler yine rupi cinsinden hesaplanır.
    """
    pipe = build_pipeline(Ridge(), scale_numeric=True)
    return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)


def make_random_forest():
    """Random Forest: çok sayıda karar ağacının ortalaması (bagging).

    Her ağaç verinin bootstrap örneğiyle ve her bölünmede rastgele bir özellik
    alt kümesiyle eğitilir; ortalama almak tek ağacın varyansını (ezberini) azaltır.
    n_jobs=-1: tüm işlemci çekirdeklerini kullan.
    """
    model = RandomForestRegressor(random_state=config.RANDOM_STATE, n_jobs=-1)
    return build_pipeline(model, scale_numeric=False)


def make_lightgbm():
    """LightGBM: gradient boosting. Ağaçlar SIRAYLA eklenir, her yeni ağaç
    öncekilerin hatalarını (artıklarını) düzeltmeye çalışır.

    subsample_freq=1: subsample parametresinin gerçekten devreye girmesi için gerekli
    (her iterasyonda satırların bir kısmıyla eğit).
    verbose=-1: eğitim sırasında konsola uyarı basmasın.
    """
    model = LGBMRegressor(
        random_state=config.RANDOM_STATE,
        n_jobs=-1,
        subsample_freq=1,
        verbose=-1,
    )
    return build_pipeline(model, scale_numeric=False)


# Arama alanları hakkında not: ilk denemede en iyi değerler alanın KENARINDA çıktı
# (Ridge alpha=100, LightGBM learning_rate=0.2 ve min_child_samples=10) ve Random Forest'ta
# ayarlı model varsayılandan kötü çıktı, çünkü varsayılan max_depth=None alanda yoktu.
# En iyi değer kenardaysa daha iyisi alanın dışında olabilir; bu yüzden alanlar genişletildi.
#
# Her model için: kurucu fonksiyon, arama alanı, arama türü ve deneme sayısı.
# Parametre adlarındaki önekler Pipeline adımlarından geliyor:
#   "model__n_estimators"  -> Pipeline içindeki "model" adımının n_estimators'ı
#   Ridge'de bir kat daha var: TransformedTargetRegressor -> regressor -> model
MODELS = {
    "Ridge": {
        "factory": make_ridge,
        # Ridge'in tek önemli parametresi alpha (ceza gücü). Tek parametre olduğu için
        # tüm değerleri tek tek denemek (grid search) ucuz.
        "search": "grid",
        "params": {"regressor__model__alpha": [0.01, 0.1, 1, 10, 100, 1000]},
        "n_iter": None,
    },
    "Random Forest": {
        "factory": make_random_forest,
        "search": "random",
        "params": {
            "model__n_estimators": [100, 200, 300],  # ağaç sayısı
            "model__max_depth": [10, 20, 30, None],  # ağacın en fazla derinliği (None = sınırsız, varsayılan)
            "model__min_samples_leaf": [1, 2, 5, 10],  # bir yaprakta en az kaç örnek
            "model__max_features": [0.3, 0.5, 0.7, 1.0],  # her bölünmede bakılan özellik oranı
        },
        "n_iter": 15,
    },
    "LightGBM": {
        "factory": make_lightgbm,
        "search": "random",
        "params": {
            "model__n_estimators": [300, 500, 800, 1000, 1500],  # ağaç (iterasyon) sayısı
            "model__learning_rate": [0.01, 0.05, 0.1, 0.2, 0.3],  # her ağacın katkı çarpanı
            "model__num_leaves": [31, 63, 127, 255],  # bir ağaçtaki en fazla yaprak
            "model__min_child_samples": [5, 10, 20, 50],  # bir yaprakta en az kaç örnek
            "model__subsample": [0.6, 0.8, 1.0],  # her ağaçta kullanılan satır oranı
            "model__colsample_bytree": [0.6, 0.8, 1.0],  # her ağaçta kullanılan sütun oranı
        },
        "n_iter": 30,
    },
}
