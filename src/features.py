"""Ön işleme: ham sütunlardan modelin anlayacağı sayısal matrise geçiş.

Bütün dönüşümler bir sklearn Pipeline'ın içinde. Bunun iki faydası var:
1. Çapraz doğrulamada ön işleme her katmanda sadece o katmanın eğitim kısmına göre
   öğrenilir (fit), yani doğrulama verisinden bilgi sızmaz.
2. Web uygulaması aynı Pipeline'ı yükler; kullanıcının girdiği ham değerler
   (ör. "Vistara", "one") eğitimdekiyle birebir aynı işlemden geçer.
"""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)

from src import config


def add_route(X: pd.DataFrame) -> pd.DataFrame:
    """Kalkış ve varış şehrinden 'güzergâh' özelliği üretir (ör. Delhi_Mumbai).

    6 şehir -> 30 güzergâh. Doğrusal model (Ridge) şehirlerin etkisini sadece
    toplayabilir; 'Delhi'den Mumbai'ye' gibi bir birleşimin kendine özgü fiyatını
    göremez. route sütunu bu etkileşimi doğrudan verir. Ağaç modelleri bu
    etkileşimi kendileri de bulabilir, onlara zararı yok.
    """
    X = X.copy()
    X["route"] = X["source_city"] + "_" + X["destination_city"]
    return X


def build_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    """Sütun türüne göre farklı dönüşüm uygulayan ColumnTransformer.

    scale_numeric=True sadece Ridge için. Ridge'in L2 cezası katsayıların
    büyüklüğüne bakar, bu yüzden sayısal sütunların aynı ölçekte olması gerekir.
    Ağaçlar ise eşik değerleriyle böler; ölçek onlar için fark etmez.
    """
    numeric = StandardScaler() if scale_numeric else "passthrough"
    return ColumnTransformer(
        transformers=[
            # Nominal kategoriler: sıraları yok, her değer için ayrı 0/1 sütun.
            # handle_unknown="ignore": uygulamada eğitimde görülmemiş bir değer gelirse hata vermez.
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                config.CATEGORICAL_COLS,
            ),
            # Sıralı kategoriler: zero < one < two_or_more ve Economy < Business
            (
                "ordinal",
                OrdinalEncoder(categories=[config.STOPS_ORDER, config.CLASS_ORDER]),
                ["stops", "class"],
            ),
            ("numeric", numeric, config.NUMERIC_COLS),
        ],
        verbose_feature_names_out=False,
    )


def build_pipeline(model, scale_numeric: bool) -> Pipeline:
    """route ekleme -> ön işleme -> model zincirini kurar."""
    return Pipeline(
        steps=[
            ("route", FunctionTransformer(add_route)),
            ("prep", build_preprocessor(scale_numeric)),
            ("model", model),
        ]
    )
