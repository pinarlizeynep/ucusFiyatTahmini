"""Veriyi okuma, temizleme ve train/test ayırma."""
import pandas as pd
from sklearn.model_selection import train_test_split

from src import config

# Veri setinde olması beklenen sütunlar. Eksik varsa erken ve anlaşılır bir hata veririz.
EXPECTED_COLS = set(config.INPUT_COLS) | {config.TARGET}


def load_raw(path=config.DATA_PATH) -> pd.DataFrame:
    """CSV dosyasını okur. Dosya yoksa nereden indirileceğini söyler."""
    if not path.exists():
        raise FileNotFoundError(
            f"{path} bulunamadı. Kaggle'dan 'Flight Price Prediction' veri setini indirip "
            "Clean_Dataset.csv dosyasını data/ klasörüne koy."
        )
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Modelde kullanılmayacak sütunları siler ve tekrar eden satırları atar.

    - 'Unnamed: 0': CSV kaydedilirken oluşmuş sıra numarası, bilgi taşımaz.
    - 'flight': uçuş kodu (ör. SG-8709). Yüzlerce farklı değeri var ve havayolu
      bilgisini zaten içeriyor; one-hot yapsak sütun sayısı patlar, ezber riski artar.
    """
    missing = EXPECTED_COLS - set(df.columns)
    if missing:
        raise ValueError(f"Veri setinde beklenen sütunlar yok: {sorted(missing)}")

    # Tekrar kontrolü uçuş kodu silinmeden ÖNCE yapılır. Uçuş kodu dahil birebir aynı
    # satır, aynı kaydın iki kez yazılması demektir ve atılır (bu veri setinde 0 tane).
    # Uçuş kodu silindikten sonra aynı görünen ~2.200 satır ise aslında FARKLI uçuşlar
    # (aynı güzergâh, saat ve fiyat); gerçek gözlemler oldukları için tutulur.
    df = df.drop(columns=[c for c in ["Unnamed: 0"] if c in df.columns])
    df = df.drop_duplicates()
    df = df.drop(columns=["flight"])

    # Eksik değer varsa o satırları at (bu veri setinde eksik değer yok, kontrol amaçlı)
    df = df.dropna().reset_index(drop=True)
    return df


def split(df: pd.DataFrame):
    """Veriyi eğitim ve test olarak ayırır.

    stratify=class: Business biletler çok daha pahalı. Test setinde Economy/Business
    oranının eğitim setiyle aynı kalması için bölünmeyi sınıfa göre katmanlı yaparız.
    """
    X = df[config.INPUT_COLS]
    y = df[config.TARGET]
    return train_test_split(
        X,
        y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=df["class"],
    )
