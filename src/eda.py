"""Keşifçi veri analizi (EDA). Çalıştırma: python -m src.eda

Çıktılar:
 - results/eda_summary.txt : boyut, sütun türleri, eksik/tekrar sayıları, özet istatistikler
 - results/figures/eda_*.png : grafikler (rapora girenler)
"""
import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.data import load_raw

TIME_ORDER = ["Early_Morning", "Morning", "Afternoon", "Evening", "Night", "Late_Night"]


def _save(fig, name):
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / name, dpi=120)
    plt.close(fig)


def summary(raw: pd.DataFrame) -> str:
    buf = io.StringIO()
    buf.write(f"Boyut: {raw.shape}\n\n")
    raw.info(buf=buf)
    buf.write(f"\nEksik değer sayısı:\n{raw.isna().sum().to_string()}\n")
    no_index = raw.drop(columns=[c for c in ["Unnamed: 0"] if c in raw.columns])
    buf.write(f"\nTekrar eden satır (sıra no hariç): {no_index.duplicated().sum()}\n")
    buf.write(f"Tekrar eden satır (sıra no ve uçuş kodu hariç): "
              f"{no_index.drop(columns='flight').duplicated().sum()}\n")
    buf.write(f"\nSayısal özet:\n{raw[['duration', 'days_left', 'price']].describe().round(2)}\n")
    buf.write(f"\nSınıfa göre fiyat:\n{raw.groupby('class')['price'].describe().round(0)}\n")
    for col in ["airline", "source_city", "stops", "class", "departure_time"]:
        buf.write(f"\n{col} dağılımı:\n{raw[col].value_counts().to_string()}\n")
    buf.write(f"\nFarklı uçuş kodu sayısı: {raw['flight'].nunique()}\n")

    # duration için IQR yöntemiyle aykırı değer kontrolü. Silmiyoruz: uzun aktarmalı
    # uçuşlar gerçekten 30+ saat sürebilir, bu bir hata değil.
    q1, q3 = raw["duration"].quantile([0.25, 0.75])
    iqr = q3 - q1
    upper = q3 + 1.5 * iqr
    n_out = (raw["duration"] > upper).sum()
    buf.write(f"\nduration IQR: Q1={q1:.2f}, Q3={q3:.2f}, üst sınır={upper:.2f} sa, "
              f"aykırı sayısı={n_out} (%{100 * n_out / len(raw):.2f})\n")
    return buf.getvalue()


def plots(df: pd.DataFrame):
    # 1) Fiyat dağılımı: Economy ve Business iki ayrı tepe oluşturur
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for cls in config.CLASS_ORDER:
        ax.hist(df.loc[df["class"] == cls, "price"], bins=100, alpha=0.6, label=cls)
    ax.set_xlabel("Fiyat (rupi)")
    ax.set_ylabel("Uçuş sayısı")
    ax.set_title("Fiyat dağılımı (sınıfa göre)")
    ax.legend()
    _save(fig, "eda_price_hist.png")

    # 2) Havayoluna göre fiyat (kutu grafiği), sınıflar ayrı panel
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, cls in zip(axes, config.CLASS_ORDER):
        sub = df[df["class"] == cls]
        order = sub.groupby("airline")["price"].median().sort_values().index
        ax.boxplot([sub.loc[sub["airline"] == a, "price"] for a in order],
                   tick_labels=order, showfliers=False)
        ax.set_title(f"{cls}: havayoluna göre fiyat")
        ax.set_ylabel("Fiyat (rupi)")
        ax.tick_params(axis="x", rotation=30)
    _save(fig, "eda_price_by_airline.png")

    # 3) Uçuşa kalan gün ile ortalama fiyat
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, cls in zip(axes, config.CLASS_ORDER):
        df[df["class"] == cls].groupby("days_left")["price"].mean().plot(ax=ax)
        ax.set_title(f"{cls}: uçuşa kalan güne göre ortalama fiyat")
        ax.set_xlabel("Uçuşa kalan gün")
        ax.set_ylabel("Ortalama fiyat (rupi)")
    _save(fig, "eda_price_by_days_left.png")

    # 4) Aktarma sayısı ve kalkış zamanı (Economy)
    eco = df[df["class"] == "Economy"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    eco.groupby("stops")["price"].mean().reindex(config.STOPS_ORDER).plot.bar(ax=axes[0], rot=0)
    axes[0].set_title("Economy: aktarma sayısına göre ortalama fiyat")
    eco.groupby("departure_time")["price"].mean().reindex(TIME_ORDER).plot.bar(ax=axes[1], rot=30)
    axes[1].set_title("Economy: kalkış zamanına göre ortalama fiyat")
    for ax in axes:
        ax.set_ylabel("Ortalama fiyat (rupi)")
    _save(fig, "eda_price_by_stops_time.png")

    # 5) Sayısal sütunlar arasında korelasyon (class 0/1 olarak eklendi)
    num = df[["duration", "days_left", "price"]].copy()
    num["is_business"] = (df["class"] == "Business").astype(int)
    num["stops_num"] = df["stops"].map({s: i for i, s in enumerate(config.STOPS_ORDER)})
    corr = num.corr()
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr)), corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=9)
    fig.colorbar(im)
    ax.set_title("Korelasyon matrisi")
    _save(fig, "eda_correlation.png")

    # 6) Süre ile fiyat ilişkisi (örneklem)
    s = df.sample(n=min(10_000, len(df)), random_state=config.RANDOM_STATE)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for cls in config.CLASS_ORDER:
        sub = s[s["class"] == cls]
        ax.scatter(sub["duration"], sub["price"], s=3, alpha=0.3, label=cls)
    ax.set_xlabel("Uçuş süresi (saat)")
    ax.set_ylabel("Fiyat (rupi)")
    ax.legend()
    _save(fig, "eda_price_vs_duration.png")


def main():
    raw = load_raw()
    text = summary(raw)
    config.RESULTS_DIR.mkdir(exist_ok=True)
    (config.RESULTS_DIR / "eda_summary.txt").write_text(text, encoding="utf-8")
    print(text)
    plots(raw)
    print(f"Grafikler: {config.FIGURES_DIR}")


if __name__ == "__main__":
    main()
