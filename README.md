# Uçuş Fiyatı Tahmini

Makine Öğrenmesine Giriş dersi dönem projesi.

**Öğrenci:** Zeynep Pınarlı — Öğrenci no: 1306220076

## Problem

Bir uçak biletinin fiyatını; havayolu, güzergâh, kalkış/varış zamanı, aktarma sayısı, sınıf,
uçuş süresi ve uçuşa kaç gün kaldığı bilgilerinden tahmin etmek. Hedef değişken (`price`)
sürekli bir sayı olduğu için bu bir **regresyon** problemidir. Üç farklı algoritma
(Ridge, Random Forest, LightGBM) eğitilip hiperparametreleri optimize edildi, test setinde
karşılaştırıldı ve en iyi model bir web uygulamasında kullanıldı.

**Veri seti:** [Flight Price Prediction (Kaggle)](https://www.kaggle.com/datasets/shubhambathwal/flight-price-prediction)
— Hindistan'ın 6 büyük şehri arasındaki iç hat uçuşları, 2022 Şubat-Mart, yaklaşık 300 bin satır.
Projede `Clean_Dataset.csv` dosyası kullanıldı.

**Canlı uygulama:** https://ucusfiyattahmini-fjzabdzfvk2ftjffqkdcxa.streamlit.app/

Ayrıntılı açıklama: [Proje raporu](reports/rapor.md)

## Klasör yapısı

```
data/            Clean_Dataset.csv buraya konur (repoda yok, Kaggle'dan indirilir)
src/
  config.py      sabitler (yollar, test oranı, tohum)
  data.py        okuma, temizleme, train/test ayırma
  features.py    ön işleme Pipeline'ı (one-hot, ordinal, ölçekleme, route özelliği)
  models.py      üç model ve hiperparametre arama alanları
  train.py       eğitim, arama, değerlendirme, model kaydı
  evaluate.py    metrikler ve grafikler
  eda.py         keşifçi veri analizi
app/app.py       Streamlit web uygulaması
models/          uygulamanın kullandığı model (model.joblib) ve metadata.json
results/         metrik tabloları ve grafikler
reports/         proje raporu
```

## Kurulum

Python 3.10 veya üstü gerekir.

```bash
pip install -r requirements.txt
```

Ardından Kaggle'dan veri setini indirip `Clean_Dataset.csv` dosyasını `data/` klasörüne koy.

## Çalıştırma

```bash
# 1) Keşifçi veri analizi: results/eda_summary.txt ve results/figures/eda_*.png
python -m src.eda

# 2) Eğitim, hiperparametre araması ve karşılaştırma: results/ ve models/
python -m src.train
#    Kodun çalıştığını hızlıca görmek için (az veri, az deneme):
python -m src.train --quick

# 3) Web uygulaması
streamlit run app/app.py
```

`models/model.joblib` repoda hazır olduğu için uygulama eğitim yapmadan da çalışır.

## Sonuçlar

Test seti (60.031 uçuş) sonuçları. Model seçimi çapraz doğrulama (CV) RMSE'sine göre yapıldı.

| Model | CV RMSE | Test MAE | Test RMSE | Test R² | Test MAPE |
|---|---|---|---|---|---|
| Ridge (log hedef) | 7.792 | 4.607 | 7.878 | 0,880 | %26,1 |
| Random Forest | 3.211 | **1.077** | 2.764 | 0,985 | **%6,9** |
| **LightGBM** (uygulamada) | **3.138** | 1.400 | **2.599** | **0,987** | %11,5 |

Hiperparametre araması LightGBM'in CV hatasını %21 azalttı; Random Forest'ta arama varsayılan
ayarları geçemediği için varsayılan ayarlar kullanıldı. Ayrıntılar ve grafikler raporda.

![Gerçek ve tahmin](results/figures/pred_vs_actual.png)
