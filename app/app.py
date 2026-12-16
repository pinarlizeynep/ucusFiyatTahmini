"""Uçuş fiyatı tahmini web uygulaması (Streamlit).

Çalıştırma (repo kök klasöründen):  streamlit run app/app.py

Uygulama, src/train.py'nin kaydettiği Pipeline'ı (models/model.joblib) yükler.
Pipeline ön işlemeyi de içerdiği için formdan gelen ham değerleri
(ör. "Vistara", "one") doğrudan modele verebiliyoruz.
"""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# Kayıtlı Pipeline, src.features.add_route fonksiyonuna referans veriyor.
# joblib'in onu bulabilmesi için repo kökünü Python yoluna ekliyoruz.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402

# Türkçe etiketler: kullanıcı Türkçe görür, modele veri setindeki İngilizce değer gider
TIME_LABELS = {
    "Early_Morning": "Sabah erken (04-08)",
    "Morning": "Sabah (08-12)",
    "Afternoon": "Öğleden sonra (12-16)",
    "Evening": "Akşam (16-20)",
    "Night": "Gece (20-24)",
    "Late_Night": "Gece yarısı sonrası (00-04)",
}
STOP_LABELS = {"zero": "Aktarmasız", "one": "1 aktarma", "two_or_more": "2 veya daha fazla"}
CLASS_LABELS = {"Economy": "Ekonomi", "Business": "Business"}


@st.cache_resource  # model bir kez yüklenir, her etkileşimde tekrar okunmaz
def load_model():
    return joblib.load(config.MODEL_PATH)


@st.cache_data
def load_metadata():
    with open(config.METADATA_PATH, encoding="utf-8") as f:
        return json.load(f)


st.set_page_config(page_title="Uçuş Fiyatı Tahmini", page_icon="✈️", layout="wide")
st.title("✈️ Uçuş Fiyatı Tahmini")
st.caption("Hindistan iç hat uçuşları, Kaggle 'Flight Price Prediction' veri seti (2022)")

if not config.MODEL_PATH.exists():
    st.error("Model bulunamadı. Önce `python -m src.train` ile modeli eğit.")
    st.stop()

model = load_model()
meta = load_metadata()
opt = meta["options"]

# ---- Yan panel: modeller ve karşılaştırma ----
with st.sidebar:
    st.header("Model karşılaştırması")
    st.write(f"Uygulamada kullanılan model: **{meta['model_name']}**")
    table = pd.DataFrame(meta["metrics"]).set_index("Model")
    cols = ["CV RMSE (seçilen)", "Test MAE", "Test RMSE", "Test R2", "Test MAPE %"]
    st.dataframe(table[cols].style.format("{:,.2f}"), width="stretch")
    st.caption("Model, test skoruna değil çapraz doğrulama (CV) RMSE'sine göre seçildi.")
    st.write("Seçilen modelin sınıfa göre test MAE'si:")
    st.write({CLASS_LABELS[k]: f"{v:,.0f} rupi" for k, v in meta["class_mae"].items()})

# ---- Form ----
st.subheader("Uçuş bilgileri")
c1, c2, c3 = st.columns(3)
with c1:
    # Varsayılanlar veri setindeki tipik bir uçuş: Vistara, Delhi -> Mumbai, 1 aktarma
    def idx(options, value):
        return options.index(value) if value in options else 0

    airline = st.selectbox("Havayolu", opt["airline"], index=idx(opt["airline"], "Vistara"))
    source = st.selectbox("Kalkış şehri", opt["source_city"], index=idx(opt["source_city"], "Delhi"))
    destination = st.selectbox("Varış şehri", opt["destination_city"],
                               index=idx(opt["destination_city"], "Mumbai"))
with c2:
    dep = st.selectbox("Kalkış zamanı", opt["departure_time"], format_func=TIME_LABELS.get)
    arr = st.selectbox("Varış zamanı", opt["arrival_time"], format_func=TIME_LABELS.get)
    stops = st.selectbox("Aktarma", opt["stops"], index=1, format_func=STOP_LABELS.get)
with c3:
    cls = st.radio("Sınıf", opt["class"], format_func=CLASS_LABELS.get, horizontal=True)
    # Süre alanını o güzergâh ve aktarma sayısı için eğitim verisindeki medyanla doldur
    default_dur = meta["duration_median"].get(f"{source}|{destination}|{stops}", 2.5)
    dmin, dmax = meta["duration_range"]
    duration = st.number_input("Uçuş süresi (saat)", min_value=float(dmin), max_value=float(dmax),
                               value=float(default_dur), step=0.25)
    lo, hi = meta["days_left_range"]
    days_left = st.slider("Uçuşa kaç gün var?", lo, hi, 15)

if source == destination:
    st.warning("Kalkış ve varış şehri aynı olamaz.")
    st.stop()
if cls == "Business" and airline not in meta.get("business_airlines", [airline]):
    st.warning(f"Veri setinde {airline} için Business sınıfı uçuş yok; model bu durumu hiç "
               f"görmedi, tahmin güvenilir olmaz. Business uçuşu olan havayolları: "
               f"{', '.join(meta['business_airlines'])}.")
elif f"{airline}|{source}|{destination}|{stops}|{cls}" not in set(meta.get("seen_combos", [])):
    st.info("Bu havayolu, güzergâh, aktarma ve sınıf birleşimi eğitim verisinde yok. Model "
            "benzer uçuşlardan genelleme yapıyor; tahmini dikkatli yorumla.")


def make_row(days):
    """Modelin beklediği sütunlarla tek satırlık (veya çok satırlık) DataFrame."""
    return pd.DataFrame({
        "airline": airline, "source_city": source, "destination_city": destination,
        "departure_time": dep, "arrival_time": arr, "stops": stops, "class": cls,
        "duration": duration, "days_left": days,
    })


# ---- Tahmin ----
price = float(model.predict(make_row([days_left]))[0])
mae = meta["class_mae"][cls]
st.metric("Tahmini fiyat", f"{price:,.0f} ₹", help="Hindistan rupisi")
st.caption(f"Modelin {CLASS_LABELS[cls].lower()} biletlerde test setindeki ortalama hatası "
           f"yaklaşık ±{mae:,.0f} rupi.")

# ---- Ne zaman almalı? Aynı uçuş için kalan gün 1..49 ----
st.subheader("Ne zaman almalıyım?")
days = list(range(lo, hi + 1))
curve = pd.DataFrame({"Uçuşa kalan gün": days, "Tahmini fiyat": model.predict(make_row(days))})
best = curve.loc[curve["Tahmini fiyat"].idxmin()]
st.line_chart(curve, x="Uçuşa kalan gün", y="Tahmini fiyat")
st.write(f"Bu uçuş için en düşük tahmin, uçuşa **{int(best['Uçuşa kalan gün'])} gün** kala "
         f"yaklaşık **{best['Tahmini fiyat']:,.0f} ₹**.")
st.caption("Not: Model 2022 Şubat-Mart verisiyle eğitildi; bugünkü fiyatlar için genelleme yapmaz.")
