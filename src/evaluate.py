"""Test metrikleri ve karşılaştırma grafikleri."""
import matplotlib

matplotlib.use("Agg")  # ekran olmadan (sunucuda) grafik kaydetmek için
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)

from src import config


def regression_metrics(y_true, y_pred) -> dict:
    """Dört metrik:
    - MAE  : ortalama mutlak hata (rupi). "Tahmin ortalama kaç rupi şaşıyor?"
    - RMSE : hataların karesinin ortalamasının kökü. Büyük hataları daha ağır cezalandırır.
    - R²   : fiyattaki değişkenliğin ne kadarını açıkladığı (1 = mükemmel).
    - MAPE : ortalama yüzde hata. Ucuz ve pahalı biletleri aynı ölçekte karşılaştırır.
    """
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": r2_score(y_true, y_pred),
        "MAPE_%": 100 * mean_absolute_percentage_error(y_true, y_pred),
    }


def per_class_mae(X_test, y_test, y_pred) -> dict:
    """Economy ve Business için ayrı MAE: model hangi sınıfta zorlanıyor?"""
    out = {}
    for cls in config.CLASS_ORDER:
        mask = (X_test["class"] == cls).to_numpy()
        out[cls] = mean_absolute_error(y_test[mask], y_pred[mask])
    return out


def _save(fig, name):
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / name, dpi=120)
    plt.close(fig)


def plot_pred_vs_actual(y_test, preds: dict, n_points=5000):
    """Her model için gerçek-tahmin saçılım grafiği. Noktalar köşegene ne kadar
    yakınsa tahmin o kadar iyi. Okunabilirlik için rastgele 5000 nokta çizilir."""
    rng = np.random.default_rng(config.RANDOM_STATE)
    idx = rng.choice(len(y_test), size=min(n_points, len(y_test)), replace=False)
    y = np.asarray(y_test)[idx]
    fig, axes = plt.subplots(1, len(preds), figsize=(5 * len(preds), 4.5), sharey=True)
    for ax, (name, p) in zip(np.atleast_1d(axes), preds.items()):
        ax.scatter(y, np.asarray(p)[idx], s=4, alpha=0.3)
        lim = [0, max(y.max(), np.asarray(p)[idx].max())]
        ax.plot(lim, lim, "r--", lw=1)
        ax.set_title(name)
        ax.set_xlabel("Gerçek fiyat (rupi)")
    np.atleast_1d(axes)[0].set_ylabel("Tahmin (rupi)")
    _save(fig, "pred_vs_actual.png")


def plot_residuals(y_test, preds: dict):
    """Artık (gerçek - tahmin) dağılımı. 0 etrafında dar ve simetrik olması iyi."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, p in preds.items():
        ax.hist(np.asarray(y_test) - np.asarray(p), bins=100, range=(-20000, 20000),
                alpha=0.5, label=name)
    ax.axvline(0, color="k", lw=1)
    ax.set_xlabel("Artık: gerçek - tahmin (rupi)")
    ax.set_ylabel("Uçuş sayısı")
    ax.legend()
    _save(fig, "residuals.png")


def plot_per_class_mae(class_mae: dict):
    """Model x sınıf için MAE çubuk grafiği."""
    df = pd.DataFrame(class_mae).T  # satır: model, sütun: sınıf
    fig, ax = plt.subplots(figsize=(7, 4.5))
    df.plot.bar(ax=ax, rot=0)
    ax.set_ylabel("MAE (rupi)")
    ax.set_title("Sınıfa göre test MAE")
    _save(fig, "per_class_mae.png")


def feature_names(pipe) -> np.ndarray:
    """Pipeline'daki ColumnTransformer'ın ürettiği sütun adları (ör. airline_Vistara)."""
    return pipe.named_steps["prep"].get_feature_names_out()


def tree_importances(pipe, kind: str) -> pd.Series:
    """Ağaç modellerinin özellik önemleri.
    - Random Forest: ortalama impurity (varyans) azalması
    - LightGBM: 'gain', yani o özellikle yapılan bölünmelerin hatayı toplam ne kadar azalttığı
    İkisini kıyaslanabilir yapmak için toplamı 1 olacak şekilde normalize edilir."""
    model = pipe.named_steps["model"]
    if kind == "LightGBM":
        imp = model.booster_.feature_importance(importance_type="gain")
    else:
        imp = model.feature_importances_
    s = pd.Series(imp, index=feature_names(pipe), dtype=float)
    return (s / s.sum()).sort_values(ascending=False)


def plot_importances(importances: dict, top=15):
    fig, axes = plt.subplots(1, len(importances), figsize=(7 * len(importances), 5.5))
    for ax, (name, s) in zip(np.atleast_1d(axes), importances.items()):
        s.head(top)[::-1].plot.barh(ax=ax)
        ax.set_title(f"{name}: en önemli {top} özellik")
        ax.set_xlabel("Normalize önem")
    _save(fig, "feature_importance.png")


def ridge_coefficients(ttr) -> pd.Series:
    """Ridge katsayıları. Hedef log(fiyat) olduğu için bir katsayı yaklaşık olarak
    'bu özellik 1 birim artınca fiyat %100*(e^b - 1) değişir' diye okunur."""
    pipe = ttr.regressor_
    coef = pipe.named_steps["model"].coef_
    return pd.Series(coef, index=feature_names(pipe)).sort_values()


def plot_ridge_coefficients(coefs: pd.Series, top=10):
    s = pd.concat([coefs.head(top), coefs.tail(top)])
    pct = 100 * (np.exp(s) - 1)
    fig, ax = plt.subplots(figsize=(8, 6))
    pct.plot.barh(ax=ax, color=["tab:red" if v < 0 else "tab:green" for v in pct])
    ax.set_xlabel("Fiyata yaklaşık etkisi (%)")
    ax.set_title("Ridge: en güçlü negatif ve pozitif katsayılar")
    _save(fig, "ridge_coefficients.png")
