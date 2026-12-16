"""Ana eğitim betiği. Çalıştırma: python -m src.train

Adımlar:
 1. Veriyi oku, temizle, train/test olarak ayır (test seti en sona kadar kenarda durur)
 2. Her model için eğitim setinden alınan alt örneklemde:
      a) varsayılan ayarlarla 3 katlı çapraz doğrulama (CV) skoru
      b) hiperparametre araması (Ridge: GridSearchCV, diğerleri: RandomizedSearchCV)
 3. En iyi ayarlarla her modeli TÜM eğitim setinde yeniden eğit
 4. Test setinde ölç, grafikleri çiz
 5. CV skoruna göre en iyi modeli seç ve web uygulaması için kaydet

Hızlı deneme için: python -m src.train --quick
"""
import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, cross_val_score

from src import config, evaluate
from src.data import clean, load_raw, split
from src.models import MODELS

SCORING = "neg_root_mean_squared_error"  # sklearn "büyük = iyi" ister, o yüzden RMSE'nin negatifi


def parse_args():
    p = argparse.ArgumentParser(description="Uçuş fiyatı modellerini eğit ve karşılaştır")
    p.add_argument("--quick", action="store_true",
                   help="Az veri ve az denemeyle hızlı çalıştır (kodun çalıştığını görmek için)")
    p.add_argument("--data", default=str(config.DATA_PATH), help="CSV dosyasının yolu")
    return p.parse_args()


def tune(name, spec, X_sample, y_sample, cv, quick):
    """Bir model için varsayılan CV skoru + hiperparametre araması."""
    estimator = spec["factory"]()

    # (a) Varsayılan ayarlarla CV skoru: "optimizasyon ne kadar kazandırdı?" sorusunun referansı
    default_scores = cross_val_score(estimator, X_sample, y_sample, cv=cv, scoring=SCORING)
    default_rmse = -default_scores.mean()

    # (b) Hiperparametre araması
    if spec["search"] == "grid":
        search = GridSearchCV(estimator, spec["params"], cv=cv, scoring=SCORING)
    else:
        search = RandomizedSearchCV(
            estimator,
            spec["params"],
            n_iter=3 if quick else spec["n_iter"],
            cv=cv,
            scoring=SCORING,
            random_state=config.RANDOM_STATE,
        )
    t0 = time.perf_counter()
    search.fit(X_sample, y_sample)
    search_time = time.perf_counter() - t0

    tuned_rmse = -search.best_score_
    print(f"  varsayılan CV RMSE: {default_rmse:,.0f} | aramanın en iyisi CV RMSE: {tuned_rmse:,.0f}"
          f" | arama süresi: {search_time:,.0f} sn")

    # Varsayılan ayarlar da bir aday sayılır. Rastgele arama alanın sadece bir kısmını denediği
    # için varsayılan kombinasyona hiç denk gelmeyebilir ve ondan kötü kalabilir. O durumda
    # (yine CV skoruna bakarak) varsayılanı seçeriz; test setine hiç bakılmaz.
    if default_rmse <= tuned_rmse:
        best_params, best_rmse = {}, default_rmse
        print("  arama varsayılanı geçemedi -> varsayılan ayarlar kullanılacak")
    else:
        best_params, best_rmse = search.best_params_, tuned_rmse
    print(f"  seçilen parametreler: {best_params or 'varsayılan'}")

    cv_table = pd.DataFrame(search.cv_results_)
    cv_table.insert(0, "model", name)
    return {
        "default_cv_rmse": default_rmse,
        "search_best_cv_rmse": tuned_rmse,
        "tuned_cv_rmse": best_rmse,
        "best_params": best_params,
        "search_best_params": search.best_params_,
        "search_time_s": search_time,
        "cv_table": cv_table,
    }


def build_metadata(df_train: pd.DataFrame, chosen: str, metrics: pd.DataFrame, class_mae: dict):
    """Web uygulamasının ihtiyaç duyduğu bilgiler. Seçenek listeleri eğitim
    verisinden üretilir; böylece formdaki yazılış (ör. 'Air_India') veriyle birebir aynı olur."""
    options = {
        col: sorted(df_train[col].unique().tolist())
        for col in ["airline", "source_city", "destination_city", "departure_time", "arrival_time"]
    }
    options["stops"] = config.STOPS_ORDER
    options["class"] = config.CLASS_ORDER

    # Formda süre alanını mantıklı bir değerle doldurmak için güzergâh+aktarma başına medyan süre
    med = df_train.groupby(["source_city", "destination_city", "stops"])["duration"].median()
    duration_median = {f"{s}|{d}|{st}": round(float(v), 2) for (s, d, st), v in med.items()}

    # Business sınıfı veri setinde sadece bazı havayollarında var (Air_India, Vistara).
    # Uygulama başka bir havayolu için Business seçilirse uyarı verir.
    business_airlines = sorted(df_train.loc[df_train["class"] == "Business", "airline"].unique().tolist())

    # Eğitim verisinde gerçekten görülen (havayolu, kalkış, varış, aktarma, sınıf) birleşimleri.
    # Görülmemiş bir birleşim için model ekstrapolasyon yapar; uygulama bunu kullanıcıya söyler.
    combos = sorted("|".join(t) for t in df_train[
        ["airline", "source_city", "destination_city", "stops", "class"]].drop_duplicates().itertuples(index=False))

    return {
        "model_name": chosen,
        "business_airlines": business_airlines,
        "seen_combos": combos,
        "options": options,
        "duration_range": [float(df_train["duration"].min()), float(df_train["duration"].max())],
        "days_left_range": [int(df_train["days_left"].min()), int(df_train["days_left"].max())],
        "duration_median": duration_median,
        "test_mae": float(metrics.loc[chosen, "Test MAE"]),
        "class_mae": {k: float(v) for k, v in class_mae[chosen].items()},
        "metrics": metrics.round(3).reset_index().to_dict(orient="records"),
    }


def main():
    args = parse_args()
    config.RESULTS_DIR.mkdir(exist_ok=True)
    config.MODELS_DIR.mkdir(exist_ok=True)

    # 1) Veri
    raw = load_raw(Path(args.data))
    df = clean(raw)
    print(f"Ham veri: {raw.shape}, temizlenmiş: {df.shape}")
    X_train, X_test, y_train, y_test = split(df)
    print(f"Eğitim: {len(X_train):,} satır, test: {len(X_test):,} satır")

    # Arama için alt örneklem (sadece eğitim setinden!)
    n_sample = min(5_000 if args.quick else config.SEARCH_SAMPLE_SIZE, len(X_train))
    X_sample = X_train.sample(n=n_sample, random_state=config.RANDOM_STATE)
    y_sample = y_train.loc[X_sample.index]

    # shuffle=True: veri belli bir sırayla kaydedilmiş olabilir (ör. önce tüm Economy)
    cv = KFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)

    rows, cv_tables, best_params = [], [], {}
    fitted, preds, class_mae = {}, {}, {}

    for name, spec in MODELS.items():
        print(f"\n=== {name} ===")
        # 2) Varsayılan CV + arama
        res = tune(name, spec, X_sample, y_sample, cv, args.quick)
        cv_tables.append(res["cv_table"])
        best_params[name] = {"seçilen": res["best_params"] or "varsayılan",
                             "aramanın en iyisi": res["search_best_params"]}

        # 3) En iyi ayarlarla tüm eğitim setinde yeniden eğit
        model = clone(spec["factory"]()).set_params(**res["best_params"])
        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        train_time = time.perf_counter() - t0

        # 4) Test seti: burada İLK ve TEK kez kullanılıyor
        y_pred = model.predict(X_test)
        m = evaluate.regression_metrics(y_test, y_pred)
        class_mae[name] = evaluate.per_class_mae(X_test, y_test.to_numpy(), y_pred)
        print(f"  test: MAE {m['MAE']:,.0f} | RMSE {m['RMSE']:,.0f} | R² {m['R2']:.4f} | "
              f"MAPE %{m['MAPE_%']:.1f} | eğitim {train_time:,.0f} sn")

        rows.append({
            "Model": name,
            "CV RMSE (varsayılan)": res["default_cv_rmse"],
            "CV RMSE (aramanın en iyisi)": res["search_best_cv_rmse"],
            "CV RMSE (seçilen)": res["tuned_cv_rmse"],
            "Test MAE": m["MAE"],
            "Test RMSE": m["RMSE"],
            "Test R2": m["R2"],
            "Test MAPE %": m["MAPE_%"],
            "Arama süresi (sn)": res["search_time_s"],
            "Eğitim süresi (sn)": train_time,
        })
        fitted[name], preds[name] = model, y_pred

    metrics = pd.DataFrame(rows).set_index("Model")
    metrics.round(3).to_csv(config.RESULTS_DIR / "metrics.csv")
    pd.concat(cv_tables).to_csv(config.RESULTS_DIR / "cv_results.csv", index=False)
    pd.DataFrame(class_mae).T.round(1).to_csv(config.RESULTS_DIR / "per_class_mae.csv")
    with open(config.RESULTS_DIR / "best_params.json", "w", encoding="utf-8") as f:
        json.dump(best_params, f, indent=2, ensure_ascii=False, default=str)
    print("\n", metrics.round(3).to_string())

    # Grafikler
    evaluate.plot_pred_vs_actual(y_test, preds)
    evaluate.plot_residuals(y_test, preds)
    evaluate.plot_per_class_mae(class_mae)
    importances = {n: evaluate.tree_importances(fitted[n], n) for n in ["Random Forest", "LightGBM"]}
    evaluate.plot_importances(importances)
    pd.DataFrame(importances).round(4).to_csv(config.RESULTS_DIR / "feature_importance.csv")
    coefs = evaluate.ridge_coefficients(fitted["Ridge"])
    evaluate.plot_ridge_coefficients(coefs)
    coefs.round(4).to_csv(config.RESULTS_DIR / "ridge_coefficients.csv")

    # 5) Model seçimi: TEST skoruna değil, CV skoruna göre.
    # Test setine bakarak seçim yapmak, test setini de "eğitimin" bir parçası yapar (sızıntı).
    ranking = metrics["CV RMSE (seçilen)"].sort_values().index.tolist()
    chosen = None
    for name in ranking:
        joblib.dump(fitted[name], config.MODEL_PATH, compress=3)
        size_mb = config.MODEL_PATH.stat().st_size / 1e6
        if size_mb <= config.MAX_MODEL_MB:
            chosen = name
            print(f"\nSeçilen model: {name} ({size_mb:.1f} MB) -> {config.MODEL_PATH}")
            break
        print(f"{name} modeli {size_mb:.0f} MB, GitHub sınırı için çok büyük; sıradakine geçiliyor.")
    if chosen is None:
        raise RuntimeError("Hiçbir model dosya boyutu sınırına sığmadı.")

    meta = build_metadata(df.loc[X_train.index], chosen, metrics, class_mae)
    meta["cv_ranking"] = ranking
    with open(config.METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
