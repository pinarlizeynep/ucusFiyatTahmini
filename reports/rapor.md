# Uçuş Fiyatı Tahmini — Proje Raporu

**Ders:** Makine Öğrenmesine Giriş\
**Öğrenci:** Zeynep Pınarlı — 1306220076\
**Kod:** bu repo (çalıştırma adımları README'de)\
**Canlı uygulama:** https://ucusfiyattahmini-fjzabdzfvk2ftjffqkdcxa.streamlit.app/

---

## 1. Problem tanımı ve veri seti

**Amaç:** Bir iç hat uçuşunun bilet fiyatını; havayolu, kalkış ve varış şehri, kalkış ve varış
zaman dilimi, aktarma sayısı, sınıf, uçuş süresi ve uçuşa kaç gün kaldığı bilgilerinden tahmin
etmek. Hedef değişken `price` sürekli bir sayı (Hindistan rupisi) olduğu için problem bir
**denetimli regresyon** problemidir.

**Neden bu problem?** Bilet fiyatları aynı uçuş için bile güne göre çok değişiyor. Fiyatı
belirleyen etkenleri anlamak ve "bu uçuş ne kadar tutar, ne zaman almalıyım?" sorusuna cevap
vermek hem yolcu için pratik hem de farklı model türlerini karşılaştırmak için iyi bir örnek:
veride hem doğrusal hem de doğrusal olmayan ilişkiler var.

**Veri seti:** [Flight Price Prediction — Kaggle](https://www.kaggle.com/datasets/shubhambathwal/flight-price-prediction).
EaseMyTrip sitesinden 2022 Şubat-Mart döneminde, Hindistan'ın 6 büyük şehri (Delhi, Mumbai,
Bangalore, Kolkata, Hyderabad, Chennai) arasındaki uçuşlar için toplanmış. Projede
`Clean_Dataset.csv` kullanıldı: **300.153 satır, 12 sütun**.

| Sütun | Tür | Açıklama | Kullanım |
|---|---|---|---|
| `Unnamed: 0` | sayı | CSV sıra numarası | silindi |
| `airline` | kategorik (6) | havayolu | one-hot |
| `flight` | kategorik (1.561) | uçuş kodu | silindi |
| `source_city`, `destination_city` | kategorik (6) | kalkış, varış şehri | one-hot + `route` |
| `departure_time`, `arrival_time` | kategorik (6) | günün dilimi | one-hot |
| `stops` | sıralı (3) | zero / one / two_or_more | 0, 1, 2 |
| `class` | ikili | Economy / Business | 0, 1 |
| `duration` | sayı | uçuş süresi (saat) | sayısal |
| `days_left` | sayı | uçuşa kalan gün (1-49) | sayısal |
| `price` | sayı | bilet fiyatı (rupi) | **hedef** |

## 2. Keşifçi veri analizi

Kod: `src/eda.py`, çıktılar: `results/eda_summary.txt` ve `results/figures/eda_*.png`.

**Veri kalitesi**

- Hiçbir sütunda eksik değer yok.
- Uçuş kodu dahil birebir aynı satır yok. Uçuş kodu çıkarılınca 2.213 satır aynı görünüyor; bunlar
  aynı güzergâh, saat ve fiyattaki farklı uçuşlar olduğu için gerçek gözlem sayılıp tutuldu.
- `duration` için IQR yöntemiyle (Q3 + 1,5·IQR = 30,2 saat) 2.110 aykırı değer bulundu (%0,7).
  Bunlar uzun aktarmalı gerçek uçuşlar olabileceği için silinmedi, sadece raporlandı.
- `departure_time = Late_Night` sadece 1.306 satırda var; bu kategori için tahminler daha az veriye dayanıyor.

**Fiyatın dağılımı: iki ayrı tepe.** Economy biletler (206.666 satır, %69) ortalama 6.572 rupi,
Business biletler (93.487 satır, %31) ortalama 52.540 rupi. Fiyatın genel dağılımı bu yüzden
iki tepeli ve sağa çarpık (ortalama 20.890, medyan 7.425).

![Fiyat dağılımı](../results/figures/eda_price_hist.png)

**Sınıf açık ara en güçlü belirleyici.** Business olup olmama ile fiyat arasındaki korelasyon
0,94. `duration` ile 0,20, `days_left` ile -0,09. Ancak `days_left`'in düşük korelasyonu
yanıltıcı: ilişki doğrusal değil (aşağıda).

![Korelasyon](../results/figures/eda_correlation.png)

**Uçuşa kalan gün.** Son günlerde fiyat çok yükseliyor, yaklaşık 15-20 gün öncesinden sonra
düzleşiyor. Economy'de ortalama fiyat: son 3 gün 13.808, 4-15 gün 10.051, 16-49 gün 5.135 rupi.
Bu "eşik" şeklindeki ilişkiyi doğrusal bir model tek bir eğimle yakalayamaz; ağaç modelleri yakalar.

![Uçuşa kalan gün](../results/figures/eda_price_by_days_left.png)

**Havayolu.** Economy'de en ucuz AirAsia, en pahalı Vistara ve Air India. Business sınıfı veri
setinde sadece Air India ve Vistara'da var.

![Havayolu](../results/figures/eda_price_by_airline.png)

**Aktarma ve kalkış saati (Economy).** Aktarmasız uçuşlar ortalama 4.013, tek aktarmalı 6.813,
iki ve daha fazla aktarmalı 9.142 rupi. Bu ilk bakışta ters görünse de aktarmalı uçuşların
daha uzun ve farklı güzergâhlarda olmasıyla ilgili. Gece yarısından sonra kalkan uçuşlar en ucuz
(4.785), sabah uçuşları en pahalı (7.119).

![Aktarma ve kalkış](../results/figures/eda_price_by_stops_time.png)

## 3. Ön işleme ve özellik mühendisliği

Kod: `src/data.py`, `src/features.py`.

1. **Temizleme:** sıra numarası ve uçuş kodu silindi. Uçuş kodunun 1.561 farklı değeri var ve
   havayolu bilgisini zaten içeriyor; one-hot yapılsa sütun sayısı çok artar ve model kodları
   ezberleyebilir.
2. **Train/test ayrımı:** %80 eğitim (240.122), %20 test (60.031), `random_state=42`.
   Bölünme `class` sütununa göre **katmanlı (stratified)** yapıldı; Business oranı iki sette de aynı.
   Test seti, son değerlendirmeye kadar hiçbir adımda kullanılmadı.
3. **Yeni özellik `route`:** kalkış ve varış şehrinin birleşimi (ör. `Delhi_Mumbai`, 30 güzergâh).
   Doğrusal model şehirlerin etkisini sadece toplayabilir; bir güzergâha özgü fiyatı göremez.
4. **Kodlama:**
   - Nominal kategoriler (havayolu, şehirler, zaman dilimleri, route): `OneHotEncoder(handle_unknown="ignore")`
   - Sıralı kategoriler: `stops` → 0, 1, 2 ve `class` → Economy 0, Business 1 (`OrdinalEncoder`)
   - Sayısal sütunlar: sadece Ridge için `StandardScaler`. Ridge'in L2 cezası katsayı büyüklüğüne
     baktığı için ölçek önemli; ağaçlar eşik değerleriyle böldüğü için ölçekten etkilenmez.
5. **Hedef dönüşümü (sadece Ridge):** fiyat sağa çarpık ve sınıflar arası fark çarpımsal
   (Business ≈ 8 kat). Ridge `log(1 + fiyat)` üzerinde eğitildi (`TransformedTargetRegressor`),
   tahminler otomatik olarak rupiye geri çevrildi. Bu sayede metrikler her modelde rupi cinsinden.

Bütün adımlar tek bir sklearn **Pipeline** içinde. Bunun iki faydası var: çapraz doğrulamada
ön işleme her katmanda sadece o katmanın eğitim kısmından öğrenildiği için **veri sızıntısı**
olmuyor ve web uygulaması aynı Pipeline'ı yükleyip ham girdiyi doğrudan kullanabiliyor.

## 4. Modeller ve seçim gerekçeleri

Kod: `src/models.py`. Üç model basitten güçlüye bir merdiven kuruyor; böylece "karmaşıklık ne
kadar kazandırdı?" sorusu cevaplanabiliyor.

| Model | Fikir | Neden seçildi | Zayıf yanı |
|---|---|---|---|
| **Ridge Regression** | Doğrusal regresyon + L2 cezası (katsayıların karesinin toplamı) | Taban çizgisi; hızlı, katsayıları yorumlanabilir. L2 cezası birbirine bağımlı one-hot sütunları dengeler | Doğrusal olmayan ilişkileri ve etkileşimleri (ör. sınıf × havayolu) kendisi öğrenemez |
| **Random Forest** | Bagging: bootstrap örnekleriyle ve rastgele özellik alt kümeleriyle eğitilen çok sayıda karar ağacının ortalaması | Doğrusal olmayan ilişkileri ve etkileşimleri yakalar; ortalama almak tek ağacın varyansını azaltır | Büyük veride yavaş, model dosyası çok büyük |
| **LightGBM** | Gradient boosting: ağaçlar sırayla eklenir, her yeni ağaç öncekilerin artıklarını (hatalarını) düzeltir | Tablo verisinde genelde en iyi sonuç; hızlı, model dosyası küçük | Daha çok hiperparametresi var, ayarsız hâli zayıf kalabilir |

## 5. Hiperparametre optimizasyonu

Kod: `src/train.py`, sonuçlar: `results/cv_results.csv`, `results/best_params.json`.

- **Yöntem:** Ridge'in tek önemli parametresi olduğu için `GridSearchCV` (6 değerin hepsi).
  Random Forest ve LightGBM için `RandomizedSearchCV` (sırasıyla 15 ve 30 rastgele kombinasyon).
  Rastgele arama, aynı sürede ızgaradan çok daha geniş bir alanı tarar.
- **Doğrulama:** 3 katlı `KFold` (karıştırmalı), skor `neg_root_mean_squared_error`.
- **Alt örneklem:** Arama, eğitim setinden alınan **60.000 satırlık** rastgele bir örneklemde yapıldı
  (300 bin satırda 3 kat × 45 deneme saatler sürerdi). En iyi ayarlarla model sonra **tüm eğitim
  setinde** yeniden eğitildi.
- **Varsayılan ayar da aday:** Her modelin varsayılan ayarlarla CV skoru da hesaplandı. Arama
  varsayılanı geçemezse (CV skoruna bakarak) varsayılan ayar kullanıldı.

| Model | Aranan parametreler | Seçilen ayar |
|---|---|---|
| Ridge | `alpha`: 0,01 · 0,1 · 1 · 10 · 100 · 1000 | `alpha = 100` |
| Random Forest | `n_estimators` 100-300, `max_depth` 10/20/30/None, `min_samples_leaf` 1-10, `max_features` 0,3-1,0 | **varsayılan** (100 ağaç, sınırsız derinlik, `min_samples_leaf=1`, tüm özellikler) |
| LightGBM | `n_estimators` 300-1500, `learning_rate` 0,01-0,3, `num_leaves` 31-255, `min_child_samples` 5-50, `subsample` 0,6-1,0, `colsample_bytree` 0,6-1,0 | `n_estimators=1000`, `learning_rate=0,05`, `num_leaves=127`, `min_child_samples=5`, `subsample=0,6`, `colsample_bytree=0,8` |

**Optimizasyon ne kadar kazandırdı? (CV RMSE, rupi)**

| Model | Varsayılan | Aramanın en iyisi | Fark |
|---|---|---|---|
| Ridge | 7.847 | 7.792 | %0,7 iyileşme |
| Random Forest | 3.211 | 3.255 | arama geçemedi, varsayılan kaldı |
| LightGBM | 3.993 | 3.138 | **%21 iyileşme** |

Yorum:

- **LightGBM** ayara en duyarlı model. Varsayılan hâli (100 ağaç, 31 yaprak) bu veri için fazla
  basit; daha fazla ve daha büyük ağaçla Random Forest'ı geçti.
- **Random Forest** varsayılan ayarlarla zaten çok iyi: tam derinlikte ağaçların varyansını
  bagging ortalaması dengeliyor. Kısıtlayıcı ayarlar (derinlik sınırı, büyük yaprak) modeli
  basitleştirip skoru düşürdü.
- **Süreçten bir ders:** İlk denemede bazı en iyi değerler arama alanının kenarında çıktı
  (Ridge `alpha=100`, LightGBM `learning_rate=0,2`) ve Random Forest'ın alanında varsayılan
  `max_depth=None` yoktu. En iyi değer kenardaysa daha iyisi alanın dışında olabileceği için
  alanlar genişletildi (alpha 1000'e, learning_rate 0,3'e kadar, None eklendi) ve arama
  tekrarlandı. Bu karar sadece CV sonuçlarına bakılarak verildi.

## 6. Sonuçlar ve model karşılaştırması

Kod: `src/train.py`, `src/evaluate.py`. Tablo: `results/metrics.csv`.

| Model | CV RMSE (seçilen) | Test MAE | Test RMSE | Test R² | Test MAPE | Eğitim süresi |
|---|---|---|---|---|---|---|
| Ridge | 7.792 | 4.607 | 7.878 | 0,880 | %26,1 | 0,7 sn |
| Random Forest | 3.211 | **1.077** | 2.764 | 0,985 | **%6,9** | 34 sn |
| **LightGBM** | **3.138** | 1.400 | **2.599** | **0,987** | %11,5 | 7 sn |

Metrikler: **MAE** tahminin ortalama kaç rupi şaştığı; **RMSE** büyük hataları daha ağır
cezalandırır; **R²** fiyattaki değişkenliğin ne kadarının açıklandığı; **MAPE** ortalama yüzde hata.

**Hangi model kazandı?** Model seçimi önceden belirlenen ölçüte, yani **CV RMSE**'ye göre yapıldı
ve **LightGBM** seçildi. Test setine bakarak seçim yapmak, test setini de eğitimin parçası yapar
(sızıntı); bu yüzden test sonuçları sadece raporlandı.

Test sonuçları ilginç bir ayrım gösteriyor:

- **LightGBM** RMSE ve R²'de en iyi: büyük hataları daha az.
- **Random Forest** MAE ve MAPE'de en iyi: tipik (özellikle ucuz Economy) biletlerde daha isabetli.
  Bunun nedeni tam derinlikteki ağaçların eğitimdeki çok benzer uçuşları neredeyse birebir
  hatırlaması. Ancak kaydedilen dosyası yaklaşık 190 MB (sıkıştırılmış) ve GitHub'ın 100 MB sınırını
  aşıyor; LightGBM modeli 4 MB.
- Ölçüt MAE olsaydı Random Forest seçilirdi. Fiyat tahmininde birkaç büyük hata (ör. Business
  bileti 20 bin rupi yanlış tahmin etmek) daha zararlı olduğu için RMSE ölçütü uygun bulundu.

**Ridge neden geride?** Gerçek-tahmin grafiğinde Ridge'in Business biletlerde çok dağıldığı
görülüyor. Doğrusal model `days_left`'in eşik etkisini ve "sınıf × havayolu × güzergâh"
etkileşimlerini öğrenemiyor. Yine de R² = 0,88; sınıf tek başına fiyatın büyük kısmını açıklıyor.

![Gerçek ve tahmin](../results/figures/pred_vs_actual.png)

**Sınıfa göre hata (Test MAE, rupi):**

| Model | Economy | Business |
|---|---|---|
| Ridge | 1.804 | 10.803 |
| Random Forest | 605 | 2.120 |
| LightGBM | 934 | 2.432 |

Business biletlerde hata rupi olarak 2-3 kat daha büyük; ama Business fiyatları ~8 kat yüksek
olduğu için yüzde olarak Business tahminleri daha isabetli.

![Sınıfa göre MAE](../results/figures/per_class_mae.png)
![Artıklar](../results/figures/residuals.png)

**Fiyatı en çok ne belirliyor?** İki ağaç modelinde de açık ara `class` (önem payı RF'de 0,88,
LightGBM'de 0,81). Sonra `duration`, havayolu (Vistara, Air India) ve `days_left` geliyor.
Ridge katsayıları da aynı resmi veriyor: log ölçekte `class` katsayısı 2,03, yani Business
yaklaşık e^2,03 ≈ **7,6 kat** daha pahalı; AirAsia diğer havayollarına göre yaklaşık %33 daha ucuz.

![Özellik önemleri](../results/figures/feature_importance.png)
![Ridge katsayıları](../results/figures/ridge_coefficients.png)

## 7. Web uygulaması

Kod: `app/app.py`. Çalıştırma: `streamlit run app/app.py`.\
Canlı uygulama (Streamlit Community Cloud): https://ucusfiyattahmini-fjzabdzfvk2ftjffqkdcxa.streamlit.app/

<!-- Ekran görüntüsü: uygulamayı çalıştırıp reports/app.png olarak kaydet ve bu satırı ![Uygulama](app.png) ile değiştir -->

- Kullanıcı formdan havayolu, şehirler, zaman dilimleri, aktarma, sınıf, süre ve uçuşa kalan
  günü seçer; seçenekler eğitim verisinden üretildiği için yazılışlar modelle birebir aynı.
- Uygulama kaydedilmiş Pipeline'ı (`models/model.joblib`, LightGBM) yükler ve tahmini fiyatı,
  modelin o sınıftaki ortalama test hatasıyla (±MAE) birlikte gösterir.
- **"Ne zaman almalıyım?"** grafiği: aynı uçuş için uçuşa kalan gün 1'den 49'a kadar değiştirilip
  tahmin edilir ve en ucuz gün gösterilir.
- Süre alanı, seçilen güzergâh ve aktarma için eğitim verisindeki medyan süreyle doldurulur.
- Kalkış ve varış aynıysa uyarı verir. Business seçilip Business uçuşu olmayan bir havayolu
  seçilirse veya seçilen birleşim eğitim verisinde hiç yoksa kullanıcıyı uyarır.
- Yan panelde üç modelin karşılaştırma tablosu bulunur.

## 8. Sınırlamalar ve sonuç

**Sınırlamalar**

- Veri 2022'nin iki ayından ve tek bir siteden geliyor; model bugünkü fiyatlara, mevsimlere veya
  bayram dönemlerine genellenemez.
- Sadece 6 şehir ve 6 havayolu var; listede olmayan bir güzergâh için tahmin yapılamaz.
- Hiperparametre araması 60 bin satırlık örneklemde yapıldı; tüm veride en iyi olan ayar biraz
  farklı olabilir.
- Uygulamada görülmemiş birleşimler (ör. hiç olmayan aktarmasız bir Business uçuşu) için model
  ekstrapolasyon yapar; uygulama bu durumda uyarı veriyor.

**Sonuç**
Üç model karşılaştırıldı. Doğrusal taban çizgisi (Ridge, R² 0,88) bile sınıf bilgisi sayesinde
fiyatın çoğunu açıkladı; ağaç modelleri doğrusal olmayan ve etkileşimli ilişkileri yakalayarak
hatayı üç-dört kat azalttı (R² ≈ 0,99). Önceden belirlenen CV RMSE ölçütüne göre LightGBM
seçildi; hiperparametre optimizasyonu LightGBM'in hatasını %21 azalttı. Random Forest tipik
biletlerde biraz daha isabetli olsa da LightGBM daha az büyük hata yapıyor, 5 kat hızlı eğitiliyor
ve web uygulamasında kullanılabilecek kadar küçük.
