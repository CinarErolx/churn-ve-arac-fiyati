# Yapay Zeka Dersi Projesi

**Çınar EROL - 2400005263**

churn-ve-arac-fiyati
Bu benim Yapay Zeka dersi projem. İki problem türü seçtim: tablo verisiyle sınıflandırma
(Telco müşteri kaybı tahmini) ve regresyon (ikinci el araç fiyat tahmini).

Her iki modülde sıra aynı: veriyi temizledim ve ayırdım, sızıntısız ön işleme yaptım,
birkaç model eğitip karşılaştırdım, sonra modellerin hangi özelliklere baktığını SHAP ve
Permutation Importance ile inceledim. Modelleri test sonucuna göre değil, eğitim verisindeki
5 katlı çapraz doğrulamaya göre seçtim.

**Yapılan problemler ve modeller:**

| Modül | Problem | Veri | Modeller |
|---|---|---|---|
| 3 | Tabular sınıflandırma | Telco Customer Churn (7043 × 21) | Lojistik Regresyon, XGBoost, MLP (SMOTE'lu ve SMOTE'suz) |
| 4 | Tabular regresyon | Used Car Price (4009 × 12) | Ridge, Lasso, Random Forest, MLP (log fiyat üzerinde) |

**En iyi modeller:**

| Modül | En iyi model | Ana sonuç |
|---|---|---|
| 3 – Sınıflandırma | XGBoost (eşik 0.35) | Test F1 0.622, Recall 0.706, PR-AUC 0.656 |
| 4 – Regresyon | Random Forest | CV RMSE 23.862 $, CV R² 0.779, test R² (log) 0.824 |

Regresyonda tam test setindeki RMSE (135.843 $) 1M $ üstü üç aracın yanlış tahmin
edilmesinden şişti. Bu araçlar çıkarılınca 23.876 $ oldu. Bu eşik test hatalarına
bakıldıktan sonra seçildiği için ana sonuç değil, ek analizdir.

Ayrıntılı bulgular ve yorumlar: `reports/Proje_Raporu.pdf`

## Kurulum

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Çalıştırma (proje kökünden)

```bash
python -m src.m03_classification.run --data data/WA_Fn-UseC_-Telco-Customer-Churn.csv
python -m src.m04_regression.run     --data data/used_cars.csv
```

Grafikler `outputs/figures/`, tablolar `outputs/tables/` altına yazılır.
Veri setlerinin nasıl indirileceği için `data/README.md` dosyasına bakın.

## Yapı

```
├── src/
│   ├── common.py              # sabit tohum (RANDOM_STATE=42), kayıt yardımcıları
│   ├── m03_classification/    # preprocess.py, train.py, explain.py, run.py
│   └── m04_regression/        # preprocess.py, train.py, explain.py, run.py
├── data/                      # veri (repoya konmaz) + indirme notları
├── notebooks/                 # çalışmanın yapıldığı Colab defterleri
├── outputs/{figures,tables}/  # üretilen grafik ve tablolar
└── reports/                   # teknik rapor (PDF)
```

## Tasarım kararları

- **Sızıntı önleme:** Imputer, scaler ve encoder yalnızca eğitim verisinde `fit` edilir
  (sklearn/imblearn `Pipeline`). SMOTE yalnızca eğitim katlarına uygulanır.
- **Model seçimi** yalnızca eğitim verisinde 5 katlı CV ile yapılır; test seti sonda kullanılır.
- **Sınıflandırma eşiği** test setinde değil, eğitim verisinde out-of-fold tahminlerle seçilir.
- **Regresyonda** hedef `log1p` ile dönüştürülür (çarpıklık 19.51 → 0.11), metrikler dolara
  geri çevrilerek hesaplanır (`TransformedTargetRegressor`).
- **Tekrarlanabilirlik:** tüm modellerde ve bölmelerde `random_state=42`.

## Sınırlılıklar

- Hiperparametre optimizasyonu yapılmadı.
- Tek bir train/test ayrımı kullanıldı; sonuçlar bu ayrıma ve sabit tohuma aittir.
- Regresyonda 1M $ üstü araçlar çok az olduğundan tam test setinde RMSE bu araçlar yüzünden
  şişer. 1M $ eşiği test hatalarına bakıldıktan sonra seçildiği için yalnızca ek analizdir.
