# 📈 StockMarketAnalyzer — Hisse Senedi ve Zaman Serisi Analiz Aracı

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Code style: PEP 8](https://img.shields.io/badge/code%20style-PEP%208-orange.svg)](https://peps.python.org/pep-0008/)

**StockMarketAnalyzer**, hisse senedi fiyat verilerini `yfinance` üzerinden çekerek istatistiksel zaman serisi analizleri gerçekleştiren, ARIMA modeli kuran ve sonuçları görselleştiren açık kaynaklı bir Python projesidir.

Proje tamamen **Nesne Yönelimli Programlama (OOP)** prensiplerine uygun, **PEP 8** standartlarında ve **Google-style docstring** formatıyla yazılmıştır.

---

## 📂 Proje Yapısı

```
StockMarketAnalyzer/
├── .gitignore
├── README.md
├── requirements.txt
├── data/                  # İndirilen / oluşturulan veri dosyaları
├── notebooks/             # Keşifsel analiz Jupyter notebook'ları
├── tests/                 # Birim testleri
└── src/
    ├── __init__.py
    ├── main.py            # Uçtan uca analiz akışı (entry-point)
    ├── data_fetcher.py    # yfinance ile veri çekme
    ├── stats_processor.py # İstatistiksel hesaplamalar & testler
    ├── model_builder.py   # ARIMA modelleme & teşhis
    └── visualizer.py      # Grafik çizimleri (ACF, PACF, Q-Q, vs.)
```

---

## 🚀 Kurulum (Installation)

### 1. Depoyu klonlayın

```bash
git clone https://github.com/<kullanici_adi>/StockMarketAnalyzer.git
cd StockMarketAnalyzer
```

### 2. Sanal ortam oluşturun (önerilir)

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

### 3. Bağımlılıkları yükleyin

```bash
pip install -r requirements.txt
```

---

## 🖥️ Kullanım (Usage)

### Komut satırından çalıştırma

```bash
python -m src.main --ticker AAPL --start 2020-01-01 --end 2024-12-31 --order 1 1 1
```

| Parametre   | Açıklama                                  | Varsayılan       |
| ----------- | ----------------------------------------- | ---------------- |
| `--ticker`  | Yahoo Finance hisse senedi sembolü        | `AAPL`           |
| `--start`   | Başlangıç tarihi (`YYYY-MM-DD`)           | `2020-01-01`     |
| `--end`     | Bitiş tarihi (`YYYY-MM-DD`)              | Bugünün tarihi   |
| `--order`   | ARIMA `(p, d, q)` sırası                  | `1 1 1`          |

### Python betiği olarak

```python
from src.data_fetcher import DataFetcher
from src.stats_processor import StatsProcessor
from src.model_builder import ModelBuilder
from src.visualizer import TimeSeriesVisualizer

# 1. Veri çek
fetcher = DataFetcher(ticker="MSFT", start="2021-01-01", end="2024-01-01")
df = fetcher.fetch()

# 2. İstatistiksel göstergeleri hesapla
processor = StatsProcessor(df, column="Close")
processor.compute_moving_average(window=20)
processor.compute_ema(span=20)
processor.compute_bollinger_bands(window=20)
processor.adf_test()

# 3. Görselleştir
viz = TimeSeriesVisualizer(df)
viz.plot_time_series(column="Close")
viz.plot_acf_pacf(column="Close", lags=40)

# 4. ARIMA modeli kur
builder = ModelBuilder(df, column="Close", order=(1, 1, 1))
results = builder.fit()
builder.summary()
builder.ljung_box_test()
```

---

## 📊 İstatistiksel Arka Plan

### 1. Genişletilmiş Dickey-Fuller (ADF) Testi

ADF testi, bir zaman serisinin **birim kök** (unit root) içerip içermediğini sınar. Boş hipotez (**H₀**), serinin birim kök içerdiği (yani **durağan olmadığı**) yönündedir.

$$
\Delta y_t = \alpha + \beta t + \gamma y_{t-1} + \sum_{i=1}^{p} \delta_i \Delta y_{t-i} + \varepsilon_t
$$

- **p-değeri < 0.05** → H₀ reddedilir → Seri **durağan** kabul edilir.
- **p-değeri ≥ 0.05** → H₀ reddedilemez → Seri **durağan değildir**; fark alma (`differencing`) gerekebilir.

### 2. ARIMA(p, d, q) Modeli

ARIMA, durağan olmayan serileri de modelleyebilen üç bileşenli bir yapıdır:

| Bileşen | Anlam                               |
| ------- | ----------------------------------- |
| **AR(p)** | Geçmiş *p* gözleme dayalı otoregresif terimler |
| **I(d)**  | Durağanlık için uygulanan *d* kez fark alma   |
| **MA(q)** | Geçmiş *q* hata terimine dayalı hareketli ortalama |

$$
\phi(B)(1-B)^d y_t = \theta(B) \varepsilon_t
$$

Parametre seçimi:
- **ACF grafiği** → MA sırasını (*q*) belirlemeye yardımcı olur.
- **PACF grafiği** → AR sırasını (*p*) belirlemeye yardımcı olur.

### 3. AIC ve BIC (Model Seçim Kriterleri)

Rakip modeller arasında seçim yapmak için bilgi kriterleri kullanılır:

$$
AIC = 2k - 2\ln(\hat{L})
$$

$$
BIC = k\ln(n) - 2\ln(\hat{L})
$$

- *k* = tahmin edilen parametre sayısı, *n* = gözlem sayısı, *L̂* = maksimum olabilirlik değeri.
- **Düşük AIC / BIC** → Daha iyi model.
- BIC, parametre sayısını AIC'den daha sert cezalandırır ve daha **tutumlu** (parsimonious) modeli tercih eder.

### 4. Ljung-Box Testi (Artık Teşhisi)

Model kurulduktan sonra artıkların (**residuals**) bağımsız olup olmadığı kontrol edilmelidir. Ljung-Box testi, artıklarda **otokorelasyon** bulunup bulunmadığını sınar.

$$
Q = n(n+2) \sum_{k=1}^{h} \frac{\hat{\rho}_k^2}{n-k}
$$

- **p-değeri > 0.05** → Artıklarda anlamlı otokorelasyon **yoktur** → Artıklar **beyaz gürültüdür** → Model yeterlidir.
- **p-değeri ≤ 0.05** → Artıklarda yapı kalmıştır → Model iyileştirilmelidir.

---

## 🧪 Testler

```bash
pytest tests/ -v
```

---

## 📜 Lisans

Bu proje [MIT Lisansı](https://opensource.org/licenses/MIT) ile lisanslanmıştır.

---

## 🤝 Katkıda Bulunma

1. Bu depoyu **fork**'layın.
2. Yeni bir dal oluşturun: `git checkout -b feature/yeni-ozellik`
3. Değişikliklerinizi commit edin: `git commit -m 'feat: yeni özellik eklendi'`
4. Dalı push edin: `git push origin feature/yeni-ozellik`
5. Bir **Pull Request** açın.

---

> Geliştirici: **Haydarhan Kirazlı** · 2026
