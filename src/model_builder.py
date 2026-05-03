# =============================================================================
# StockMarketAnalyzer — model_builder.py
# =============================================================================
"""ARIMA modelleme ve teşhis (diagnostic) modülü.

Bu modül şu işlevleri sağlar:

* ARIMA(p, d, q) modelinin kurulması ve eğitilmesi
* AIC ve BIC bilgi kriterlerinin raporlanması
* Model artıklarının Ljung-Box testi ile beyaz gürültü kontrolü
* ``TimeSeriesVisualizer`` üzerinden Q-Q ve artık grafikleri çizimi

**Parametre Seçimi Mantığı (ACF / PACF):**

- **p (AR sırası):** PACF grafiğinde güven aralığı dışına çıkan ilk
  anlamlı gecikme sayısına bakılır. PACF lag=k'dan sonra kesiliyorsa
  (cut-off), p ≈ k olarak seçilir.
- **d (fark alma derecesi):** ADF testi ile seri durağan hale gelene
  kadar fark alma uygulanır. Genellikle d=0 (durağan) veya d=1 (bir
  kez fark alınmış) olur.
- **q (MA sırası):** ACF grafiğinde güven aralığı dışına çıkan ilk
  anlamlı gecikme sayısına bakılır. ACF lag=k'dan sonra kesiliyorsa,
  q ≈ k olarak seçilir.

AIC ve BIC kriterleri, birden fazla aday model arasında seçim yapmak
için kullanılır. Her iki kriterde de **düşük değer** daha iyi modeli
işaret eder. BIC, parametre sayısını daha sert cezalandırdığı için
daha tutumlu (parsimonious) modelleri tercih eder.

Typical usage::

    builder = ModelBuilder(df, column="Close", order=(1, 1, 1))
    results = builder.fit()
    builder.summary()
    builder.ljung_box_test()
    builder.plot_diagnostics()
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.arima.model import ARIMAResultsWrapper

from src.stats_processor import StatsProcessor
from src.visualizer import TimeSeriesVisualizer

logger: logging.Logger = logging.getLogger(__name__)


class ModelBuilder:
    """ARIMA(p, d, q) modeli kuran, eğiten ve teşhis eden sınıf.

    Attributes:
        df: Tarih indeksli DataFrame.
        column: Modelleme yapılacak sütun adı.
        order: ``(p, d, q)`` üçlüsü.
        model: Eğitilmiş ``ARIMA`` model nesnesi.
        results: Eğitim sonucu ``ARIMAResultsWrapper`` nesnesi.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        column: str = "Close",
        order: Tuple[int, int, int] = (1, 1, 1),
    ) -> None:
        """``ModelBuilder`` nesnesi oluşturur.

        Args:
            df: Tarih indeksli OHLCV DataFrame.
            column: Modelleme yapılacak sütun adı.
            order: ARIMA ``(p, d, q)`` parametreleri.

        Raises:
            KeyError: Sütun DataFrame'de bulunamazsa.
            ValueError: ``order`` üçlüsü negatif değerler içeriyorsa.
        """
        if column not in df.columns:
            raise KeyError(
                f"'{column}' sütunu DataFrame'de bulunamadı."
            )
        if any(v < 0 for v in order):
            raise ValueError(
                f"ARIMA sırası negatif olamaz: {order}"
            )

        self.df: pd.DataFrame = df.copy()
        self.column: str = column
        self.order: Tuple[int, int, int] = order
        self.model: Optional[ARIMA] = None
        self.results: Optional[ARIMAResultsWrapper] = None

        logger.info(
            "ModelBuilder oluşturuldu → sütun='%s', ARIMA%s",
            self.column,
            self.order,
        )

    # ------------------------------------------------------------------
    # Model eğitimi
    # ------------------------------------------------------------------

    def fit(self) -> ARIMAResultsWrapper:
        """ARIMA modelini verilere uydurur (fit).

        Returns:
            Eğitilmiş model sonuçları (``ARIMAResultsWrapper``).

        Raises:
            RuntimeError: Model uydurma sırasında hata oluşursa.
        """
        series: pd.Series = self.df[self.column].dropna()

        logger.info(
            "ARIMA%s modeli eğitiliyor (%d gözlem)...",
            self.order,
            len(series),
        )

        try:
            self.model = ARIMA(series, order=self.order)
            self.results = self.model.fit()
        except Exception as exc:
            logger.error(
                "ARIMA modeli uydurulurken hata: %s", exc, exc_info=True
            )
            raise RuntimeError(
                f"ARIMA{self.order} modeli uydurma hatası: {exc}"
            ) from exc

        logger.info("Model başarıyla eğitildi.")
        return self.results

    # ------------------------------------------------------------------
    # Model özeti ve bilgi kriterleri
    # ------------------------------------------------------------------

    def summary(self) -> str:
        """Model özetini loglar ve string olarak döndürür.

        AIC ve BIC değerleri ayrıca loglanır.

        Returns:
            ``statsmodels`` model özet metni.

        Raises:
            RuntimeError: Model henüz eğitilmemişse.
        """
        self._check_fitted()

        summary_text: str = str(self.results.summary())
        logger.info("ARIMA%s Model Özeti:\n%s", self.order, summary_text)

        return summary_text

    def get_information_criteria(self) -> Dict[str, float]:
        """AIC ve BIC değerlerini döndürür.

        * **AIC (Akaike Information Criterion):**
          ``AIC = 2k − 2 ln(L̂)``
        * **BIC (Bayesian Information Criterion):**
          ``BIC = k ln(n) − 2 ln(L̂)``

        Düşük değerler daha iyi model uyumunu gösterir.

        Returns:
            ``{"AIC": float, "BIC": float}`` sözlüğü.

        Raises:
            RuntimeError: Model henüz eğitilmemişse.
        """
        self._check_fitted()

        criteria: Dict[str, float] = {
            "AIC": float(self.results.aic),
            "BIC": float(self.results.bic),
        }

        logger.info("=" * 50)
        logger.info("Bilgi Kriterleri — ARIMA%s", self.order)
        logger.info("-" * 50)
        logger.info("  AIC : %.4f", criteria["AIC"])
        logger.info("  BIC : %.4f", criteria["BIC"])
        logger.info(
            "  → Düşük AIC/BIC, daha iyi model uyumunu gösterir."
        )
        logger.info("=" * 50)

        return criteria

    # ------------------------------------------------------------------
    # Artık teşhisi (Residual Diagnostics)
    # ------------------------------------------------------------------

    def get_residuals(self) -> pd.Series:
        """Model artıklarını (residuals) döndürür.

        Returns:
            Artık değerleri serisi.

        Raises:
            RuntimeError: Model henüz eğitilmemişse.
        """
        self._check_fitted()
        return self.results.resid

    def ljung_box_test(
        self, lags: int = 10, significance: float = 0.05
    ) -> pd.DataFrame:
        """Model artıklarına Ljung-Box testi uygular.

        Artıkların beyaz gürültü (white noise) olup olmadığını kontrol
        eder. Bu metot, ``StatsProcessor.ljung_box_test`` fonksiyonunu
        dahili olarak çağırır.

        Args:
            lags: Test edilecek gecikme sayısı.
            significance: Anlamlılık düzeyi.

        Returns:
            Ljung-Box test sonuçları DataFrame'i.

        Raises:
            RuntimeError: Model henüz eğitilmemişse.
        """
        self._check_fitted()

        residuals: pd.Series = self.get_residuals()

        # StatsProcessor'u artık testi için kullan
        processor = StatsProcessor(
            self.df, column=self.column
        )
        lb_result: pd.DataFrame = processor.ljung_box_test(
            residuals=residuals,
            lags=lags,
            significance=significance,
        )
        return lb_result

    def plot_diagnostics(self) -> None:
        """Model artıklarının teşhis grafiklerini çizer.

        ``TimeSeriesVisualizer.plot_residuals`` metodunu çağırarak
        dört panelli artık teşhis grafiğini (zaman serisi, histogram,
        ACF, Q-Q) üretir.

        Raises:
            RuntimeError: Model henüz eğitilmemişse.
        """
        self._check_fitted()

        residuals: pd.Series = self.get_residuals()

        viz = TimeSeriesVisualizer(self.df)
        viz.plot_residuals(residuals)

        logger.info(
            "ARIMA%s artık teşhis grafikleri çizildi.", self.order
        )

    def plot_qq(self) -> None:
        """Model artıklarının Q-Q grafiğini çizer.

        Artıkların normal dağılıma uygunluğunu görsel olarak değerlendirir.

        Raises:
            RuntimeError: Model henüz eğitilmemişse.
        """
        self._check_fitted()

        residuals: pd.Series = self.get_residuals()

        viz = TimeSeriesVisualizer(self.df)
        viz.plot_qq(residuals)

        logger.info("ARIMA%s Q-Q grafiği çizildi.", self.order)

    # ------------------------------------------------------------------
    # Tahmin (Forecast)
    # ------------------------------------------------------------------

    def forecast(self, steps: int = 30) -> pd.Series:
        """Geleceğe yönelik tahmin üretir.

        Args:
            steps: Tahmin edilecek adım (gün) sayısı.

        Returns:
            Tahmin edilen değerleri içeren ``pd.Series``.

        Raises:
            RuntimeError: Model henüz eğitilmemişse.
        """
        self._check_fitted()

        predictions: pd.Series = self.results.forecast(steps=steps)

        logger.info(
            "%d adımlık tahmin üretildi (ARIMA%s).",
            steps,
            self.order,
        )
        return predictions

    # ------------------------------------------------------------------
    # Dahili yardımcılar
    # ------------------------------------------------------------------

    def _check_fitted(self) -> None:
        """Modelin eğitilmiş olup olmadığını kontrol eder.

        Raises:
            RuntimeError: ``fit()`` henüz çağrılmamışsa.
        """
        if self.results is None:
            raise RuntimeError(
                "Model henüz eğitilmedi. Önce 'fit()' metodunu çağırın."
            )

    # ------------------------------------------------------------------
    # Dunder methods
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        """Nesnenin geliştirici dostu string gösterimi."""
        fitted: str = "fitted" if self.results else "not fitted"
        return (
            f"ModelBuilder(column='{self.column}', "
            f"order={self.order}, status={fitted})"
        )

    def __str__(self) -> str:
        """Nesnenin kullanıcı dostu string gösterimi."""
        status: str = "Eğitildi" if self.results else "Eğitilmedi"
        return (
            f"[ModelBuilder] ARIMA{self.order} | "
            f"Sütun: {self.column} | Durum: {status}"
        )
