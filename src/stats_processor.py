# =============================================================================
# StockMarketAnalyzer — stats_processor.py
# =============================================================================
"""İstatistiksel hesaplamalar ve durağanlık testleri modülü.

Bu modül şu işlevleri sağlar:

* **Hareketli Ortalama (MA)** hesaplama
* **Üstel Hareketli Ortalama (EMA)** hesaplama
* **Bollinger Bantları** (SMA ± 2σ) hesaplama
* **Genişletilmiş Dickey-Fuller (ADF)** durağanlık testi
* **Ljung-Box** beyaz gürültü testi (artık teşhisi)

Typical usage::

    processor = StatsProcessor(df, column="Close")
    processor.compute_moving_average(window=20)
    processor.compute_ema(span=20)
    processor.compute_bollinger_bands(window=20)
    adf_result = processor.adf_test()
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from scipy import stats as sp_stats
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.diagnostic import acorr_ljungbox

logger: logging.Logger = logging.getLogger(__name__)


class StatsProcessor:
    """Zaman serisi verisine istatistiksel dönüşümler ve testler uygulayan sınıf.

    Attributes:
        df: Analiz edilecek DataFrame (tarih indeksli).
        column: Analiz edilecek sütun adı (ör. ``"Close"``).
    """

    def __init__(self, df: pd.DataFrame, column: str = "Close") -> None:
        """``StatsProcessor`` nesnesi oluşturur.

        Args:
            df: Tarih indeksli OHLCV DataFrame.
            column: Analiz edilecek sayısal sütunun adı.

        Raises:
            KeyError: Belirtilen sütun DataFrame'de yoksa.
            ValueError: DataFrame boşsa.
        """
        if df.empty:
            raise ValueError("DataFrame boş olamaz.")
        if column not in df.columns:
            raise KeyError(
                f"'{column}' sütunu DataFrame'de bulunamadı. "
                f"Mevcut sütunlar: {list(df.columns)}"
            )

        self.df: pd.DataFrame = df.copy()
        self.column: str = column

        logger.info(
            "StatsProcessor oluşturuldu → sütun='%s', satır sayısı=%d",
            self.column,
            len(self.df),
        )

    # ------------------------------------------------------------------
    # Teknik göstergeler
    # ------------------------------------------------------------------

    def compute_moving_average(self, window: int = 20) -> pd.Series:
        """Basit Hareketli Ortalama (SMA) hesaplar.

        SMA, belirli bir pencere boyunca fiyat değerlerinin aritmetik
        ortalamasıdır:

        .. math::
            SMA_t = \\frac{1}{n} \\sum_{i=0}^{n-1} x_{t-i}

        Args:
            window: Pencere boyutu (gün sayısı).

        Returns:
            Hesaplanan SMA serisi.
        """
        col_name: str = f"MA_{window}"
        self.df[col_name] = (
            self.df[self.column].rolling(window=window).mean()
        )
        logger.info(
            "%d günlük Hareketli Ortalama (MA) hesaplandı → '%s'",
            window,
            col_name,
        )
        return self.df[col_name]

    def compute_ema(self, span: int = 20) -> pd.Series:
        """Üstel Hareketli Ortalama (EMA) hesaplar.

        EMA, daha yakın gözlemlere daha yüksek ağırlık veren bir
        hareketli ortalamadır:

        .. math::
            EMA_t = \\alpha \\cdot x_t + (1 - \\alpha) \\cdot EMA_{t-1}

        burada :math:`\\alpha = 2 / (span + 1)`.

        Args:
            span: EMA aralığı (gün sayısı).

        Returns:
            Hesaplanan EMA serisi.
        """
        col_name: str = f"EMA_{span}"
        self.df[col_name] = (
            self.df[self.column].ewm(span=span, adjust=False).mean()
        )
        logger.info(
            "%d günlük Üstel Hareketli Ortalama (EMA) hesaplandı → '%s'",
            span,
            col_name,
        )
        return self.df[col_name]

    def compute_bollinger_bands(
        self, window: int = 20, num_std: float = 2.0
    ) -> pd.DataFrame:
        """Bollinger Bantlarını hesaplar.

        Bollinger Bantları, SMA etrafında standart sapma tabanlı üst ve
        alt bantlardan oluşur:

        .. math::
            \\text{Üst Bant} = SMA + k \\cdot \\sigma

        .. math::
            \\text{Alt Bant} = SMA - k \\cdot \\sigma

        burada *k* standart sapma çarpanıdır (varsayılan 2).

        Args:
            window: SMA pencere boyutu.
            num_std: Standart sapma çarpanı.

        Returns:
            ``['BB_Middle', 'BB_Upper', 'BB_Lower']`` sütunlarını
            içeren DataFrame.
        """
        sma: pd.Series = (
            self.df[self.column].rolling(window=window).mean()
        )
        std: pd.Series = (
            self.df[self.column].rolling(window=window).std()
        )

        self.df["BB_Middle"] = sma
        self.df["BB_Upper"] = sma + (num_std * std)
        self.df["BB_Lower"] = sma - (num_std * std)

        logger.info(
            "Bollinger Bantları hesaplandı (pencere=%d, k=%.1f).",
            window,
            num_std,
        )
        return self.df[["BB_Middle", "BB_Upper", "BB_Lower"]]

    # ------------------------------------------------------------------
    # İstatistiksel testler
    # ------------------------------------------------------------------

    def adf_test(self) -> Dict[str, Any]:
        """Genişletilmiş Dickey-Fuller (ADF) durağanlık testi uygular.

        ADF testi, bir zaman serisinin birim kök içerip içermediğini
        sınar. Boş hipotez (H₀): seri birim kök içerir (durağan
        değildir).

        Returns:
            Aşağıdaki anahtarları içeren sözlük:
                - ``test_statistic`` (float): ADF test istatistiği.
                - ``p_value`` (float): p-değeri.
                - ``used_lag`` (int): Kullanılan gecikme sayısı.
                - ``n_obs`` (int): Gözlem sayısı.
                - ``critical_values`` (dict): Kritik değerler.
                - ``is_stationary`` (bool): p < 0.05 ise ``True``.

        Raises:
            ValueError: Seri yeterli gözlem içermiyorsa.
        """
        series: pd.Series = self.df[self.column].dropna()

        if len(series) < 20:
            raise ValueError(
                "ADF testi için en az 20 gözlem gereklidir. "
                f"Mevcut gözlem: {len(series)}"
            )

        logger.info(
            "'%s' sütunu için ADF testi uygulanıyor...", self.column
        )

        result = adfuller(series, autolag="AIC")

        adf_output: Dict[str, Any] = {
            "test_statistic": float(result[0]),
            "p_value": float(result[1]),
            "used_lag": int(result[2]),
            "n_obs": int(result[3]),
            "critical_values": result[4],
            "is_stationary": result[1] < 0.05,
        }

        # İstatistiksel yorum logla
        logger.info("=" * 60)
        logger.info("ADF Testi Sonuçları — '%s'", self.column)
        logger.info("-" * 60)
        logger.info(
            "  Test İstatistiği : %.6f", adf_output["test_statistic"]
        )
        logger.info(
            "  p-değeri         : %.6f", adf_output["p_value"]
        )
        logger.info(
            "  Kullanılan Lag   : %d", adf_output["used_lag"]
        )
        logger.info(
            "  Gözlem Sayısı    : %d", adf_output["n_obs"]
        )

        for key, val in adf_output["critical_values"].items():
            logger.info("  Kritik Değer (%s) : %.6f", key, val)

        if adf_output["is_stationary"]:
            logger.info(
                "  ✅ YORUM: p-değeri < 0.05 → H₀ reddedildi. "
                "Seri İSTATİSTİKSEL OLARAK DURAĞANDIR."
            )
        else:
            logger.info(
                "  ⚠️  YORUM: p-değeri ≥ 0.05 → H₀ reddedilemedi. "
                "Seri DURAĞAN DEĞİLDİR. Fark alma (differencing) "
                "uygulanması önerilir."
            )
        logger.info("=" * 60)

        return adf_output

    def ljung_box_test(
        self,
        residuals: pd.Series,
        lags: int = 10,
        significance: float = 0.05,
    ) -> pd.DataFrame:
        """Ljung-Box testi ile artıklardaki otokorelasyonu sınar.

        Bu test, model artıklarının (residuals) bağımsız olup olmadığını
        kontrol eder. p > ``significance`` ise artıklar beyaz gürültü
        (white noise) olarak kabul edilir.

        Args:
            residuals: Model artıkları (residual) serisi.
            lags: Test edilecek gecikme sayısı.
            significance: Anlamlılık düzeyi (varsayılan 0.05).

        Returns:
            Ljung-Box test istatistikleri ve p-değerleri içeren
            ``pd.DataFrame``.
        """
        logger.info(
            "Ljung-Box testi uygulanıyor (lags=%d, α=%.2f)...",
            lags,
            significance,
        )

        lb_result: pd.DataFrame = acorr_ljungbox(
            residuals.dropna(), lags=lags, return_df=True
        )

        # Son lag için karar logla
        last_p: float = float(lb_result["lb_pvalue"].iloc[-1])

        logger.info("=" * 60)
        logger.info("Ljung-Box Testi Sonuçları (lag=%d)", lags)
        logger.info("-" * 60)
        logger.info("  Son lag p-değeri: %.6f", last_p)

        if last_p > significance:
            logger.info(
                "  ✅ YORUM: p > %.2f → Artıklarda anlamlı "
                "otokorelasyon YOKTUR. Artıklar beyaz gürültüdür "
                "(white noise). Model yeterlidir.",
                significance,
            )
        else:
            logger.info(
                "  ⚠️  YORUM: p ≤ %.2f → Artıklarda anlamlı "
                "otokorelasyon VARDIR. Artıklar beyaz gürültü "
                "değildir. Model iyileştirilmelidir.",
                significance,
            )
        logger.info("=" * 60)

        return lb_result

    # ------------------------------------------------------------------
    # Yardımcı metotlar
    # ------------------------------------------------------------------

    def get_series(self) -> pd.Series:
        """Analiz edilen sütunun serisini döndürür.

        Returns:
            Seçili sütuna ait ``pd.Series``.
        """
        return self.df[self.column]

    def summary(self) -> pd.DataFrame:
        """Verinin tanımlayıcı istatistiklerini döndürür.

        Returns:
            ``describe()`` çıktısı.
        """
        desc: pd.DataFrame = self.df[[self.column]].describe()
        logger.info("Tanımlayıcı istatistikler:\n%s", desc)
        return desc

    # ------------------------------------------------------------------
    # Dunder methods
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        """Nesnenin geliştirici dostu string gösterimi."""
        return (
            f"StatsProcessor(column='{self.column}', "
            f"rows={len(self.df)})"
        )

    def __str__(self) -> str:
        """Nesnenin kullanıcı dostu string gösterimi."""
        return (
            f"[StatsProcessor] Sütun: {self.column} | "
            f"{len(self.df)} satır"
        )
