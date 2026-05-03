# =============================================================================
# StockMarketAnalyzer — visualizer.py
# =============================================================================
"""Zaman serisi görselleştirme modülü.

Bu modül, ``matplotlib`` ve ``seaborn`` kütüphaneleri ile aşağıdaki
grafikleri çizer:

* Zaman serisi çizgi grafiği (fiyat + teknik göstergeler)
* Bollinger Bantları grafiği
* Otokorelasyon (ACF) ve Kısmi Otokorelasyon (PACF) grafikleri
* Model artıkları (residuals) grafiği
* Q-Q (Quantile-Quantile) grafiği

Typical usage::

    viz = TimeSeriesVisualizer(df)
    viz.plot_time_series(column="Close")
    viz.plot_acf_pacf(column="Close", lags=40)
    viz.plot_qq(residuals)
"""

from __future__ import annotations

import logging
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats as sp_stats
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

logger: logging.Logger = logging.getLogger(__name__)

# Seaborn tema ayarı
sns.set_theme(style="darkgrid", palette="muted", font_scale=1.1)


class TimeSeriesVisualizer:
    """Zaman serisi verisi için çeşitli grafikler üreten sınıf.

    Attributes:
        df: Tarih indeksli DataFrame.
    """

    def __init__(self, df: pd.DataFrame) -> None:
        """``TimeSeriesVisualizer`` nesnesi oluşturur.

        Args:
            df: Tarih indeksli OHLCV (veya türev sütunlar eklenmiş)
                DataFrame.

        Raises:
            ValueError: DataFrame boşsa.
        """
        if df.empty:
            raise ValueError("Görselleştirme için DataFrame boş olamaz.")

        self.df: pd.DataFrame = df.copy()
        logger.info(
            "TimeSeriesVisualizer oluşturuldu → %d satır.", len(self.df)
        )

    # ------------------------------------------------------------------
    # Zaman serisi grafikleri
    # ------------------------------------------------------------------

    def plot_time_series(
        self,
        column: str = "Close",
        title: Optional[str] = None,
        figsize: tuple[int, int] = (14, 6),
        show_ma: bool = True,
        show_ema: bool = True,
    ) -> plt.Figure:
        """Zaman serisi çizgi grafiği çizer.

        Eğer DataFrame'de MA ve EMA sütunları varsa bunlar da grafiğe
        eklenir.

        Args:
            column: Çizilecek ana sütun adı.
            title: Grafik başlığı. ``None`` ise otomatik oluşturulur.
            figsize: Grafik boyutu ``(genişlik, yükseklik)``.
            show_ma: MA sütunları varsa gösterilsin mi.
            show_ema: EMA sütunları varsa gösterilsin mi.

        Returns:
            Oluşturulan ``matplotlib.figure.Figure`` nesnesi.
        """
        fig, ax = plt.subplots(figsize=figsize)

        ax.plot(
            self.df.index,
            self.df[column],
            label=column,
            linewidth=1.5,
            color="#1f77b4",
        )

        # Hareketli Ortalama sütunlarını otomatik algıla ve çiz
        if show_ma:
            ma_cols = [c for c in self.df.columns if c.startswith("MA_")]
            for col in ma_cols:
                ax.plot(
                    self.df.index,
                    self.df[col],
                    label=col,
                    linestyle="--",
                    linewidth=1.0,
                )

        # Üstel Hareketli Ortalama sütunlarını otomatik algıla ve çiz
        if show_ema:
            ema_cols = [c for c in self.df.columns if c.startswith("EMA_")]
            for col in ema_cols:
                ax.plot(
                    self.df.index,
                    self.df[col],
                    label=col,
                    linestyle="-.",
                    linewidth=1.0,
                )

        ax.set_title(title or f"{column} — Zaman Serisi Grafiği")
        ax.set_xlabel("Tarih")
        ax.set_ylabel("Fiyat")
        ax.legend(loc="best")
        fig.tight_layout()

        logger.info("Zaman serisi grafiği çizildi (sütun='%s').", column)
        plt.show()
        return fig

    def plot_bollinger_bands(
        self,
        column: str = "Close",
        figsize: tuple[int, int] = (14, 6),
    ) -> plt.Figure:
        """Bollinger Bantları grafiği çizer.

        DataFrame'de ``BB_Middle``, ``BB_Upper``, ``BB_Lower``
        sütunları bulunmalıdır (``StatsProcessor.compute_bollinger_bands``
        ile hesaplanır).

        Args:
            column: Fiyat sütunu adı.
            figsize: Grafik boyutu.

        Returns:
            Oluşturulan ``matplotlib.figure.Figure`` nesnesi.

        Raises:
            KeyError: Bollinger sütunları bulunamazsa.
        """
        required: list[str] = ["BB_Middle", "BB_Upper", "BB_Lower"]
        missing: list[str] = [
            c for c in required if c not in self.df.columns
        ]
        if missing:
            raise KeyError(
                f"Bollinger Bantları sütunları eksik: {missing}. "
                "Önce StatsProcessor.compute_bollinger_bands() çağırın."
            )

        fig, ax = plt.subplots(figsize=figsize)

        ax.plot(
            self.df.index,
            self.df[column],
            label=column,
            linewidth=1.2,
            color="#1f77b4",
        )
        ax.plot(
            self.df.index,
            self.df["BB_Middle"],
            label="Orta Bant (SMA)",
            linestyle="--",
            color="#ff7f0e",
        )
        ax.plot(
            self.df.index,
            self.df["BB_Upper"],
            label="Üst Bant",
            linestyle="--",
            color="#2ca02c",
        )
        ax.plot(
            self.df.index,
            self.df["BB_Lower"],
            label="Alt Bant",
            linestyle="--",
            color="#d62728",
        )
        ax.fill_between(
            self.df.index,
            self.df["BB_Upper"],
            self.df["BB_Lower"],
            alpha=0.15,
            color="grey",
        )

        ax.set_title(f"{column} — Bollinger Bantları")
        ax.set_xlabel("Tarih")
        ax.set_ylabel("Fiyat")
        ax.legend(loc="best")
        fig.tight_layout()

        logger.info("Bollinger Bantları grafiği çizildi.")
        plt.show()
        return fig

    # ------------------------------------------------------------------
    # ACF / PACF grafikleri
    # ------------------------------------------------------------------

    def plot_acf_pacf(
        self,
        column: str = "Close",
        lags: int = 40,
        figsize: tuple[int, int] = (14, 5),
    ) -> plt.Figure:
        """ACF ve PACF grafiklerini yan yana çizer.

        * **ACF (Otokorelasyon Fonksiyonu):** Serinin kendi gecikmeli
          değerleriyle korelasyonunu gösterir. MA(q) sırasını belirlemede
          kullanılır.
        * **PACF (Kısmi Otokorelasyon Fonksiyonu):** Ara gecikmelerin
          etkisi çıkarıldıktan sonraki korelasyonu gösterir. AR(p)
          sırasını belirlemede kullanılır.

        Args:
            column: Analiz edilecek sütun adı.
            lags: Gösterilecek gecikme sayısı.
            figsize: Grafik boyutu.

        Returns:
            Oluşturulan ``matplotlib.figure.Figure`` nesnesi.
        """
        series: pd.Series = self.df[column].dropna()

        fig, axes = plt.subplots(1, 2, figsize=figsize)

        plot_acf(series, lags=lags, ax=axes[0], title="ACF (Otokorelasyon)")
        plot_pacf(
            series,
            lags=lags,
            ax=axes[1],
            title="PACF (Kısmi Otokorelasyon)",
            method="ywm",
        )

        fig.suptitle(
            f"{column} — ACF ve PACF Grafikleri", fontsize=14, y=1.02
        )
        fig.tight_layout()

        logger.info(
            "ACF/PACF grafikleri çizildi (sütun='%s', lags=%d).",
            column,
            lags,
        )
        plt.show()
        return fig

    # ------------------------------------------------------------------
    # Artık (Residual) grafikleri
    # ------------------------------------------------------------------

    def plot_residuals(
        self,
        residuals: pd.Series,
        figsize: tuple[int, int] = (14, 8),
    ) -> plt.Figure:
        """Model artıklarının dört panelli teşhis grafiğini çizer.

        Paneller:
            1. Artıkların zaman serisi grafiği
            2. Artık histogramı + KDE
            3. ACF grafiği
            4. Q-Q grafiği

        Args:
            residuals: Model artıkları (residuals) serisi.
            figsize: Grafik boyutu.

        Returns:
            Oluşturulan ``matplotlib.figure.Figure`` nesnesi.
        """
        resid: pd.Series = residuals.dropna()

        fig, axes = plt.subplots(2, 2, figsize=figsize)

        # Panel 1: Artık zaman serisi
        axes[0, 0].plot(resid.index, resid.values, linewidth=0.8)
        axes[0, 0].axhline(y=0, color="red", linestyle="--", linewidth=0.8)
        axes[0, 0].set_title("Artıklar (Residuals)")
        axes[0, 0].set_xlabel("Tarih")
        axes[0, 0].set_ylabel("Artık Değer")

        # Panel 2: Histogram + KDE
        sns.histplot(resid, kde=True, ax=axes[0, 1], color="#4c72b0")
        axes[0, 1].set_title("Artık Dağılımı")
        axes[0, 1].set_xlabel("Artık Değer")

        # Panel 3: ACF
        plot_acf(resid, ax=axes[1, 0], title="Artık ACF")

        # Panel 4: Q-Q Plot
        sp_stats.probplot(resid, dist="norm", plot=axes[1, 1])
        axes[1, 1].set_title("Q-Q Grafiği (Normal)")

        fig.suptitle("Model Artık Teşhisi", fontsize=14, y=1.02)
        fig.tight_layout()

        logger.info("Artık teşhis grafikleri çizildi.")
        plt.show()
        return fig

    def plot_qq(
        self,
        residuals: pd.Series,
        figsize: tuple[int, int] = (7, 6),
    ) -> plt.Figure:
        """Q-Q (Quantile-Quantile) grafiği çizer.

        Artıkların normal dağılıma uygunluğunu görsel olarak
        değerlendirmek için kullanılır. Noktalar 45° çizgisine
        yakınsa, normal dağılım varsayımı geçerlidir.

        Args:
            residuals: Model artıkları serisi.
            figsize: Grafik boyutu.

        Returns:
            Oluşturulan ``matplotlib.figure.Figure`` nesnesi.
        """
        fig, ax = plt.subplots(figsize=figsize)
        sp_stats.probplot(residuals.dropna(), dist="norm", plot=ax)
        ax.set_title("Q-Q Grafiği (Normal Dağılım)")
        fig.tight_layout()

        logger.info("Q-Q grafiği çizildi.")
        plt.show()
        return fig

    # ------------------------------------------------------------------
    # Dunder methods
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        """Nesnenin geliştirici dostu string gösterimi."""
        return f"TimeSeriesVisualizer(rows={len(self.df)})"

    def __str__(self) -> str:
        """Nesnenin kullanıcı dostu string gösterimi."""
        return f"[TimeSeriesVisualizer] {len(self.df)} satır"
