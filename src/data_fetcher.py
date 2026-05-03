# =============================================================================
# StockMarketAnalyzer — data_fetcher.py
# =============================================================================
"""Yahoo Finance üzerinden hisse senedi verisi çekme modülü.

Bu modül, ``yfinance`` kütüphanesini kullanarak belirtilen hisse senedi
sembolü ve tarih aralığı için OHLCV (Open, High, Low, Close, Volume)
verilerini çeker. Tüm işlemler ``DataFetcher`` sınıfı içinde
kapsüllenmiştir.

Typical usage::

    fetcher = DataFetcher(ticker="AAPL", start="2020-01-01", end="2024-01-01")
    df = fetcher.fetch()
"""

from __future__ import annotations

import logging
from datetime import date
from typing import Optional

import pandas as pd
import yfinance as yf

logger: logging.Logger = logging.getLogger(__name__)


class DataFetcher:
    """Yahoo Finance API'si aracılığıyla hisse senedi verisi çeken sınıf.

    Attributes:
        ticker: Yahoo Finance hisse senedi sembolü (ör. ``"AAPL"``).
        start: Veri başlangıç tarihi (``YYYY-MM-DD``).
        end: Veri bitiş tarihi (``YYYY-MM-DD``).
        data: Çekilen OHLCV DataFrame'i (``fetch`` çağrılmadan önce
            ``None``).
    """

    def __init__(
        self,
        ticker: str = "AAPL",
        start: str = "2020-01-01",
        end: Optional[str] = None,
    ) -> None:
        """``DataFetcher`` nesnesi oluşturur.

        Args:
            ticker: Yahoo Finance hisse senedi sembolü.
            start: Başlangıç tarihi (``YYYY-MM-DD`` formatında).
            end: Bitiş tarihi. ``None`` ise bugünün tarihi kullanılır.

        Raises:
            ValueError: ``ticker`` boş bir string ise.
        """
        if not ticker or not ticker.strip():
            raise ValueError("Hisse senedi sembolü (ticker) boş olamaz.")

        self.ticker: str = ticker.upper().strip()
        self.start: str = start
        self.end: str = end or str(date.today())
        self.data: Optional[pd.DataFrame] = None

        logger.info(
            "DataFetcher oluşturuldu → ticker=%s, aralık=[%s, %s]",
            self.ticker,
            self.start,
            self.end,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fetch(self) -> pd.DataFrame:
        """Yahoo Finance'den OHLCV verisini çeker ve döndürür.

        Returns:
            ``pd.DataFrame``: Tarih indeksli OHLCV DataFrame.

        Raises:
            ConnectionError: API'ye erişilemediğinde.
            ValueError: Dönen veri boş olduğunda.
        """
        logger.info(
            "%s için veri çekme işlemi başlatılıyor [%s → %s]...",
            self.ticker,
            self.start,
            self.end,
        )

        try:
            stock: yf.Ticker = yf.Ticker(self.ticker)
            df: pd.DataFrame = stock.history(
                start=self.start,
                end=self.end,
                auto_adjust=True,
            )
        except Exception as exc:
            logger.error(
                "Veri çekilirken hata oluştu: %s", exc, exc_info=True
            )
            raise ConnectionError(
                f"'{self.ticker}' için veri çekilemedi: {exc}"
            ) from exc

        if df.empty:
            error_msg: str = (
                f"'{self.ticker}' sembolü için [{self.start}, {self.end}] "
                "tarih aralığında veri bulunamadı."
            )
            logger.warning(error_msg)
            raise ValueError(error_msg)

        # İndeks adını standartlaştır
        df.index.name = "Date"

        self.data = df
        logger.info(
            "Toplam %d satır veri başarıyla çekildi (%s).",
            len(df),
            self.ticker,
        )
        return df

    def save_to_csv(self, path: str = "data/stock_data.csv") -> None:
        """Çekilen veriyi CSV dosyasına kaydeder.

        Args:
            path: Kaydedilecek dosya yolu.

        Raises:
            RuntimeError: Henüz veri çekilmemişse (``fetch`` çağrılmadıysa).
        """
        if self.data is None:
            raise RuntimeError(
                "Kaydedilecek veri yok. Önce 'fetch()' metodunu çağırın."
            )
        self.data.to_csv(path)
        logger.info("Veri '%s' dosyasına kaydedildi.", path)

    # ------------------------------------------------------------------
    # Dunder methods
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        """Nesnenin geliştirici dostu string gösterimi."""
        return (
            f"DataFetcher(ticker='{self.ticker}', "
            f"start='{self.start}', end='{self.end}')"
        )

    def __str__(self) -> str:
        """Nesnenin kullanıcı dostu string gösterimi."""
        rows: int = len(self.data) if self.data is not None else 0
        return f"[DataFetcher] {self.ticker} — {rows} satır veri"
