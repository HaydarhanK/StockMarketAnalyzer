# =============================================================================
# StockMarketAnalyzer — main.py
# =============================================================================
"""Uçtan uca hisse senedi zaman serisi analiz akışı (entry-point).

Bu modül, ``DataFetcher``, ``StatsProcessor``, ``ModelBuilder`` ve
``TimeSeriesVisualizer`` sınıflarını bir araya getirerek aşağıdaki
analiz hattını (pipeline) uygular:

1. **Veri Çekme:** yfinance üzerinden OHLCV verisi indirilir.
2. **Teknik Göstergeler:** MA, EMA, Bollinger Bantları hesaplanır.
3. **Durağanlık Testi:** ADF testi uygulanır.
4. **Görselleştirme:** Zaman serisi, Bollinger, ACF/PACF grafikleri
   çizilir.
5. **ARIMA Modelleme:** Belirtilen ``(p, d, q)`` sırasıyla model
   kurulur.
6. **Teşhis:** Ljung-Box testi ve artık grafikleri üretilir.
7. **Tahmin:** Geleceğe yönelik tahmin üretilir.

Komut satırından çalıştırma::

    python -m src.main --ticker AAPL --start 2020-01-01 --end 2024-12-31 --order 1 1 1
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import date
from typing import Tuple

import pandas as pd

from src.data_fetcher import DataFetcher
from src.stats_processor import StatsProcessor
from src.model_builder import ModelBuilder
from src.visualizer import TimeSeriesVisualizer


def configure_logging(level: int = logging.INFO) -> None:
    """Uygulama genelinde loglama yapılandırmasını ayarlar.

    Args:
        level: Loglama seviyesi (varsayılan ``logging.INFO``).
    """
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.StreamHandler(sys.stdout),
        ],
    )


def parse_arguments() -> argparse.Namespace:
    """Komut satırı argümanlarını ayrıştırır.

    Returns:
        Ayrıştırılmış argümanlar.
    """
    parser = argparse.ArgumentParser(
        description=(
            "StockMarketAnalyzer — Hisse Senedi Zaman Serisi Analiz Aracı"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--ticker",
        type=str,
        default="AAPL",
        help="Yahoo Finance hisse senedi sembolü (varsayılan: AAPL)",
    )
    parser.add_argument(
        "--start",
        type=str,
        default="2020-01-01",
        help="Başlangıç tarihi, YYYY-MM-DD (varsayılan: 2020-01-01)",
    )
    parser.add_argument(
        "--end",
        type=str,
        default=str(date.today()),
        help="Bitiş tarihi, YYYY-MM-DD (varsayılan: bugün)",
    )
    parser.add_argument(
        "--order",
        type=int,
        nargs=3,
        default=[1, 1, 1],
        metavar=("p", "d", "q"),
        help="ARIMA (p, d, q) sırası (varsayılan: 1 1 1)",
    )
    parser.add_argument(
        "--ma-window",
        type=int,
        default=20,
        help="Hareketli Ortalama pencere boyutu (varsayılan: 20)",
    )
    parser.add_argument(
        "--ema-span",
        type=int,
        default=20,
        help="EMA aralığı (varsayılan: 20)",
    )
    parser.add_argument(
        "--bb-window",
        type=int,
        default=20,
        help="Bollinger Bantları pencere boyutu (varsayılan: 20)",
    )
    parser.add_argument(
        "--lags",
        type=int,
        default=40,
        help="ACF/PACF gecikme sayısı (varsayılan: 40)",
    )
    parser.add_argument(
        "--forecast-steps",
        type=int,
        default=30,
        help="Tahmin adım sayısı (varsayılan: 30)",
    )
    parser.add_argument(
        "--save-csv",
        action="store_true",
        help="Çekilen veriyi data/ dizinine CSV olarak kaydet",
    )

    return parser.parse_args()


def run_pipeline(
    ticker: str,
    start: str,
    end: str,
    order: Tuple[int, int, int],
    ma_window: int = 20,
    ema_span: int = 20,
    bb_window: int = 20,
    lags: int = 40,
    forecast_steps: int = 30,
    save_csv: bool = False,
) -> None:
    """Tam analiz hattını çalıştırır.

    Args:
        ticker: Hisse senedi sembolü.
        start: Başlangıç tarihi.
        end: Bitiş tarihi.
        order: ARIMA ``(p, d, q)`` parametreleri.
        ma_window: Hareketli Ortalama pencere boyutu.
        ema_span: EMA aralığı.
        bb_window: Bollinger Bantları pencere boyutu.
        lags: ACF/PACF gecikme sayısı.
        forecast_steps: Tahmin adım sayısı.
        save_csv: Veriyi CSV'ye kaydet.
    """
    logger: logging.Logger = logging.getLogger(__name__)

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # AŞAMA 1: Veri Çekme
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    logger.info("=" * 70)
    logger.info("AŞAMA 1: Veri Çekme")
    logger.info("=" * 70)

    fetcher = DataFetcher(ticker=ticker, start=start, end=end)
    df: pd.DataFrame = fetcher.fetch()

    if save_csv:
        fetcher.save_to_csv(path=f"data/{ticker}_data.csv")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # AŞAMA 2: Teknik Göstergeler
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    logger.info("=" * 70)
    logger.info("AŞAMA 2: Teknik Göstergeler Hesaplanıyor")
    logger.info("=" * 70)

    processor = StatsProcessor(df, column="Close")
    processor.compute_moving_average(window=ma_window)
    processor.compute_ema(span=ema_span)
    processor.compute_bollinger_bands(window=bb_window)
    processor.summary()

    # İşlenmiş DataFrame'i güncelle
    df = processor.df

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # AŞAMA 3: Durağanlık Testi (ADF)
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    logger.info("=" * 70)
    logger.info("AŞAMA 3: Durağanlık Testi (ADF)")
    logger.info("=" * 70)

    adf_result = processor.adf_test()

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # AŞAMA 4: Görselleştirme
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    logger.info("=" * 70)
    logger.info("AŞAMA 4: Görselleştirme")
    logger.info("=" * 70)

    viz = TimeSeriesVisualizer(df)
    viz.plot_time_series(
        column="Close",
        title=f"{ticker} — Kapanış Fiyatı ve Teknik Göstergeler",
    )
    viz.plot_bollinger_bands(column="Close")
    viz.plot_acf_pacf(column="Close", lags=lags)

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # AŞAMA 5: ARIMA Modelleme
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    logger.info("=" * 70)
    logger.info("AŞAMA 5: ARIMA%s Modelleme", order)
    logger.info("=" * 70)

    builder = ModelBuilder(df, column="Close", order=order)
    builder.fit()
    builder.summary()
    builder.get_information_criteria()

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # AŞAMA 6: Teşhis (Diagnostics)
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    logger.info("=" * 70)
    logger.info("AŞAMA 6: Artık Teşhisi")
    logger.info("=" * 70)

    builder.ljung_box_test(lags=10)
    builder.plot_diagnostics()
    builder.plot_qq()

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # AŞAMA 7: Tahmin (Forecast)
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    logger.info("=" * 70)
    logger.info("AŞAMA 7: %d Günlük Tahmin", forecast_steps)
    logger.info("=" * 70)

    predictions: pd.Series = builder.forecast(steps=forecast_steps)
    logger.info("Tahmin sonuçları:\n%s", predictions)

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    logger.info("=" * 70)
    logger.info("✅ Analiz tamamlandı: %s", ticker)
    logger.info("=" * 70)


def main() -> None:
    """Uygulama giriş noktası."""
    configure_logging()
    args: argparse.Namespace = parse_arguments()

    order: Tuple[int, int, int] = tuple(args.order)  # type: ignore[assignment]

    run_pipeline(
        ticker=args.ticker,
        start=args.start,
        end=args.end,
        order=order,
        ma_window=args.ma_window,
        ema_span=args.ema_span,
        bb_window=args.bb_window,
        lags=args.lags,
        forecast_steps=args.forecast_steps,
        save_csv=args.save_csv,
    )


if __name__ == "__main__":
    main()
