# =============================================================================
# StockMarketAnalyzer — src package initialiser
# =============================================================================
"""StockMarketAnalyzer: Hisse senedi zaman serisi analiz paketi.

Bu paket, yfinance üzerinden hisse senedi verisi çekme, istatistiksel
analiz (ADF, Bollinger, ACF/PACF), ARIMA modelleme ve sonuç
görselleştirme işlemlerini modüler bir yapıda sunar.
"""

from src.data_fetcher import DataFetcher
from src.stats_processor import StatsProcessor
from src.model_builder import ModelBuilder
from src.visualizer import TimeSeriesVisualizer

__all__: list[str] = [
    "DataFetcher",
    "StatsProcessor",
    "ModelBuilder",
    "TimeSeriesVisualizer",
]

__version__: str = "1.0.0"
__author__: str = "Haydarhan Kirazlı"
