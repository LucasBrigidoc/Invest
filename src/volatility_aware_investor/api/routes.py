"""
FastAPI REST API routes for VolatilityAwareInvestor.

Endpoints:
- GET /analyze - Analyze a ticker
- GET /backtest - Run backtest for a ticker and strategy
- GET /report - Generate investment report
- GET /health - Health check
"""

from datetime import datetime, timedelta
from typing import Optional, Dict, Any
from pathlib import Path
from fastapi import FastAPI, Query, HTTPException
from fastapi.responses import JSONResponse, FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from ..data.provider import YFinanceProvider
from ..features.calculator import FeatureCalculator
from ..regime.detector import RegimeDetector
from ..strategies.momentum import MomentumVolatilityStrategy
from ..strategies.regime_ensemble import RegimeEnsembleStrategy
from ..backtest.engine import BacktestEngine
from ..report.generator import ReportGenerator
from ..utils.logger import get_logger
from ..utils.config import config

logger = get_logger(__name__)

app = FastAPI(
    title="VolatilityAwareInvestor API",
    description="Quantitative trading analysis and backtesting API",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

data_provider = YFinanceProvider()
feature_calculator = FeatureCalculator()
backtest_engine = BacktestEngine()
report_generator = ReportGenerator()


class AnalysisResponse(BaseModel):
    """Response model for analysis endpoint."""
    ticker: str
    current_price: float
    signal: str
    position_size: float
    stop_loss: Optional[float]
    take_profit: Optional[float]
    regime: str
    volatility: float
    momentum: float
    rsi: float
    features: Dict[str, Any]


class BacktestResponse(BaseModel):
    """Response model for backtest endpoint."""
    ticker: str
    strategy: str
    period: str
    metrics: Dict[str, Any]
    total_trades: int
    final_equity: float


class ReportResponse(BaseModel):
    """Response model for report endpoint."""
    ticker: str
    report_path: str
    chart_path: Optional[str]
    summary: Dict[str, Any]


STATIC_DIR = Path(__file__).parent.parent.parent.parent / "static"


@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve the main application interface."""
    html_file = STATIC_DIR / "index.html"
    if html_file.exists():
        return HTMLResponse(content=html_file.read_text(), status_code=200)
    return HTMLResponse(
        content="""
        <html>
        <body>
        <h1>VolatilityAwareInvestor API</h1>
        <p>API is running. Visit <a href="/docs">/docs</a> for documentation.</p>
        </body>
        </html>
        """,
        status_code=200
    )


@app.get("/api")
async def api_info() -> Dict[str, str]:
    """API info endpoint."""
    return {
        "name": "VolatilityAwareInvestor API",
        "version": "1.0.0",
        "docs": "/docs"
    }


@app.get("/health")
async def health_check() -> Dict[str, str]:
    """Health check endpoint."""
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}


@app.get("/analyze", response_model=AnalysisResponse)
async def analyze_ticker(
    ticker: str = Query(..., description="Stock ticker symbol (e.g., AAPL, PETR4.SA)"),
    start: Optional[str] = Query(None, description="Start date (YYYY-MM-DD)"),
    end: Optional[str] = Query(None, description="End date (YYYY-MM-DD)"),
    strategy: str = Query("momentum", description="Strategy: momentum or ensemble")
) -> AnalysisResponse:
    """
    Analyze a stock ticker and get current trading signal.
    
    Returns current price, trading signal, position recommendation,
    and key technical indicators.
    """
    try:
        if end is None:
            end = datetime.now().strftime("%Y-%m-%d")
        if start is None:
            start = (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d")
        
        logger.info(f"Analyzing {ticker} from {start} to {end}")
        
        df = data_provider.fetch_ohlcv(ticker, start, end)
        
        benchmark_data = None
        try:
            benchmark_data = data_provider.fetch_benchmark(config.default_benchmark, start, end)
            benchmark_returns = benchmark_data["Adj Close"].pct_change() if "Adj Close" in benchmark_data else benchmark_data["Close"].pct_change()
            feature_calculator.benchmark_returns = benchmark_returns
        except Exception as e:
            logger.warning(f"Could not fetch benchmark: {e}")
        
        df = feature_calculator.calculate_all_features(df)
        
        regime_detector = RegimeDetector()
        regime_detector.fit(df)
        current_regime_id, current_regime_name = regime_detector.get_current_regime(df)
        
        if strategy == "ensemble":
            strat = RegimeEnsembleStrategy(regime_detector=regime_detector)
        else:
            strat = MomentumVolatilityStrategy()
        
        price_col = "Adj Close" if "Adj Close" in df.columns else "Close"
        current_price = df[price_col].iloc[-1]
        recommendation = strat.get_recommendation(df, current_price)
        
        last = df.iloc[-1]
        
        return AnalysisResponse(
            ticker=ticker,
            current_price=float(current_price),
            signal=recommendation.signal.name,
            position_size=float(recommendation.position_size),
            stop_loss=float(recommendation.stop_loss) if recommendation.stop_loss else None,
            take_profit=float(recommendation.take_profit) if recommendation.take_profit else None,
            regime=current_regime_name,
            volatility=float(last.get("volatility_20d", 0)),
            momentum=float(last.get("momentum", 0)),
            rsi=float(last.get("rsi", 50)),
            features={
                "sma_50": float(last.get("sma_50", 0)),
                "sma_200": float(last.get("sma_200", 0)),
                "atr": float(last.get("atr", 0)),
                "drawdown": float(last.get("drawdown", 0)),
                "beta": float(last.get("beta", 1)) if not pd.isna(last.get("beta", 1)) else 1.0,
                "volume_ratio": float(last.get("volume_ratio", 1))
            }
        )
        
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Analysis error: {e}")
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


@app.get("/backtest", response_model=BacktestResponse)
async def run_backtest(
    ticker: str = Query(..., description="Stock ticker symbol"),
    strategy: str = Query("momentum", description="Strategy: momentum or ensemble"),
    start: Optional[str] = Query(None, description="Start date (YYYY-MM-DD)"),
    end: Optional[str] = Query(None, description="End date (YYYY-MM-DD)"),
    walk_forward: bool = Query(False, description="Use walk-forward validation")
) -> BacktestResponse:
    """
    Run backtest for a ticker with specified strategy.
    
    Returns performance metrics including CAGR, Sharpe, Sortino,
    Max Drawdown, and trade statistics.
    """
    try:
        if end is None:
            end = datetime.now().strftime("%Y-%m-%d")
        if start is None:
            start = (datetime.now() - timedelta(days=730)).strftime("%Y-%m-%d")
        
        logger.info(f"Running backtest for {ticker} ({strategy}) from {start} to {end}")
        
        df = data_provider.fetch_ohlcv(ticker, start, end)
        df = feature_calculator.calculate_all_features(df)
        
        if strategy == "ensemble":
            strat = RegimeEnsembleStrategy()
        else:
            strat = MomentumVolatilityStrategy()
        
        if walk_forward:
            result = backtest_engine.run_walk_forward(strat, df, ticker)
        else:
            result = backtest_engine.run(strat, df, ticker)
        
        return BacktestResponse(
            ticker=ticker,
            strategy=result.strategy_name,
            period=f"{result.start_date} to {result.end_date}",
            metrics=result.metrics.to_dict(),
            total_trades=len(result.trades),
            final_equity=float(result.equity_curve.iloc[-1])
        )
        
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Backtest error: {e}")
        raise HTTPException(status_code=500, detail=f"Backtest failed: {str(e)}")


@app.get("/report")
async def generate_report(
    ticker: str = Query(..., description="Stock ticker symbol"),
    start: Optional[str] = Query(None, description="Start date (YYYY-MM-DD)"),
    end: Optional[str] = Query(None, description="End date (YYYY-MM-DD)"),
    strategy: str = Query("momentum", description="Strategy: momentum or ensemble"),
    format: str = Query("json", description="Response format: json or file")
) -> Any:
    """
    Generate comprehensive investment report for a ticker.
    
    Returns report summary as JSON or the full Markdown report file.
    """
    try:
        if end is None:
            end = datetime.now().strftime("%Y-%m-%d")
        if start is None:
            start = (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d")
        
        logger.info(f"Generating report for {ticker}")
        
        df = data_provider.fetch_ohlcv(ticker, start, end)
        df = feature_calculator.calculate_all_features(df)
        
        stock_info = data_provider.get_info(ticker)
        
        regime_detector = RegimeDetector()
        regime_detector.fit(df)
        regimes = regime_detector.predict(df)
        regime_stats = regime_detector.get_regime_statistics(df, regimes)
        
        if strategy == "ensemble":
            strat = RegimeEnsembleStrategy(regime_detector=regime_detector)
        else:
            strat = MomentumVolatilityStrategy()
        
        backtest_result = backtest_engine.run(strat, df, ticker)
        
        price_col = "Adj Close" if "Adj Close" in df.columns else "Close"
        current_price = df[price_col].iloc[-1]
        recommendation = strat.get_recommendation(df, current_price)
        
        report_path = report_generator.generate_report(
            ticker=ticker,
            df=df,
            backtest_result=backtest_result,
            recommendation=recommendation,
            stock_info=stock_info,
            regime_stats=regime_stats
        )
        
        if format == "file":
            return FileResponse(
                report_path,
                media_type="text/markdown",
                filename=f"{ticker}_report.md"
            )
        
        return ReportResponse(
            ticker=ticker,
            report_path=report_path,
            chart_path=str(report_generator.charts_dir / f"{ticker}_{datetime.now().strftime('%Y%m%d')}_chart.png"),
            summary={
                "signal": recommendation.signal.name,
                "position_size": recommendation.position_size,
                "cagr": backtest_result.metrics.cagr,
                "sharpe": backtest_result.metrics.sharpe_ratio,
                "max_drawdown": backtest_result.metrics.max_drawdown,
                "current_regime": regime_detector.get_current_regime(df)[1]
            }
        )
        
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Report error: {e}")
        raise HTTPException(status_code=500, detail=f"Report generation failed: {str(e)}")


@app.get("/tickers/info")
async def get_ticker_info(
    ticker: str = Query(..., description="Stock ticker symbol")
) -> Dict[str, Any]:
    """Get fundamental information for a ticker."""
    try:
        info = data_provider.get_info(ticker)
        return info
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


import pandas as pd
