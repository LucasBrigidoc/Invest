"""
FastAPI REST API routes for VolatilityAwareInvestor.

Endpoints:
- GET /analyze - Analyze a ticker with enhanced metrics
- GET /backtest - Run backtest for a ticker and strategy
- GET /report - Generate investment report
- GET /health - Health check
"""

from datetime import datetime, timedelta
from typing import Optional, Dict, Any, List
from pathlib import Path
from fastapi import FastAPI, Query, HTTPException
from fastapi.responses import JSONResponse, FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
import pandas as pd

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
    version="2.0.0"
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


class RiskMetrics(BaseModel):
    """Advanced risk metrics."""
    var_95: Optional[float] = None
    var_99: Optional[float] = None
    cvar_95: Optional[float] = None
    sharpe_ratio: Optional[float] = None
    sortino_ratio: Optional[float] = None
    alpha: Optional[float] = None


class MacroContext(BaseModel):
    """Macro market context."""
    vix_current: Optional[float] = None
    vix_avg_20d: Optional[float] = None
    vix_regime: str = "unknown"
    market_regime: str = "unknown"


class Fundamentals(BaseModel):
    """Fundamental data."""
    market_cap: Optional[float] = None
    pe_ratio: Optional[float] = None
    forward_pe: Optional[float] = None
    pb_ratio: Optional[float] = None
    dividend_yield: Optional[float] = None
    sector: Optional[str] = None
    industry: Optional[str] = None
    beta: Optional[float] = None
    profit_margin: Optional[float] = None
    revenue_growth: Optional[float] = None
    roe: Optional[float] = None
    ebitda: Optional[float] = None


class ComparisonData(BaseModel):
    """Benchmark comparison data."""
    benchmark_ticker: str
    total_return_ticker: float
    total_return_benchmark: float
    outperformance: float
    correlation: float
    period_returns: Dict[str, Any]


class SignalRationale(BaseModel):
    """Signal explanation."""
    reasons: List[str]
    score: int
    support_1: float
    resistance_1: float
    support_2: float
    resistance_2: float
    distance_to_52w_high: float
    distance_to_52w_low: float


class AnalysisResponse(BaseModel):
    """Enhanced response model for analysis endpoint."""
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
    risk_metrics: RiskMetrics
    macro_context: MacroContext
    fundamentals: Fundamentals
    comparison: Optional[ComparisonData] = None
    signal_rationale: SignalRationale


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


def safe_float(value, default=0.0):
    """Safely convert value to float, handling NaN and infinity."""
    if value is None:
        return default
    try:
        result = float(value)
        if np.isnan(result) or np.isinf(result):
            return default
        return result
    except (TypeError, ValueError):
        return default


@app.get("/analyze", response_model=AnalysisResponse)
async def analyze_ticker(
    ticker: str = Query(..., description="Stock ticker symbol (e.g., AAPL, PETR4.SA)"),
    start: Optional[str] = Query(None, description="Start date (YYYY-MM-DD)"),
    end: Optional[str] = Query(None, description="End date (YYYY-MM-DD)"),
    strategy: str = Query("momentum", description="Strategy: momentum or ensemble"),
    benchmark: Optional[str] = Query(None, description="Benchmark for comparison (e.g., ^GSPC, ^BVSP, AAPL)")
) -> AnalysisResponse:
    """
    Analyze a stock ticker with enhanced metrics.
    
    Returns current price, trading signal, position recommendation,
    technical indicators, risk metrics, fundamentals, and benchmark comparison.
    """
    try:
        if end is None:
            end = datetime.now().strftime("%Y-%m-%d")
        if start is None:
            start = (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d")
        
        logger.info(f"Analyzing {ticker} from {start} to {end}")
        
        df = data_provider.fetch_ohlcv(ticker, start, end)
        
        benchmark_ticker = benchmark or config.default_benchmark
        benchmark_data = None
        benchmark_returns = None
        try:
            benchmark_data = data_provider.fetch_benchmark(benchmark_ticker, start, end)
            benchmark_returns = benchmark_data["Adj Close"].pct_change() if "Adj Close" in benchmark_data else benchmark_data["Close"].pct_change()
            feature_calculator.benchmark_returns = benchmark_returns
        except Exception as e:
            logger.warning(f"Could not fetch benchmark: {e}")
        
        df = feature_calculator.calculate_all_features(df, benchmark_returns)
        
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
        
        rationale = feature_calculator.get_signal_rationale(df, recommendation.signal.name)
        
        vix_data = data_provider.fetch_vix(start, end)
        
        stock_info = data_provider.get_info(ticker)
        
        comparison_data = None
        if benchmark_data is not None:
            comparison_result = data_provider.compare_with_benchmark(df, benchmark_data)
            if "error" not in comparison_result:
                sanitized_period_returns = {}
                for period, vals in comparison_result.get("period_returns", {}).items():
                    sanitized_period_returns[period] = {
                        "ticker": safe_float(vals.get("ticker", 0)),
                        "benchmark": safe_float(vals.get("benchmark", 0)),
                        "outperformance": safe_float(vals.get("outperformance", 0))
                    }
                comparison_data = ComparisonData(
                    benchmark_ticker=benchmark_ticker,
                    total_return_ticker=safe_float(comparison_result["total_return"]["ticker"], 0),
                    total_return_benchmark=safe_float(comparison_result["total_return"]["benchmark"], 0),
                    outperformance=safe_float(comparison_result["total_return"]["outperformance"], 0),
                    correlation=safe_float(comparison_result["correlation"], 0),
                    period_returns=sanitized_period_returns
                )
        
        return AnalysisResponse(
            ticker=ticker,
            current_price=float(current_price),
            signal=recommendation.signal.name,
            position_size=float(recommendation.position_size),
            stop_loss=float(recommendation.stop_loss) if recommendation.stop_loss else None,
            take_profit=float(recommendation.take_profit) if recommendation.take_profit else None,
            regime=current_regime_name,
            volatility=safe_float(last.get("volatility_20d", 0)),
            momentum=safe_float(last.get("momentum", 0)),
            rsi=safe_float(last.get("rsi", 50), 50),
            features={
                "sma_50": safe_float(last.get("sma_50", 0)),
                "sma_200": safe_float(last.get("sma_200", 0)),
                "atr": safe_float(last.get("atr", 0)),
                "drawdown": safe_float(last.get("drawdown", 0)),
                "beta": safe_float(last.get("beta", 1), 1.0),
                "volume_ratio": safe_float(last.get("volume_ratio", 1), 1.0),
                "bb_upper": safe_float(last.get("bb_upper", 0)),
                "bb_lower": safe_float(last.get("bb_lower", 0)),
                "bb_position": safe_float(last.get("bb_position", 0.5), 0.5),
                "ma_cross": int(last.get("ma_cross", 0)) if not pd.isna(last.get("ma_cross", 0)) else 0,
                "volatility_60d": safe_float(last.get("volatility_60d", 0)),
                "volatility_120d": safe_float(last.get("volatility_120d", 0))
            },
            risk_metrics=RiskMetrics(
                var_95=safe_float(last.get("var_95"), None),
                var_99=safe_float(last.get("var_99"), None),
                cvar_95=safe_float(last.get("cvar_95"), None),
                sharpe_ratio=safe_float(last.get("sharpe_ratio"), None),
                sortino_ratio=safe_float(last.get("sortino_ratio"), None),
                alpha=safe_float(last.get("alpha"), None)
            ),
            macro_context=MacroContext(
                vix_current=safe_float(vix_data.get("current"), None),
                vix_avg_20d=safe_float(vix_data.get("avg_20d"), None),
                vix_regime=vix_data.get("regime", "unknown"),
                market_regime=current_regime_name
            ),
            fundamentals=Fundamentals(
                market_cap=safe_float(stock_info.get("marketCap"), None),
                pe_ratio=safe_float(stock_info.get("trailingPE"), None),
                forward_pe=safe_float(stock_info.get("forwardPE"), None),
                pb_ratio=safe_float(stock_info.get("priceToBook"), None),
                dividend_yield=safe_float(stock_info.get("dividendYield"), None),
                sector=stock_info.get("sector"),
                industry=stock_info.get("industry"),
                beta=safe_float(stock_info.get("beta"), None),
                profit_margin=safe_float(stock_info.get("profitMargins"), None),
                revenue_growth=safe_float(stock_info.get("revenueGrowth"), None),
                roe=safe_float(stock_info.get("returnOnEquity"), None),
                ebitda=safe_float(stock_info.get("ebitda"), None)
            ),
            comparison=comparison_data,
            signal_rationale=SignalRationale(
                reasons=rationale["reasons"],
                score=int(rationale["score"]),
                support_1=safe_float(rationale["support_1"], 0),
                resistance_1=safe_float(rationale["resistance_1"], 0),
                support_2=safe_float(rationale["support_2"], 0),
                resistance_2=safe_float(rationale["resistance_2"], 0),
                distance_to_52w_high=safe_float(rationale["distance_to_52w_high"], 0),
                distance_to_52w_low=safe_float(rationale["distance_to_52w_low"], 0)
            )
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


@app.get("/chart/{ticker}")
async def get_ticker_chart(
    ticker: str,
    start: Optional[str] = Query(None, description="Start date (YYYY-MM-DD)"),
    end: Optional[str] = Query(None, description="End date (YYYY-MM-DD)")
):
    """Generate and return a price chart for a ticker."""
    try:
        if end is None:
            end = datetime.now().strftime("%Y-%m-%d")
        if start is None:
            start = (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d")
        
        df = data_provider.fetch_ohlcv(ticker, start, end)
        df = feature_calculator.calculate_all_features(df, include_advanced=False)
        
        chart_path = report_generator._generate_chart(ticker, df, None)
        
        if chart_path and Path(chart_path).exists():
            return FileResponse(
                chart_path,
                media_type="image/png",
                filename=f"{ticker}_chart.png"
            )
        else:
            raise HTTPException(status_code=500, detail="Failed to generate chart")
            
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Chart error: {e}")
        raise HTTPException(status_code=500, detail=f"Chart generation failed: {str(e)}")
