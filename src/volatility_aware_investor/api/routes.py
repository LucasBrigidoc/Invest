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
from ..ai.gemini_service import gemini_service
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


class BenchmarkAnalysis(BaseModel):
    """Complete benchmark analysis data."""
    ticker: str
    name: str
    current_price: float
    total_return: float
    volatility: Optional[float] = None
    momentum: Optional[float] = None
    rsi: Optional[float] = None
    sharpe_ratio: Optional[float] = None
    sortino_ratio: Optional[float] = None
    max_drawdown: Optional[float] = None
    var_95: Optional[float] = None
    beta: Optional[float] = None
    sector: Optional[str] = None
    pe_ratio: Optional[float] = None
    pb_ratio: Optional[float] = None
    roe: Optional[float] = None
    profit_margin: Optional[float] = None
    ebitda: Optional[float] = None
    dividend_yield: Optional[float] = None
    market_cap: Optional[float] = None
    correlation_with_ticker: float
    outperformance: float
    period_returns: Dict[str, float] = {}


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


class Officer(BaseModel):
    """Company executive."""
    name: str
    title: str
    age: Optional[int] = None
    totalPay: Optional[float] = None


class CompanyProfile(BaseModel):
    """Company profile information."""
    name: str
    description: Optional[str] = None
    sector: Optional[str] = None
    industry: Optional[str] = None
    country: Optional[str] = None
    city: Optional[str] = None
    state: Optional[str] = None
    address: Optional[str] = None
    website: Optional[str] = None
    phone: Optional[str] = None
    employees: Optional[int] = None
    officers: List[Officer] = []


class RecommendationSummary(BaseModel):
    """Analyst recommendation summary."""
    strongBuy: int = 0
    buy: int = 0
    hold: int = 0
    sell: int = 0
    strongSell: int = 0


class RecentAction(BaseModel):
    """Recent upgrade/downgrade action."""
    date: str
    firm: str
    toGrade: str
    fromGrade: Optional[str] = None
    action: Optional[str] = None


class AnalystRecommendations(BaseModel):
    """Analyst recommendations data."""
    summary: Optional[RecommendationSummary] = None
    recentActions: List[RecentAction] = []


class PriceTargets(BaseModel):
    """Analyst price targets."""
    current: Optional[float] = None
    low: Optional[float] = None
    high: Optional[float] = None
    mean: Optional[float] = None
    median: Optional[float] = None


class EarningsDate(BaseModel):
    """Individual earnings date entry."""
    date: str
    epsEstimate: Optional[float] = None
    epsActual: Optional[float] = None
    surprise: Optional[float] = None


class EarningsCalendar(BaseModel):
    """Earnings calendar data."""
    earningsDate: Optional[str] = None
    dividendDate: Optional[str] = None
    exDividendDate: Optional[str] = None


class EarningsData(BaseModel):
    """Earnings information."""
    upcomingDates: List[EarningsDate] = []
    calendar: Optional[EarningsCalendar] = None


class NewsArticle(BaseModel):
    """Financial news article."""
    title: str
    publisher: Optional[str] = None
    link: Optional[str] = None
    publishedAt: Optional[int] = None
    type: Optional[str] = None


class AIComplementaryStock(BaseModel):
    """AI-recommended complementary stock."""
    ticker: str
    name: str
    sector: str
    correlation_benefit: str
    reason: str


class AIInvestmentRecommendation(BaseModel):
    """AI-generated investment recommendation."""
    should_invest: bool
    confidence: str
    reasoning: str
    key_strengths: List[str]
    key_risks: List[str]
    investment_horizon: str
    suggested_allocation: str


class AIAnalysis(BaseModel):
    """Complete AI analysis for a stock."""
    recommendation: Optional[AIInvestmentRecommendation] = None
    complementary_stocks: List[AIComplementaryStock] = []
    portfolio_strategy: Optional[str] = None
    market_outlook: Optional[str] = None
    summary: Optional[str] = None
    available: bool = False


class AIComparisonScenario(BaseModel):
    """AI comparison scenario analysis."""
    scenario: str
    best_stock: str
    reason: str


class AIComparisonResult(BaseModel):
    """AI comparison result for multiple stocks."""
    best_overall: Optional[str] = None
    best_for_growth: Optional[str] = None
    best_for_income: Optional[str] = None
    best_for_stability: Optional[str] = None
    detailed_comparison: Optional[str] = None
    scenario_analysis: List[AIComparisonScenario] = []
    final_verdict: Optional[str] = None
    available: bool = False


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
    benchmarks_analysis: List[BenchmarkAnalysis] = []
    signal_rationale: SignalRationale
    company_profile: Optional[CompanyProfile] = None
    analyst_recommendations: Optional[AnalystRecommendations] = None
    price_targets: Optional[PriceTargets] = None
    earnings_data: Optional[EarningsData] = None
    news: List[NewsArticle] = []
    ai_analysis: Optional[AIAnalysis] = None
    ai_comparison: Optional[AIComparisonResult] = None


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


def analyze_single_benchmark(bench_ticker: str, main_df: pd.DataFrame, start: str, end: str) -> Optional[BenchmarkAnalysis]:
    """Analyze a single benchmark with complete metrics."""
    try:
        bench_df = data_provider.fetch_ohlcv(bench_ticker, start, end)
        if bench_df.empty:
            return None
        
        bench_df = feature_calculator.calculate_all_features(bench_df)
        bench_info = data_provider.get_info(bench_ticker)
        
        price_col = "Adj Close" if "Adj Close" in bench_df.columns else "Close"
        bench_price = float(bench_df[price_col].iloc[-1])
        bench_last = bench_df.iloc[-1]
        
        main_price_col = "Adj Close" if "Adj Close" in main_df.columns else "Close"
        main_returns = main_df[main_price_col].pct_change().dropna()
        bench_returns = bench_df[price_col].pct_change().dropna()
        
        def normalize_index(series):
            """Normalize index to timezone-naive DatetimeIndex."""
            idx = series.index
            if isinstance(idx, pd.DatetimeIndex):
                if idx.tz is not None:
                    return series.set_axis(idx.tz_convert(None))
            return series
        
        main_returns = normalize_index(main_returns)
        bench_returns = normalize_index(bench_returns)
        
        common_index = main_returns.index.intersection(bench_returns.index)
        if len(common_index) > 10:
            correlation = float(main_returns.loc[common_index].corr(bench_returns.loc[common_index]))
        else:
            logger.debug(f"Insufficient common dates for correlation ({len(common_index)} < 10)")
            correlation = 0.0
        
        total_return_main = (main_df[main_price_col].iloc[-1] / main_df[main_price_col].iloc[0] - 1)
        total_return_bench = (bench_df[price_col].iloc[-1] / bench_df[price_col].iloc[0] - 1)
        outperformance = total_return_main - total_return_bench
        
        period_returns = {}
        for days, label in [(5, "1w"), (21, "1m"), (63, "3m"), (126, "6m"), (252, "1y")]:
            if len(bench_df) > days:
                period_ret = (bench_df[price_col].iloc[-1] / bench_df[price_col].iloc[-days] - 1)
                period_returns[label] = safe_float(period_ret, 0)
        
        max_drawdown = None
        if "drawdown" in bench_df.columns:
            max_drawdown = safe_float(bench_df["drawdown"].min(), None)
        
        return BenchmarkAnalysis(
            ticker=bench_ticker,
            name=bench_info.get("shortName", bench_info.get("longName", bench_ticker)),
            current_price=bench_price,
            total_return=safe_float(total_return_bench, 0),
            volatility=safe_float(bench_last.get("volatility_20d"), None),
            momentum=safe_float(bench_last.get("momentum"), None),
            rsi=safe_float(bench_last.get("rsi"), None),
            sharpe_ratio=safe_float(bench_last.get("sharpe_ratio"), None),
            sortino_ratio=safe_float(bench_last.get("sortino_ratio"), None),
            max_drawdown=max_drawdown,
            var_95=safe_float(bench_last.get("var_95"), None),
            beta=safe_float(bench_info.get("beta"), None),
            sector=bench_info.get("sector"),
            pe_ratio=safe_float(bench_info.get("trailingPE"), None),
            pb_ratio=safe_float(bench_info.get("priceToBook"), None),
            roe=safe_float(bench_info.get("returnOnEquity"), None),
            profit_margin=safe_float(bench_info.get("profitMargins"), None),
            ebitda=safe_float(bench_info.get("ebitda"), None),
            dividend_yield=safe_float(bench_info.get("dividendYield"), None),
            market_cap=safe_float(bench_info.get("marketCap"), None),
            correlation_with_ticker=safe_float(correlation, 0),
            outperformance=safe_float(outperformance, 0),
            period_returns=period_returns
        )
    except Exception as e:
        logger.warning(f"Could not analyze benchmark {bench_ticker}: {e}")
        return None


@app.get("/analyze", response_model=AnalysisResponse)
async def analyze_ticker(
    ticker: str = Query(..., description="Stock ticker symbol (e.g., AAPL, PETR4.SA)"),
    start: Optional[str] = Query(None, description="Start date (YYYY-MM-DD)"),
    end: Optional[str] = Query(None, description="End date (YYYY-MM-DD)"),
    strategy: str = Query("momentum", description="Strategy: momentum or ensemble"),
    benchmark: Optional[str] = Query(None, description="Benchmarks for comparison, comma-separated (e.g., ^GSPC,^BVSP,AAPL)")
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
        
        benchmark_tickers = []
        if benchmark:
            benchmark_tickers = [b.strip() for b in benchmark.split(",") if b.strip()]
        
        primary_benchmark = benchmark_tickers[0] if benchmark_tickers else config.default_benchmark
        benchmark_data = None
        benchmark_returns = None
        try:
            benchmark_data = data_provider.fetch_benchmark(primary_benchmark, start, end)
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
        
        company_profile_data = data_provider.get_company_profile(ticker)
        recommendations_data = data_provider.get_analyst_recommendations(ticker)
        price_targets_data = data_provider.get_price_targets(ticker)
        earnings_data_raw = data_provider.get_earnings_data(ticker)
        news_data = data_provider.get_news(ticker)
        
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
                    benchmark_ticker=primary_benchmark,
                    total_return_ticker=safe_float(comparison_result["total_return"]["ticker"], 0),
                    total_return_benchmark=safe_float(comparison_result["total_return"]["benchmark"], 0),
                    outperformance=safe_float(comparison_result["total_return"]["outperformance"], 0),
                    correlation=safe_float(comparison_result["correlation"], 0),
                    period_returns=sanitized_period_returns
                )
        
        benchmarks_analysis_list = []
        for bench_ticker in benchmark_tickers:
            bench_analysis = analyze_single_benchmark(bench_ticker, df, start, end)
            if bench_analysis:
                benchmarks_analysis_list.append(bench_analysis)
        
        response = AnalysisResponse(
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
            benchmarks_analysis=benchmarks_analysis_list,
            signal_rationale=SignalRationale(
                reasons=rationale["reasons"],
                score=int(rationale["score"]),
                support_1=safe_float(rationale["support_1"], 0),
                resistance_1=safe_float(rationale["resistance_1"], 0),
                support_2=safe_float(rationale["support_2"], 0),
                resistance_2=safe_float(rationale["resistance_2"], 0),
                distance_to_52w_high=safe_float(rationale["distance_to_52w_high"], 0),
                distance_to_52w_low=safe_float(rationale["distance_to_52w_low"], 0)
            ),
            company_profile=CompanyProfile(
                name=company_profile_data.get("name", ticker),
                description=company_profile_data.get("description"),
                sector=company_profile_data.get("sector"),
                industry=company_profile_data.get("industry"),
                country=company_profile_data.get("country"),
                city=company_profile_data.get("city"),
                state=company_profile_data.get("state"),
                address=company_profile_data.get("address"),
                website=company_profile_data.get("website"),
                phone=company_profile_data.get("phone"),
                employees=company_profile_data.get("employees"),
                officers=[Officer(**o) for o in company_profile_data.get("officers", [])]
            ),
            analyst_recommendations=AnalystRecommendations(
                summary=RecommendationSummary(**recommendations_data.get("summary", {})) if recommendations_data.get("summary") else None,
                recentActions=[RecentAction(**a) for a in recommendations_data.get("recentActions", [])]
            ),
            price_targets=PriceTargets(
                current=safe_float(price_targets_data.get("current"), None),
                low=safe_float(price_targets_data.get("low"), None),
                high=safe_float(price_targets_data.get("high"), None),
                mean=safe_float(price_targets_data.get("mean"), None),
                median=safe_float(price_targets_data.get("median"), None)
            ),
            earnings_data=EarningsData(
                upcomingDates=[EarningsDate(**e) for e in earnings_data_raw.get("upcomingDates", [])],
                calendar=EarningsCalendar(**earnings_data_raw.get("calendar", {})) if earnings_data_raw.get("calendar") else None
            ),
            news=[NewsArticle(**n) for n in news_data]
        )
        
        ai_analysis_data = None
        ai_comparison_data = None
        
        if gemini_service.is_available():
            analysis_dict = {
                "ticker": ticker,
                "current_price": float(current_price),
                "signal": recommendation.signal.name,
                "position_size": float(recommendation.position_size),
                "stop_loss": float(recommendation.stop_loss) if recommendation.stop_loss else None,
                "take_profit": float(recommendation.take_profit) if recommendation.take_profit else None,
                "regime": current_regime_name,
                "volatility": safe_float(last.get("volatility_20d", 0)),
                "momentum": safe_float(last.get("momentum", 0)),
                "rsi": safe_float(last.get("rsi", 50), 50),
                "risk_metrics": {
                    "var_95": safe_float(last.get("var_95"), None),
                    "sharpe_ratio": safe_float(last.get("sharpe_ratio"), None),
                    "sortino_ratio": safe_float(last.get("sortino_ratio"), None),
                    "alpha": safe_float(last.get("alpha"), None)
                },
                "fundamentals": {
                    "market_cap": safe_float(stock_info.get("marketCap"), None),
                    "pe_ratio": safe_float(stock_info.get("trailingPE"), None),
                    "pb_ratio": safe_float(stock_info.get("priceToBook"), None),
                    "dividend_yield": safe_float(stock_info.get("dividendYield"), None),
                    "sector": stock_info.get("sector"),
                    "industry": stock_info.get("industry"),
                    "beta": safe_float(stock_info.get("beta"), None),
                    "profit_margin": safe_float(stock_info.get("profitMargins"), None),
                    "roe": safe_float(stock_info.get("returnOnEquity"), None)
                },
                "macro_context": {
                    "vix_current": safe_float(vix_data.get("current"), None),
                    "vix_avg_20d": safe_float(vix_data.get("avg_20d"), None),
                    "vix_regime": vix_data.get("regime", "unknown"),
                    "market_regime": current_regime_name
                },
                "signal_rationale": rationale,
                "company_profile": company_profile_data,
                "analyst_recommendations": recommendations_data,
                "price_targets": price_targets_data
            }
            
            try:
                ai_result = await gemini_service.analyze_single_stock(analysis_dict)
                if ai_result:
                    complementary = []
                    for cs in ai_result.get("complementary_stocks", []):
                        complementary.append(AIComplementaryStock(
                            ticker=cs.get("ticker", ""),
                            name=cs.get("name", ""),
                            sector=cs.get("sector", ""),
                            correlation_benefit=cs.get("correlation_benefit", ""),
                            reason=cs.get("reason", "")
                        ))
                    
                    ai_analysis_data = AIAnalysis(
                        recommendation=AIInvestmentRecommendation(
                            should_invest=ai_result.get("should_invest", False),
                            confidence=ai_result.get("confidence", "BAIXA"),
                            reasoning=ai_result.get("reasoning", ""),
                            key_strengths=ai_result.get("key_strengths", []),
                            key_risks=ai_result.get("key_risks", []),
                            investment_horizon=ai_result.get("investment_horizon", ""),
                            suggested_allocation=ai_result.get("suggested_allocation", "")
                        ),
                        complementary_stocks=complementary,
                        portfolio_strategy=ai_result.get("portfolio_strategy"),
                        market_outlook=ai_result.get("market_outlook"),
                        summary=ai_result.get("summary"),
                        available=True
                    )
            except Exception as e:
                logger.warning(f"AI analysis failed: {e}")
                ai_analysis_data = AIAnalysis(available=False)
            
            if benchmark_tickers and len(benchmarks_analysis_list) > 0:
                try:
                    stocks_for_comparison = [analysis_dict]
                    for bench in benchmarks_analysis_list:
                        bench_dict = {
                            "ticker": bench.ticker,
                            "current_price": bench.current_price,
                            "signal": "N/A",
                            "position_size": 0,
                            "volatility": bench.volatility or 0,
                            "momentum": bench.momentum or 0,
                            "rsi": bench.rsi or 50,
                            "risk_metrics": {
                                "sharpe_ratio": bench.sharpe_ratio,
                                "sortino_ratio": bench.sortino_ratio,
                                "var_95": bench.var_95
                            },
                            "fundamentals": {
                                "market_cap": bench.market_cap,
                                "pe_ratio": bench.pe_ratio,
                                "pb_ratio": bench.pb_ratio,
                                "dividend_yield": bench.dividend_yield,
                                "sector": bench.sector,
                                "profit_margin": bench.profit_margin,
                                "roe": bench.roe,
                                "beta": bench.beta
                            }
                        }
                        stocks_for_comparison.append(bench_dict)
                    
                    comparison_result = await gemini_service.compare_stocks(stocks_for_comparison)
                    if comparison_result:
                        scenarios = []
                        for s in comparison_result.get("scenario_analysis", []):
                            scenarios.append(AIComparisonScenario(
                                scenario=s.get("scenario", ""),
                                best_stock=s.get("best_stock", ""),
                                reason=s.get("reason", "")
                            ))
                        
                        ai_comparison_data = AIComparisonResult(
                            best_overall=comparison_result.get("best_overall"),
                            best_for_growth=comparison_result.get("best_for_growth"),
                            best_for_income=comparison_result.get("best_for_income"),
                            best_for_stability=comparison_result.get("best_for_stability"),
                            detailed_comparison=comparison_result.get("detailed_comparison"),
                            scenario_analysis=scenarios,
                            final_verdict=comparison_result.get("final_verdict"),
                            available=True
                        )
                except Exception as e:
                    logger.warning(f"AI comparison failed: {e}")
        
        response.ai_analysis = ai_analysis_data
        response.ai_comparison = ai_comparison_data
        
        return response
        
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
