# VolatilityAwareInvestor

## Overview

A comprehensive Python quantitative trading system for analyzing stocks in volatile markets. The system fetches data from Yahoo Finance, calculates technical indicators, detects market regimes, runs backtests, and generates automated investment reports via a REST API with a modern web interface.

## Project Structure

```
src/volatility_aware_investor/  # Main package
  ├── data/                     # Yahoo Finance data provider
  ├── features/                 # Technical indicator calculations
  ├── regime/                   # Market regime detection (KMeans)
  ├── strategies/               # Trading strategies
  ├── backtest/                 # Backtesting engine
  ├── report/                   # Report generator
  ├── api/                      # FastAPI REST endpoints
  ├── ai/                       # Gemini AI integration
  ├── cli/                      # Command-line interface
  └── utils/                    # Configuration and logging

static/                         # Web interface (HTML/CSS/JS)
tests/                          # Unit tests (pytest)
notebooks/                      # Demo Jupyter notebooks
data/                           # Cached CSV data
reports/                        # Generated Markdown reports
charts/                         # Generated PNG charts
```

## Running the Application

### API Server (Default)
```bash
python main.py
```
Access at: http://localhost:5000
API Docs: http://localhost:5000/docs

### CLI Commands
```bash
python main.py --cli analyze AAPL
python main.py --cli backtest PETR4.SA --strategy ensemble
python main.py --cli report AAPL
```

## API Endpoints

| Endpoint | Description |
|----------|-------------|
| GET /analyze?ticker=AAPL&benchmark=^GSPC | Enhanced analysis with custom benchmark comparison |
| GET /backtest?ticker=AAPL&strategy=momentum | Run strategy backtest |
| GET /report?ticker=AAPL | Generate investment report |
| GET /chart/{ticker} | Generate price chart with indicators |
| GET /tickers/info?ticker=AAPL | Get fundamental stock information |
| GET /health | Health check |

## Key Features

- **ETL Pipeline**: Yahoo Finance data with CSV caching
- **Feature Engineering**: Returns, volatilities, ATR, MAs, momentum, RSI, drawdown, beta
- **Advanced Risk Metrics**: VaR (95/99), CVaR, Sharpe Ratio, Sortino Ratio, Alpha
- **Macro Context**: VIX integration for market fear gauge and regime detection
- **Fundamentals**: Market cap, P/L (P/E), P/VP (P/B), ROE, Margem Líquida, EBITDA, Dividend Yield, Beta
- **Custom Benchmark Comparison**: User-selectable benchmark with outperformance tracking
- **Signal Rationale**: Detailed reasoning with support/resistance levels
- **Regime Detection**: KMeans clustering (low-vol, high-vol, trending)
- **Strategies**: Momentum + Vol Targeting, Regime-aware Ensemble
- **Backtesting**: Transaction costs, CAGR, Sharpe, Sortino, Max DD, CVaR
- **Reports**: Markdown with executive summary, metrics, recommendations, charts
- **AI Analysis (Gemini)**: Intelligent investment recommendations with portfolio diversification suggestions

## AI Integration (Google Gemini)

The system integrates with Google Gemini AI to provide:

- **Investment Recommendations**: Clear INVEST/NOT INVEST conclusion with confidence level
- **Portfolio Strategy**: Suggested allocation and investment horizon
- **Key Strengths & Risks**: Analysis of pros and cons based on data
- **Complementary Stocks**: Suggestions for portfolio diversification
- **Stock Comparison**: When benchmarks are provided, AI compares which is better for growth, income, or stability

The AI analysis is automatically included in the `/analyze` endpoint response when the `GEMINI_API_KEY` secret is configured.

## Environment Variables

- `API_HOST`: API server host (default: 0.0.0.0)
- `API_PORT`: API server port (default: 5000)
- `LOG_LEVEL`: Logging level (default: INFO)
- `CACHE_ENABLED`: Enable data caching (default: true)
- `DEFAULT_BENCHMARK`: Benchmark index (default: ^BVSP)
- `GEMINI_API_KEY`: Google Gemini API key for AI analysis (stored in Secrets)

## Testing

```bash
pytest tests/ -v
```

## Dependencies

- FastAPI, uvicorn (API)
- yfinance (data)
- pandas, numpy (data processing)
- scikit-learn, hmmlearn (regime detection)
- matplotlib (charts)
- pytest (testing)
