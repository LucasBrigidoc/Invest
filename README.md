# VolatilityAwareInvestor

A comprehensive Python quantitative trading system that analyzes stocks in volatile markets, generates trading signals, runs backtests, and produces automated investment reports.

## Features

- **ETL Pipeline**: Fetches OHLCV data from Yahoo Finance with automatic split/dividend adjustments and local CSV caching
- **Feature Engineering**: Calculates returns, volatilities (20/60/120d), ATR(14), moving averages (50/200), momentum(21), drawdown, beta, and volume metrics
- **Regime Detection**: Uses KMeans clustering to classify market conditions (low-vol, high-vol, trending)
- **Trading Strategies**:
  - Momentum + Volatility Targeting: Long/short signals with volatility-based position sizing
  - Regime-Aware Ensemble: Switches strategies based on detected market regime
- **Backtesting Engine**: Simulates with transaction costs, calculates CAGR, Sharpe, Sortino, Max Drawdown, Calmar, Hit Rate, CVaR 95%
- **Automated Reports**: Generates Markdown reports with analysis, recommendations, and charts
- **REST API**: FastAPI endpoints for analysis, backtesting, and report generation
- **CLI Interface**: Command-line tools for quick analysis

## Project Structure

```
VolatilityAwareInvestor/
├── src/
│   └── volatility_aware_investor/
│       ├── data/           # Data providers (Yahoo Finance)
│       ├── features/       # Feature engineering
│       ├── regime/         # Regime detection (KMeans/HMM)
│       ├── strategies/     # Trading strategies
│       ├── backtest/       # Backtesting engine
│       ├── report/         # Report generation
│       ├── api/            # FastAPI REST API
│       ├── cli/            # Command-line interface
│       └── utils/          # Configuration and logging
├── tests/                  # Unit tests
├── notebooks/              # Demo notebooks
├── data/                   # Cached data (CSV)
├── reports/                # Generated reports
├── charts/                 # Generated charts
├── main.py                 # Main entry point
├── api.py                  # API-only entry point
└── README.md
```

## Installation

### On Replit

The project is ready to run on Replit. Simply click the Run button or use the API endpoints.

### Local Installation

```bash
# Clone the repository
git clone <repository-url>
cd VolatilityAwareInvestor

# Install dependencies
pip install -r pyproject.toml
# or using uv
uv pip install -e .
```

## Usage

### API Server

Start the API server:

```bash
python main.py
```

The API will be available at `http://localhost:5000`. Access the interactive docs at `/docs`.

### API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/analyze` | GET | Analyze a ticker and get trading signal |
| `/backtest` | GET | Run strategy backtest |
| `/report` | GET | Generate investment report |
| `/health` | GET | Health check |

#### Examples

```bash
# Analyze a stock
curl "http://localhost:5000/analyze?ticker=AAPL"

# Run backtest
curl "http://localhost:5000/backtest?ticker=AAPL&strategy=momentum"

# Generate report
curl "http://localhost:5000/report?ticker=AAPL"
```

### CLI Commands

```bash
# Analyze a stock
python main.py --cli analyze AAPL

# Run backtest
python main.py --cli backtest AAPL --strategy momentum

# Generate report
python main.py --cli report PETR4.SA --strategy ensemble
```

### Python API

```python
from volatility_aware_investor.data import YFinanceProvider
from volatility_aware_investor.features import FeatureCalculator
from volatility_aware_investor.strategies import MomentumVolatilityStrategy
from volatility_aware_investor.backtest import BacktestEngine

# Fetch data
provider = YFinanceProvider()
df = provider.fetch_ohlcv("AAPL", "2022-01-01", "2024-01-01")

# Calculate features
calculator = FeatureCalculator()
df = calculator.calculate_all_features(df)

# Run backtest
strategy = MomentumVolatilityStrategy()
engine = BacktestEngine()
result = engine.run(strategy, df, "AAPL")

print(f"CAGR: {result.metrics.cagr:.2%}")
print(f"Sharpe: {result.metrics.sharpe_ratio:.2f}")
```

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `DATA_DIR` | `data` | Directory for cached data |
| `REPORTS_DIR` | `reports` | Directory for generated reports |
| `CHARTS_DIR` | `charts` | Directory for generated charts |
| `CACHE_ENABLED` | `true` | Enable/disable data caching |
| `CACHE_EXPIRY_HOURS` | `24` | Cache expiration time |
| `DEFAULT_BENCHMARK` | `^BVSP` | Default benchmark index |
| `DEFAULT_COMMISSION` | `0.001` | Default commission (0.1%) |
| `DEFAULT_SLIPPAGE` | `0.0005` | Default slippage (0.05%) |
| `VOLATILITY_TARGET` | `0.15` | Target annualized volatility |
| `API_HOST` | `0.0.0.0` | API server host |
| `API_PORT` | `5000` | API server port |
| `LOG_LEVEL` | `INFO` | Logging level |

## Testing

Run the test suite:

```bash
pytest tests/ -v
```

Run specific test modules:

```bash
pytest tests/test_features.py -v
pytest tests/test_backtest.py -v
```

## Strategies

### Momentum + Volatility Targeting

- **Signal Generation**: Long when momentum > threshold AND RSI < 70; Short when momentum < -threshold AND RSI > 30
- **Position Sizing**: Adjusts based on volatility targeting (target_vol / realized_vol)
- **Trend Filter**: Uses 50/200 MA cross to filter signals

### Regime-Aware Ensemble

- **Low Volatility Regime**: Uses mean reversion strategy
- **High Volatility Regime**: Reduces exposure (risk-off)
- **Trending Regime**: Uses momentum strategy

## Metrics

The backtester calculates comprehensive performance metrics:

- **Return Metrics**: Total Return, CAGR
- **Risk-Adjusted**: Sharpe Ratio, Sortino Ratio, Calmar Ratio
- **Risk Metrics**: Volatility, Max Drawdown, VaR, CVaR
- **Trade Statistics**: Hit Rate, Profit Factor, Win/Loss Ratio, Turnover

## Limitations

1. **Data Source**: Relies on Yahoo Finance which may have data quality issues
2. **No Real-Time**: Designed for end-of-day analysis, not real-time trading
3. **Backtesting Bias**: Historical results don't guarantee future performance
4. **Single Asset**: Currently analyzes one asset at a time
5. **No Portfolio Optimization**: Does not handle multi-asset portfolio optimization

## Future Improvements

- [ ] Add real-time data streaming
- [ ] Implement portfolio optimization
- [ ] Add machine learning models (LSTM, Random Forest)
- [ ] Create interactive dashboard
- [ ] Add Monte Carlo simulation
- [ ] Implement walk-forward optimization
- [ ] Add more data providers (Alpha Vantage, Polygon)

## Disclaimer

This software is for educational and informational purposes only. It is NOT financial advice. Past performance does not guarantee future results. Always consult with a qualified financial advisor before making investment decisions.

## License

MIT License

---

*Built with Python, FastAPI, yfinance, scikit-learn, and pandas*
