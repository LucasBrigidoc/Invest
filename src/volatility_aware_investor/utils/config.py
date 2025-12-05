"""
Configuration management for VolatilityAwareInvestor.
"""

import os
from dataclasses import dataclass, field
from typing import Optional
from dotenv import load_dotenv

load_dotenv()


@dataclass
class Config:
    """Application configuration loaded from environment variables."""
    
    data_dir: str = field(default_factory=lambda: os.getenv("DATA_DIR", "data"))
    reports_dir: str = field(default_factory=lambda: os.getenv("REPORTS_DIR", "reports"))
    charts_dir: str = field(default_factory=lambda: os.getenv("CHARTS_DIR", "charts"))
    cache_enabled: bool = field(default_factory=lambda: os.getenv("CACHE_ENABLED", "true").lower() == "true")
    cache_expiry_hours: int = field(default_factory=lambda: int(os.getenv("CACHE_EXPIRY_HOURS", "24")))
    
    default_benchmark: str = field(default_factory=lambda: os.getenv("DEFAULT_BENCHMARK", "^BVSP"))
    default_commission: float = field(default_factory=lambda: float(os.getenv("DEFAULT_COMMISSION", "0.001")))
    default_slippage: float = field(default_factory=lambda: float(os.getenv("DEFAULT_SLIPPAGE", "0.0005")))
    
    volatility_target: float = field(default_factory=lambda: float(os.getenv("VOLATILITY_TARGET", "0.15")))
    max_position_size: float = field(default_factory=lambda: float(os.getenv("MAX_POSITION_SIZE", "1.0")))
    
    api_host: str = field(default_factory=lambda: os.getenv("API_HOST", "0.0.0.0"))
    api_port: int = field(default_factory=lambda: int(os.getenv("API_PORT", "5000")))
    
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))
    
    def __post_init__(self) -> None:
        """Create necessary directories."""
        os.makedirs(self.data_dir, exist_ok=True)
        os.makedirs(self.reports_dir, exist_ok=True)
        os.makedirs(self.charts_dir, exist_ok=True)


config = Config()
