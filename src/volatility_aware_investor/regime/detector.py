"""
Market regime detection using clustering algorithms.

Implements regime detection using KMeans and Hidden Markov Models
to classify market conditions (high-vol, low-vol, trending, etc.).
"""

import numpy as np
import pandas as pd
from typing import Optional, Tuple, Dict, Any
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from ..utils.logger import get_logger

logger = get_logger(__name__)

try:
    from hmmlearn.hmm import GaussianHMM
    HMM_AVAILABLE = True
except ImportError:
    HMM_AVAILABLE = False
    logger.warning("hmmlearn not available, HMM regime detection disabled")


class RegimeDetector:
    """
    Detect market regimes using clustering algorithms.
    
    Supports:
    - KMeans clustering
    - Hidden Markov Models (if hmmlearn is available)
    
    Regime labels:
    - 0: Low volatility / Mean reversion
    - 1: High volatility / Crisis
    - 2: Trending / Momentum
    """
    
    REGIME_NAMES = {
        0: "low_volatility",
        1: "high_volatility", 
        2: "trending"
    }
    
    def __init__(
        self,
        n_regimes: int = 3,
        method: str = "kmeans",
        random_state: int = 42
    ) -> None:
        """
        Initialize the regime detector.
        
        Args:
            n_regimes: Number of regimes to detect
            method: Detection method ('kmeans' or 'hmm')
            random_state: Random seed for reproducibility
        """
        self.n_regimes = n_regimes
        self.method = method
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.model = None
        self._is_fitted = False
        
        if method == "hmm" and not HMM_AVAILABLE:
            logger.warning("HMM not available, falling back to KMeans")
            self.method = "kmeans"
    
    def _prepare_features(
        self,
        df: pd.DataFrame,
        feature_cols: Optional[list] = None
    ) -> Tuple[np.ndarray, pd.DatetimeIndex]:
        """
        Prepare features for regime detection.
        
        Args:
            df: DataFrame with features
            feature_cols: List of column names to use
        
        Returns:
            Tuple of (feature array, index)
        """
        if feature_cols is None:
            feature_cols = ["returns", "volatility_20d", "momentum"]
        
        available_cols = [c for c in feature_cols if c in df.columns]
        
        if not available_cols:
            raise ValueError("No valid feature columns found in DataFrame")
        
        features_df = df[available_cols].dropna()
        
        return features_df.values, features_df.index
    
    def fit(
        self,
        df: pd.DataFrame,
        feature_cols: Optional[list] = None
    ) -> "RegimeDetector":
        """
        Fit the regime detector on historical data.
        
        Args:
            df: DataFrame with features
            feature_cols: List of column names to use
        
        Returns:
            Self for method chaining
        """
        logger.info(f"Fitting regime detector using {self.method}")
        
        X, _ = self._prepare_features(df, feature_cols)
        X_scaled = self.scaler.fit_transform(X)
        
        if self.method == "kmeans":
            self.model = KMeans(
                n_clusters=self.n_regimes,
                random_state=self.random_state,
                n_init=10
            )
            self.model.fit(X_scaled)
            
        elif self.method == "hmm":
            self.model = GaussianHMM(
                n_components=self.n_regimes,
                covariance_type="full",
                n_iter=100,
                random_state=self.random_state
            )
            self.model.fit(X_scaled)
        
        self._is_fitted = True
        self._reorder_regimes(X_scaled)
        
        logger.info("Regime detector fitted successfully")
        return self
    
    def _reorder_regimes(self, X: np.ndarray) -> None:
        """
        Reorder regime labels based on volatility characteristics.
        
        Low volatility = 0, High volatility = 1, Trending = 2
        """
        if self.method == "kmeans":
            labels = self.model.labels_
        else:
            labels = self.model.predict(X)
        
        regime_vol = {}
        for regime in range(self.n_regimes):
            mask = labels == regime
            if mask.sum() > 0:
                regime_vol[regime] = X[mask, 1].mean() if X.shape[1] > 1 else X[mask, 0].std()
            else:
                regime_vol[regime] = 0
        
        sorted_regimes = sorted(regime_vol.keys(), key=lambda x: regime_vol[x])
        self._regime_mapping = {old: new for new, old in enumerate(sorted_regimes)}
    
    def predict(
        self,
        df: pd.DataFrame,
        feature_cols: Optional[list] = None
    ) -> pd.Series:
        """
        Predict regimes for new data.
        
        Args:
            df: DataFrame with features
            feature_cols: List of column names to use
        
        Returns:
            Series with regime labels
        """
        if not self._is_fitted:
            raise ValueError("Detector must be fitted before predicting")
        
        X, index = self._prepare_features(df, feature_cols)
        X_scaled = self.scaler.transform(X)
        
        if self.method == "kmeans":
            labels = self.model.predict(X_scaled)
        else:
            labels = self.model.predict(X_scaled)
        
        mapped_labels = np.array([self._regime_mapping.get(l, l) for l in labels])
        
        return pd.Series(mapped_labels, index=index, name="regime")
    
    def fit_predict(
        self,
        df: pd.DataFrame,
        feature_cols: Optional[list] = None
    ) -> pd.Series:
        """
        Fit the detector and predict regimes.
        
        Args:
            df: DataFrame with features
            feature_cols: List of column names to use
        
        Returns:
            Series with regime labels
        """
        self.fit(df, feature_cols)
        return self.predict(df, feature_cols)
    
    def get_regime_statistics(self, df: pd.DataFrame, regimes: pd.Series) -> Dict[str, Dict[str, float]]:
        """
        Calculate statistics for each regime.
        
        Args:
            df: DataFrame with features
            regimes: Series with regime labels
        
        Returns:
            Dictionary with statistics per regime
        """
        stats = {}
        
        aligned_df = df.loc[regimes.index]
        
        for regime in range(self.n_regimes):
            mask = regimes == regime
            regime_data = aligned_df.loc[mask]
            
            regime_name = self.REGIME_NAMES.get(regime, f"regime_{regime}")
            
            stats[regime_name] = {
                "count": mask.sum(),
                "pct_time": mask.sum() / len(regimes) * 100,
                "avg_return": regime_data["returns"].mean() * 252 if "returns" in regime_data else None,
                "volatility": regime_data["returns"].std() * np.sqrt(252) if "returns" in regime_data else None,
                "avg_momentum": regime_data["momentum"].mean() if "momentum" in regime_data else None,
            }
        
        return stats
    
    def get_current_regime(self, df: pd.DataFrame, feature_cols: Optional[list] = None) -> Tuple[int, str]:
        """
        Get the current (most recent) regime.
        
        Args:
            df: DataFrame with features
            feature_cols: Feature columns to use
        
        Returns:
            Tuple of (regime_id, regime_name)
        """
        regimes = self.predict(df, feature_cols)
        current_regime = regimes.iloc[-1]
        regime_name = self.REGIME_NAMES.get(current_regime, f"regime_{current_regime}")
        
        return current_regime, regime_name
