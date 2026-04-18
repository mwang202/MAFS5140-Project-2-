import pandas as pd
import numpy as np


class Strategy:
    def __init__(self):
        self.price_history = []
        self.bars_per_day = 78
        self.rebalance_freq = self.bars_per_day

        self.lookback_period = 2
        self.top_k = 2

        self.normal_exposure = 0.8
        self.defensive_exposure = 0.3

        self.step_count = 0
        self.last_weights = None

    def step(self, current_market_data: pd.DataFrame) -> pd.Series:
        if "close" not in current_market_data.columns:
            raise ValueError(f"Columns found: {list(current_market_data.columns)}")

        current_prices = current_market_data["close"].astype(float)
        tickers = current_prices.index

        if self.last_weights is None:
            self.last_weights = pd.Series(0.0, index=tickers, dtype=float)
        else:
            self.last_weights = self.last_weights.reindex(tickers).fillna(0.0)

        self.price_history.append(current_prices)
        if len(self.price_history) > self.lookback_period:
            self.price_history.pop(0)

        self.step_count += 1

        if len(self.price_history) < 2:
            return pd.Series(0.0, index=tickers, dtype=float)

        if self.step_count % self.rebalance_freq != 0:
            return self.last_weights.copy()

        prev_prices = self.price_history[-2]

        returns_1d = current_prices / prev_prices - 1.0
        returns_1d = returns_1d.replace([np.inf, -np.inf], np.nan).dropna()

        new_weights = pd.Series(0.0, index=tickers, dtype=float)

        if len(returns_1d) == 0:
            self.last_weights = new_weights
            return new_weights

        market_return = returns_1d.mean()
        if pd.isna(market_return):
            active_exposure = self.defensive_exposure
        elif market_return >= 0:
            active_exposure = self.normal_exposure
        else:
            active_exposure = self.defensive_exposure

        selected = returns_1d.sort_values(ascending=False).head(self.top_k).index

        if len(selected) == 0:
            self.last_weights = new_weights
            return new_weights

        if len(selected) == 1:
            new_weights.loc[selected[0]] = active_exposure
        else:
            new_weights.loc[selected[0]] = active_exposure * 0.6
            new_weights.loc[selected[1]] = active_exposure * 0.4

        new_weights = new_weights.clip(lower=0.0)
        if new_weights.sum() > 1.0:
            new_weights = new_weights / new_weights.sum()

        self.last_weights = new_weights
        return new_weights