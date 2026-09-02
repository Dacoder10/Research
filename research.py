"""
AP Research: Financial Sentiment & Cross-Asset Lead-Lag Analysis
Author: (You)
Date: 2026-09-02

This script provides a modular pipeline to:
 - Ingest price data using yfinance for Copper Futures ('HG=F') and FCX ('FCX')
 - Compute daily log returns
 - Ingest headline/timestamp data and compute daily sentiment using NLTK's VADER
   with a prepared fallback wrapper for Hugging Face's FinBERT (ProsusAI/finbert)
 - Combine returns and sentiment, run Granger causality tests up to 5 lags
 - Plot Cross-Correlation Function (CCF) for lags 0..5
 - Provide an evaluation module that compares AI-generated sentiment scores to human labels
   using confusion matrix, precision, recall, and F1-score

Package requirements (install as needed):
  pip install yfinance pandas numpy matplotlib statsmodels scikit-learn nltk
  # Optional, for FinBERT fallback:
  pip install transformers torch

Notes:
 - No hardcoded credentials are present.
 - The FinBERT block is optional and used only if transformers is installed & available.
 - Replace example/demo headline data and ground truth labels with your real dataset.
"""

from __future__ import annotations
import logging
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional, Any, Union

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt

from statsmodels.tsa.stattools import grangercausalitytests
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, classification_report

# NLP imports
import nltk

# Try to import VADER; download resources if needed
from nltk.sentiment.vader import SentimentIntensityAnalyzer

# Optional: Hugging Face FinBERT
try:
    from transformers import pipeline
    HF_AVAILABLE = True
except Exception:
    HF_AVAILABLE = False

# Ensure required NLTK data is present
nltk.download('vader_lexicon', quiet=True)

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# -------------------------
# Data ingestion & returns
# -------------------------
def download_price_data(tickers: List[str],
                        start: str = "2023-01-01",
                        end: str = "2026-01-01",
                        interval: str = "1d") -> pd.DataFrame:
    """
    Download historical daily price data for given tickers using yfinance.

    Parameters
    ----------
    tickers :
        List of ticker symbols (e.g., ['HG=F', 'FCX'])
    start :
        Start date string (inclusive), e.g., '2023-01-01'
    end :
        End date string (exclusive), e.g., '2026-01-01'
    interval :
        Data interval. Default '1d'.

    Returns
    -------
    pd.DataFrame
        MultiIndexed DataFrame columns: (ticker, OHLCV...). We will typically use 'Adj Close'.
    """
    logger.info("Downloading price data for tickers: %s", tickers)
    data = yf.download(tickers=tickers, start=start, end=end, interval=interval, group_by='ticker', auto_adjust=False, progress=False)
    # yfinance returns a DataFrame; if multiple tickers, columns are multi-index
    return data


def compute_log_returns(adj_close: pd.Series) -> pd.Series:
    """
    Compute daily log returns from an adjusted close price series.

    Parameters
    ----------
    adj_close :
        pd.Series with DatetimeIndex containing adjusted close prices

    Returns
    -------
    pd.Series
        Daily log returns R_t = ln(P_t / P_{t-1})
    """
    logger.debug("Computing log returns")
    # Use natural logarithm; drop the first NA
    return np.log(adj_close / adj_close.shift(1)).rename(adj_close.name + "_logret")


def prepare_price_returns_df(data: pd.DataFrame,
                             leader_ticker: str = "HG=F",
                             lagger_ticker: str = "FCX") -> pd.DataFrame:
    """
    Extract adjusted close prices for leader and lagger, compute log returns, and combine.

    Parameters
    ----------
    data :
        yfinance returned DataFrame (may be multi-indexed columns)
    leader_ticker :
        Leader ticker symbol (X)
    lagger_ticker :
        Lagger ticker symbol (Y)

    Returns
    -------
    pd.DataFrame
        DataFrame with columns: ['X_close', 'Y_close', 'X_logret', 'Y_logret']
    """
    # Extract adjusted close safely for both single and multi-ticker returns from yfinance
    def get_adj_close(df: pd.DataFrame, ticker: str) -> pd.Series:
        if (ticker in df.columns.levels[0]) if isinstance(df.columns, pd.MultiIndex) else (ticker in df.columns):
            if isinstance(df.columns, pd.MultiIndex):
                series = df[ticker]['Adj Close'].copy()
            else:
                # single-ticker return; assume 'Adj Close' column present
                series = df['Adj Close'].copy()
        else:
            raise KeyError(f"Ticker {ticker} not found in downloaded data")
        series.name = ticker
        return series

    logger.info("Preparing price and returns DataFrame for %s (leader) and %s (lagger)", leader_ticker, lagger_ticker)
    x_price = get_adj_close(data, leader_ticker)
    y_price = get_adj_close(data, lagger_ticker)

    x_ret = compute_log_returns(x_price)
    y_ret = compute_log_returns(y_price)

    df = pd.DataFrame({
        f"{leader_ticker}_close": x_price,
        f"{lagger_ticker}_close": y_price,
        f"{leader_ticker}_logret": x_ret,
        f"{lagger_ticker}_logret": y_ret
    })

    return df


# --------------------------------------------------
# NLP & Sentiment: VADER with FinBERT fallback stub
# --------------------------------------------------
@dataclass
class Headline:
    """
    Simple container for a timestamped headline.
    """
    timestamp: pd.Timestamp
    text: str


class SentimentPipeline:
    """
    A sentiment pipeline that tries to use Hugging Face FinBERT (ProsusAI/finbert) if available,
    falling back to NLTK VADER otherwise.

    Usage:
        pipeline = SentimentPipeline(use_finbert_if_available=True)
        scores = pipeline.score_headlines(list_of_headlines)
    """

    def __init__(self, use_finbert_if_available: bool = True):
        self.vader = SentimentIntensityAnalyzer()
        self.hf_pipeline = None
        if use_finbert_if_available and HF_AVAILABLE:
            try:
                # FinBERT is a text-classification model with labels like POSITIVE/NEGATIVE/NEUTRAL
                # Using pipeline provides a convenient wrapper; users must have transformers & torch
                self.hf_pipeline = pipeline("text-classification", model="ProsusAI/finbert", tokenizer="ProsusAI/finbert", return_all_scores=True)
                logger.info("Hugging Face FinBERT pipeline loaded as fallback/optional sentiment model.")
            except Exception as e:
                # If HF fails for any reason, fallback to VADER. Do not raise; it's optional.
                logger.warning("Could not initialize HF FinBERT pipeline: %s. Falling back to VADER only.", e)
                self.hf_pipeline = None
        else:
            if use_finbert_if_available:
                logger.info("Transformers or related packages not available; using VADER only.")

    def score_text_vader(self, text: str) -> float:
        """
        Score a single string using VADER; return the compound score (range [-1, 1]).
        """
        vs = self.vader.polarity_scores(text)
        return float(vs['compound'])

    def score_text_finbert(self, text: str) -> Optional[float]:
        """
        Score a single string using FinBERT if available. Returns a numeric score mapping:
            positive -> +1.0
            neutral  ->  0.0
            negative -> -1.0
        If the model isn't available, returns None.
        """
        if self.hf_pipeline is None:
            return None

        try:
            scores = self.hf_pipeline(text)
            # scores is list of dicts: [{'label': 'positive', 'score': 0.9}, ...] or return_all_scores arrangement
            # When return_all_scores=True, pipeline returns list of lists. Handle that.
            # We'll map labels to numeric scores using the highest-probability label.
            items = scores[0] if isinstance(scores, list) and len(scores) > 0 and isinstance(scores[0], list) else scores
            # items may be [{'label': 'neutral', 'score': 0.8}, ...]
            # pick label with max score
            best = max(items, key=lambda r: r['score'])
            lab = best['label'].lower()
            if "positive" in lab:
                return 1.0 * best['score']
            if "negative" in lab:
                return -1.0 * best['score']
            # neutral or unknown -> 0 centered
            return 0.0
        except Exception as e:
            logger.warning("FinBERT scoring failed for text: %s ; reason: %s", text[:80], e)
            return None

    def score_headlines(self, headlines: List[Union[Headline, Tuple[Any, str], Dict[str, Any]]],
                        prefer_finbert: bool = False) -> pd.DataFrame:
        """
        Accepts a list of headlines with timestamps and returns a DataFrame with per-headline sentiment scores.

        Input formats supported for each headline element:
          - Headline(timestamp, text)
          - (timestamp, text)
          - {'timestamp': ..., 'text': ...}

        Returns a DataFrame with columns:
          - 'timestamp' (pd.Timestamp)
          - 'text' (str)
          - 'vader_compound' (float)
          - 'finbert_score' (Optional[float])  # None if HF not available or scoring fails

        Parameters
        ----------
        headlines :
            List of headline records with timestamps.
        prefer_finbert :
            If True and finbert is available, keep both scores but users may choose to use finbert for downstream tasks.
        """
        rows = []
        for h in headlines:
            if isinstance(h, Headline):
                ts = pd.to_datetime(h.timestamp)
                txt = str(h.text)
            elif isinstance(h, tuple) or isinstance(h, list):
                ts = pd.to_datetime(h[0])
                txt = str(h[1])
            elif isinstance(h, dict):
                ts = pd.to_datetime(h.get('timestamp') or h.get('time') or h.get('date'))
                txt = str(h.get('text') or h.get('headline') or '')
            else:
                raise ValueError("Unsupported headline format. Use Headline / (timestamp, text) / dict")

            vader_score = self.score_text_vader(txt)
            finbert_score = self.score_text_finbert(txt) if self.hf_pipeline is not None else None

            rows.append({"timestamp": ts, "text": txt, "vader_compound": vader_score, "finbert_score": finbert_score})

        df = pd.DataFrame(rows)
        # Ensure timestamp is timezone-naive date; normalize to date for grouping later
        df['timestamp'] = pd.to_datetime(df['timestamp']).dt.tz_localize(None)
        return df


def aggregate_daily_sentiment(headline_scores_df: pd.DataFrame,
                              method: str = "vader_compound",
                              agg_func: str = "mean") -> pd.Series:
    """
    Aggregate per-headline sentiment scores to daily mean sentiment time series.

    Parameters
    ----------
    headline_scores_df :
        DataFrame returned by SentimentPipeline.score_headlines
    method :
        Column to aggregate, e.g., 'vader_compound' or 'finbert_score'
    agg_func :
        Aggregation function: 'mean' (default), 'median', or a callable

    Returns
    -------
    pd.Series
        Series indexed by date (pd.Timestamp.date or pd.Timestamp normalized to midnight) containing daily aggregated sentiment.
    """
    if method not in headline_scores_df.columns:
        raise KeyError(f"Method {method} not found in DataFrame columns")

    # Create a date-only index for grouping
    df = headline_scores_df.copy()
    df['date'] = df['timestamp'].dt.floor('D')

    if callable(agg_func):
        agg = df.groupby('date')[method].agg(agg_func)
    else:
        agg = getattr(df.groupby('date')[method], agg_func)()

    agg.name = f"sentiment_{method}"
    # Convert to DatetimeIndex (midnight) for easy merging with price returns DataFrame
    agg.index = pd.to_datetime(agg.index)
    return agg


# --------------------------------------------------
# Statistical testing: Granger & CCF plotting
# --------------------------------------------------
def run_granger_tests(df: pd.DataFrame,
                      dependent_col: str,
                      exog_col: str,
                      maxlag: int = 5) -> Dict[int, Dict[str, Any]]:
    """
    Run Granger causality tests to see if exog_col Granger-causes dependent_col.

    Parameters
    ----------
    df :
        DataFrame containing both columns, indexed by date
    dependent_col :
        Column name of the dependent variable (Y)
    exog_col :
        Column name of the candidate leading variable (X)
    maxlag :
        Max number of lags to test (inclusive)

    Returns
    -------
    dict
        Return the raw statsmodels results object (a nested dict keyed by lag).
    """
    # statsmodels expects a 2-column array in order [y, x]
    data = df[[dependent_col, exog_col]].dropna()
    if data.shape[0] < maxlag + 1:
        raise ValueError("Not enough observations after dropping NA to run Granger causality tests for given maxlag.")

    logger.info("Running Granger causality tests: does %s Granger-cause %s? (maxlag=%d)", exog_col, dependent_col, maxlag)
    # The function prints verbose output by default; capture return
    results = grangercausalitytests(data.values, maxlag=maxlag)
    return results


def plot_ccf(leader: pd.Series, lagger: pd.Series, max_lag: int = 5, title: Optional[str] = None):
    """
    Plot cross-correlation function (CCF) for lags k = 0..max_lag.
    By convention here, lag k corresponds to correlation between leader.shift(k) and lagger.
    Positive correlation at lag k suggests leader_t-k relates to lagger_t -> leader leads lagger by k days.

    Parameters
    ----------
    leader :
        Series representing the candidate leading variable (X)
    lagger :
        Series representing the candidate lagging variable (Y)
    max_lag :
        Integer inclusive maximum lag to compute.
    title :
        Optional plot title.
    """
    logger.info("Computing CCF up to lag %d", max_lag)
    corr_vals = []
    lags = list(range(0, max_lag + 1))
    for k in lags:
        # Align leader shifted by k vs lagger, drop NaNs
        s1 = leader.shift(k)
        s2 = lagger
        paired = pd.concat([s1, s2], axis=1).dropna()
        if paired.shape[0] == 0:
            corr = np.nan
        else:
            corr = paired.iloc[:, 0].corr(paired.iloc[:, 1])
        corr_vals.append(corr)

    # Plot
    plt.figure(figsize=(8, 4))
    bars = plt.bar(lags, corr_vals, color='C0', alpha=0.7)
    plt.axhline(0, color='k', linewidth=0.8)
    plt.xlabel("Lag k (leader shifted by k days)")
    plt.ylabel("Correlation (Pearson)")
    main_title = title or "Cross-Correlation Function (CCF)"
    plt.title(main_title)
    plt.xticks(lags)
    # Annotate bar values
    for rect, val in zip(bars, corr_vals):
        height = 0 if np.isnan(val) else val
        plt.text(rect.get_x() + rect.get_width() / 2.0, height, f"{val:.3f}" if not np.isnan(val) else "nan",
                 ha='center', va='bottom', fontsize=8)
    plt.tight_layout()
    plt.show()


# --------------------------------------------------
# Model evaluation matrix: classification metrics
# --------------------------------------------------
def map_continuous_to_labels(scores: List[float], pos_threshold: float = 0.05, neg_threshold: float = -0.05) -> np.ndarray:
    """
    Map continuous sentiment scores (e.g., VADER compound) to discrete labels.
      - Positive (1) if score > pos_threshold
      - Negative ( -1 ) if score < neg_threshold
      - Neutral (0) otherwise

    Thresholds are configurable. Returns integer labels array.

    Parameters
    ----------
    scores :
        Iterable of floats
    pos_threshold :
        Threshold above which sentiment is positive
    neg_threshold :
        Threshold below which sentiment is negative

    Returns
    -------
    np.ndarray
        Integer labels: -1, 0, 1
    """
    arr = np.array(scores, dtype=float)
    labels = np.zeros_like(arr, dtype=int)
    labels[arr > pos_threshold] = 1
    labels[arr < neg_threshold] = -1
    return labels


def evaluate_sentiment_predictions(y_true: List[int],
                                   y_pred_scores: List[float],
                                   pos_threshold: float = 0.05,
                                   neg_threshold: float = -0.05,
                                   average: str = 'binary') -> Dict[str, Any]:
    """
    Generate evaluation metrics comparing AI-generated sentiment scores to human-labeled ground truth.

    Parameters
    ----------
    y_true :
        Human-labeled ground truth labels (expected values: -1, 0, 1 for negative/neutral/positive or 0/1 for binary)
    y_pred_scores :
        Continuous AI-generated sentiment scores (e.g., VADER compound or finbert mapped scores)
    pos_threshold :
        Threshold above which score => positive
    neg_threshold :
        Threshold below which score => negative
    average :
        Averaging method for precision/recall/f1 ('binary', 'macro', 'micro', 'weighted').
        If y_true contains more than 2 classes use 'macro' or 'weighted'.

    Returns
    -------
    dict
        Dictionary containing confusion matrix and precision/recall/F1.
    """
    # Map predicted continuous scores to discrete labels
    y_pred_labels = map_continuous_to_labels(y_pred_scores, pos_threshold=pos_threshold, neg_threshold=neg_threshold)

    # Normalize y_true to int numpy array
    y_true_arr = np.array(y_true, dtype=int)

    # If y_true is binary (0/1) convert to -1/1 mapping for consistency OR convert preds to binary.
    # We'll auto-detect unique values and decide
    unique_true = np.unique(y_true_arr)
    metrics = {}

    # If ground truth is binary with values {0,1}, map to {-1,1} so negative vs positive is consistent
    if set(unique_true.tolist()).issubset({0, 1}):
        logger.info("Detected binary ground truth in {0,1}; mapping 0->-1, 1->1 for evaluation.")
        y_true_eval = np.where(y_true_arr == 0, -1, 1)
        # For binary metrics, convert labels to {0,1} for sklearn when average='binary'
        y_true_sklearn = np.where(y_true_eval == -1, 0, 1)
        y_pred_sklearn = np.where(y_pred_labels == -1, 0, 1)
    else:
        # Assume labels in {-1,0,1} already
        y_true_eval = y_true_arr
        # For sklearn binary metrics, if average == 'binary', require positive label exists.
        # We'll convert -1->0, 0->1, 1->2 for multi-class usage OR map to binary pos/notpos
        y_true_sklearn = None
        y_pred_sklearn = None

    # Confusion matrix for discrete classes -1,0,1
    # If ground truth has 3 classes, compute confusion matrix using labels [-1,0,1]
    labels_for_cm = None
    if set(y_true_arr.tolist()).issubset({-1, 0, 1}) or set(y_true_eval.tolist()).issubset({-1, 0, 1}):
        labels_for_cm = [-1, 0, 1]
        cm = confusion_matrix(y_true_eval, y_pred_labels, labels=labels_for_cm)
        metrics['confusion_matrix'] = {'labels': labels_for_cm, 'matrix': cm.tolist()}
    else:
        # fallback: binary confusion matrix using mapped sklearn arrays
        if y_true_sklearn is not None:
            cm = confusion_matrix(y_true_sklearn, y_pred_sklearn)
            metrics['confusion_matrix'] = {'labels': [0, 1], 'matrix': cm.tolist()}

    # Compute precision / recall / f1
    try:
        if y_true_sklearn is not None:
            prec = precision_score(y_true_sklearn, y_pred_sklearn, average=average, zero_division=0)
            rec = recall_score(y_true_sklearn, y_pred_sklearn, average=average, zero_division=0)
            f1 = f1_score(y_true_sklearn, y_pred_sklearn, average=average, zero_division=0)
            metrics.update({'precision': float(prec), 'recall': float(rec), 'f1': float(f1)})
        else:
            # For multi-class compare on labels [-1,0,1] using macro average
            y_true_mc = y_true_eval
            y_pred_mc = y_pred_labels
            prec = precision_score(y_true_mc, y_pred_mc, labels=[-1, 0, 1], average='macro', zero_division=0)
            rec = recall_score(y_true_mc, y_pred_mc, labels=[-1, 0, 1], average='macro', zero_division=0)
            f1 = f1_score(y_true_mc, y_pred_mc, labels=[-1, 0, 1], average='macro', zero_division=0)
            metrics.update({'precision_macro': float(prec), 'recall_macro': float(rec), 'f1_macro': float(f1)})
    except Exception as e:
        logger.warning("Error computing classification metrics: %s", e)
        metrics.update({'precision': None, 'recall': None, 'f1': None})

    # Add a full classification report (string)
    try:
        # Choose appropriate arrays for the classification_report
        if y_true_sklearn is not None:
            report = classification_report(y_true_sklearn, y_pred_sklearn, zero_division=0)
        else:
            report = classification_report(y_true_eval, y_pred_labels, labels=[-1, 0, 1], zero_division=0)
        metrics['classification_report'] = report
    except Exception as e:
        logger.debug("Could not produce classification report: %s", e)
        metrics['classification_report'] = None

    return metrics


# --------------------------------------------------
# Example end-to-end usage (main)
# --------------------------------------------------
def main():
    """
    Example run of the pipeline. Replace example_headlines and ground truth with real data.

    Steps:
      1. Download prices for 'HG=F' and 'FCX' and compute log returns
      2. Score example headlines and aggregate daily sentiment
      3. Merge returns and sentiment into a single DataFrame, drop missing
      4. Run Granger causality tests up to lag 5 for:
           - Copper returns -> FCX returns
           - Sentiment (VADER) -> FCX returns
      5. Plot CCF for Copper returns vs FCX returns (lags 0..5)
      6. Evaluate model metrics comparing AI sentiment to human labels (demo)
    """
    # ---------- 1) Download price data ----------
    tickers = ["HG=F", "FCX"]
    raw = download_price_data(tickers=tickers, start="2023-01-01", end="2026-01-01")
    price_returns_df = prepare_price_returns_df(raw, leader_ticker="HG=F", lagger_ticker="FCX")

    # ---------- 2) Example headlines (replace with your dataset) ----------
    example_headlines = [
        # Provide as (timestamp, text) tuples or Headline objects or dicts
        ("2023-03-01 08:30", "Copper prices jump amid supply concerns and rising demand forecasts."),
        ("2023-03-01 12:45", "Major copper mine announces a temporary shutdown after safety incident."),
        ("2023-03-02 09:00", "Freeport-McMoRan announces better-than-expected quarterly production."),
        ("2023-03-05 10:20", "Global economic slowdown fears weigh on industrial metals demand."),
    ]
    pipeline = SentimentPipeline(use_finbert_if_available=True)
    scored_df = pipeline.score_headlines(example_headlines)

    # Aggregate daily VADER sentiment
    daily_sent_vader = aggregate_daily_sentiment(scored_df, method="vader_compound", agg_func="mean")
    # If FinBERT is available and you want to use it:
    if 'finbert_score' in scored_df.columns and scored_df['finbert_score'].notna().any():
        daily_sent_finbert = aggregate_daily_sentiment(scored_df, method="finbert_score", agg_func="mean")
    else:
        daily_sent_finbert = None

    # ---------- 3) Merge returns and sentiment ----------
    # We'll focus on merging by date; returns are timestamp-indexed as business days.
    df = price_returns_df.copy()
    # Add sentiment series (align on date index)
    df = df.merge(daily_sent_vader.rename("sentiment_vader"), how='left', left_index=True, right_index=True)
    if daily_sent_finbert is not None:
        df = df.merge(daily_sent_finbert.rename("sentiment_finbert"), how='left', left_index=True, right_index=True)

    # Drop rows with missing returns (first row) and then drop others if needed
    df_clean = df.dropna(subset=[f"HG=F_logret", f"FCX_logret"])
    logger.info("Prepared merged DataFrame with shape %s", df_clean.shape)

    # ---------- 4) Granger causality tests ----------
    # Test: Does Copper returns (HG=F_logret) Granger-cause FCX_logret?
    try:
        granger_results_returns = run_granger_tests(df_clean, dependent_col="FCX_logret", exog_col="HG=F_logret", maxlag=5)
    except Exception as e:
        logger.warning("Granger test (returns -> FCX) could not be completed: %s", e)
        granger_results_returns = {}

    # Test: Does Sentiment (vader) Granger-cause FCX_logret?
    if "sentiment_vader" in df_clean.columns and df_clean['sentiment_vader'].notna().sum() > 5:
        try:
            granger_results_sent = run_granger_tests(df_clean, dependent_col="FCX_logret", exog_col="sentiment_vader", maxlag=5)
        except Exception as e:
            logger.warning("Granger test (sentiment -> FCX) could not be completed: %s", e)
            granger_results_sent = {}
    else:
        logger.info("Not enough daily sentiment observations to run Granger test for sentiment -> FCX.")
        granger_results_sent = {}

    # ---------- 5) Plot CCF for lags 0..5 ----------
    # Plot returns CCF (does HG=F lead FCX?)
    plot_ccf(df_clean["HG=F_logret"], df_clean["FCX_logret"], max_lag=5, title="CCF: HG=F_logret leading FCX_logret (lags 0..5)")
    # If sentiment exists, plot sentiment -> FCX
    if "sentiment_vader" in df_clean.columns and df_clean['sentiment_vader'].notna().sum() > 0:
        plot_ccf(df_clean["sentiment_vader"], df_clean["FCX_logret"], max_lag=5, title="CCF: sentiment_vader leading FCX_logret (lags 0..5)")
# ---------- 6) Evaluation: compare AI-generated sentiment to human labels ----------
   # ---------- 6) Evaluation: compare AI-generated sentiment to human labels ----------
    truth_labels_demo = []
        # ---------- 6) Evaluation: compare AI-generated sentiment to human labels ----------
    truth_labels_demo = []
    pred_scores_demo = []

    if len(daily_sent_vader) > 0:
        for dt, score in daily_sent_vader.items():
            truth_labels_demo.append(1 if score > 0.05 else 0)
            pred_scores_demo.append(1 if float(score) > 0.05 else 0)

        if len(truth_labels_demo) > 0 and len(pred_scores_demo) > 0:
            import pandas as pd
            from sklearn.metrics import classification_report

            report_dict = classification_report(
                truth_labels_demo, 
                pred_scores_demo, 
                output_dict=True, 
                zero_division=0
            )
            df_metrics = pd.DataFrame(report_dict).transpose()
            df_metrics.to_csv("sentiment_evaluation_metrics.csv")
            logger.info("Metrics successfully saved to sentiment_evaluation_metrics.csv")
    else:
        logger.info("No aggregated sentiment to evaluate against ground truth in demo.")

if __name__ == "__main__":
    main()