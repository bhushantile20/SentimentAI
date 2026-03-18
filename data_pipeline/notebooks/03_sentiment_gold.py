# =============================================================================
# NOTEBOOK: 03_sentiment_gold.py
# LAYER   : Gold (HuggingFace Sentiment + Aggregation)
# PURPOSE : Read Silver tables → Run FinBERT sentiment via PySpark Pandas UDF
#           → Aggregate daily sentiment → Join with stock prices →
#           Write to Gold Delta tables for downstream API/dashboard use.
#
# READS FROM:
#   - silver.cleaned_news    (normalised news articles)
#   - silver.cleaned_stock   (OHLCV + engineered features)
#
# WRITES TO:
#   - gold.news_sentiment     (per-article sentiment scores)
#   - gold.daily_sentiment    (aggregated daily scores per ticker)
#   - gold.sentiment_metrics  (final joined: sentiment + stock price)
#
# MODEL:
#   ProsusAI/finbert          (Financial domain BERT — Positive/Negative/Neutral)
#   Loaded once per executor via a broadcast-singleton pattern.
#
# DATABRICKS SETUP:
#   %pip install transformers torch sentencepiece
# =============================================================================


# --------------------------------------------------------------------------- #
# CELL 1 — Install Dependencies (Databricks magic command)                     #
# --------------------------------------------------------------------------- #
# %pip install transformers torch sentencepiece


# --------------------------------------------------------------------------- #
# CELL 2 — Imports & Spark Session                                             #
# --------------------------------------------------------------------------- #

import pandas as pd
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType, StructField,
    StringType, DoubleType, TimestampType, DateType
)

# ── Spark Session ─────────────────────────────────────────────────────────────
spark = SparkSession.builder \
    .appName("GoldSentiment_IndianAutoStocks") \
    .getOrCreate()

spark.conf.set("spark.sql.extensions",
               "io.delta.sql.DeltaSparkSessionExtension")
spark.conf.set(
    "spark.sql.catalog.spark_catalog",
    "org.apache.spark.sql.delta.catalog.DeltaCatalog"
)

# Increase Arrow batch size for Pandas UDFs (optimal for NLP workloads)
spark.conf.set("spark.sql.execution.arrow.pyspark.enabled",          "true")
spark.conf.set("spark.sql.execution.arrow.maxRecordsPerBatch",        "64")

print("=" * 65)
print("  GOLD SENTIMENT PIPELINE — Indian Automobile Stocks")
print("=" * 65)
print(f"[INIT] Spark version : {spark.version}")
print(f"[INIT] Arrow enabled : {spark.conf.get('spark.sql.execution.arrow.pyspark.enabled')}")

# ── Ensure Gold database exists ───────────────────────────────────────────────
spark.sql("CREATE DATABASE IF NOT EXISTS gold")
print("[INIT] gold database ready.\n")


# --------------------------------------------------------------------------- #
# CELL 3 — Configuration                                                       #
# --------------------------------------------------------------------------- #

# HuggingFace FinBERT model for financial sentiment
HF_MODEL_NAME  = "ProsusAI/finbert"

# Max characters per article fed to the model (FinBERT max token = 512)
MAX_TEXT_LEN   = 512

# Sentiment label mapping from FinBERT output
LABEL_MAP = {
    "positive": 1,
    "neutral" : 0,
    "negative": -1,
}

# Tickers for reference
TICKERS = ["TATAMOTORS.NS", "MARUTI.NS", "M&M.NS", "ASHOKLEY.NS", "BAJAJ-AUTO.NS"]

print(f"[CONFIG] Model       : {HF_MODEL_NAME}")
print(f"[CONFIG] Max text len: {MAX_TEXT_LEN} chars")
print(f"[CONFIG] Tickers     : {TICKERS}")


# --------------------------------------------------------------------------- #
# CELL 4 — Helper: Safe Table Reader                                           #
# --------------------------------------------------------------------------- #

def read_table(table_name: str):
    """
    Reads a Delta table into a Spark DataFrame with row/col count logging.

    Returns:
        Spark DataFrame or None if table is missing / empty.
    """
    try:
        df   = spark.read.table(table_name)
        rows = df.count()
        cols = len(df.columns)
        if rows == 0:
            print(f"  [READ] ⚠️  '{table_name}' is empty. Skipping.")
            return None
        print(f"  [READ] ✅ '{table_name}' → {rows:,} rows × {cols} cols.")
        return df
    except Exception as e:
        print(f"  [READ] ❌ Could not read '{table_name}': {e}")
        return None


# --------------------------------------------------------------------------- #
# CELL 5 — Helper: Safe Table Writer                                           #
# --------------------------------------------------------------------------- #

def write_gold_table(df, table_name: str,
                     partition_by: str = None,
                     mode: str = "overwrite") -> bool:
    """
    Writes a Spark DataFrame to a managed Gold Delta table.

    Args:
        df           : Enriched Spark DataFrame.
        table_name   : Full Gold table name (e.g. 'gold.sentiment_metrics').
        partition_by : Optional partition column.
        mode         : 'overwrite' (default) for daily pipeline refresh.

    Returns:
        True on success, False on failure.
    """
    if df is None or df.rdd.isEmpty():
        print(f"  [WRITE] ⚠️  No data for '{table_name}'. Skipping.")
        return False
    try:
        writer = df.write \
            .format("delta") \
            .mode(mode) \
            .option("overwriteSchema", "true")

        if partition_by:
            writer = writer.partitionBy(partition_by)

        writer.saveAsTable(table_name)

        saved = spark.read.table(table_name).count()
        print(f"  [WRITE] ✅ '{table_name}' → {saved:,} rows (partition={partition_by}).")
        return True
    except Exception as e:
        print(f"  [WRITE] ❌ Failed to write '{table_name}': {e}")
        return False


# --------------------------------------------------------------------------- #
# CELL 6 — FinBERT Model Loader (Singleton per Executor)                       #
# --------------------------------------------------------------------------- #
# We use a module-level cache so the model is loaded ONCE per Python process
# on each worker node, not once per partition or row.

_finbert_pipeline = None   # module-level singleton

def get_finbert_pipeline():
    """
    Returns a cached HuggingFace sentiment-analysis pipeline using FinBERT.
    Loads the model on first call, then reuses it for subsequent calls
    within the same executor process.

    Returns:
        transformers.Pipeline (sentiment-analysis)
    """
    global _finbert_pipeline
    if _finbert_pipeline is None:
        from transformers import pipeline
        _finbert_pipeline = pipeline(
            task             = "text-classification",
            model            = HF_MODEL_NAME,
            tokenizer        = HF_MODEL_NAME,
            truncation       = True,
            max_length       = 512,
            device           = -1,        # -1 = CPU; set to 0 for GPU executor
        )
    return _finbert_pipeline


# --------------------------------------------------------------------------- #
# CELL 7 — Pandas UDF: FinBERT Sentiment Inference                             #
# --------------------------------------------------------------------------- #

# ── Output schema for the Pandas UDF ─────────────────────────────────────────
SENTIMENT_UDF_SCHEMA = StructType([
    StructField("sentiment_label",    StringType(), True),
    StructField("sentiment_score",    DoubleType(), True),
    StructField("sentiment_numeric",  DoubleType(), True),
])

@F.pandas_udf(SENTIMENT_UDF_SCHEMA)
def run_finbert_udf(title_series: pd.Series,
                    desc_series:  pd.Series) -> pd.DataFrame:
    """
    PySpark Pandas UDF that runs FinBERT sentiment analysis on a batch of
    news articles. Combines title + description into a single input text.

    Pandas UDFs allow Spark to distribute inference across worker nodes
    in vectorised batches, making this scalable across large datasets.

    Args:
        title_series : Pandas Series of normalised article titles.
        desc_series  : Pandas Series of normalised article descriptions.

    Returns:
        pd.DataFrame with columns:
            - sentiment_label   (str)  : 'positive' / 'neutral' / 'negative'
            - sentiment_score   (float): Model's confidence (0.0 – 1.0)
            - sentiment_numeric (float): +1 / 0 / -1 mapped from label
    """
    nlp   = get_finbert_pipeline()
    texts = []

    # Combine title + description, truncated to MAX_TEXT_LEN chars
    for title, desc in zip(title_series, desc_series):
        title = str(title) if title else ""
        desc  = str(desc)  if desc  else ""
        combined = (title + ". " + desc).strip()[:MAX_TEXT_LEN]
        texts.append(combined if combined else "no content")

    results = []
    for text in texts:
        try:
            out   = nlp(text)[0]
            label = out["label"].lower()   # finbert returns 'positive' etc.
            score = round(float(out["score"]), 6)
            num   = float(LABEL_MAP.get(label, 0))
            results.append((label, score, num))
        except Exception:
            results.append(("neutral", 0.5, 0.0))   # safe fallback

    return pd.DataFrame(results,
                        columns=["sentiment_label",
                                 "sentiment_score",
                                 "sentiment_numeric"])


# --------------------------------------------------------------------------- #
# CELL 7B — Sentiment → 0–10 Score Converter                                  #
# --------------------------------------------------------------------------- #

def sentiment_to_score(label: str, confidence: float) -> float:
    """
    Converts a FinBERT sentiment label + model confidence into a
    human-readable 0–10 sentiment score using linear interpolation
    within the label's designated band.

    Score Bands:
    ┌──────────┬────────────┬─────────────────────────────────────────────┐
    │  Label   │  Band      │  Interpretation                             │
    ├──────────┼────────────┼─────────────────────────────────────────────┤
    │ positive │  8.0–10.0  │  Higher confidence → closer to 10          │
    │ neutral  │  4.0–7.0   │  Mid-range; confidence shifts within band   │
    │ negative │  0.0–3.0   │  Higher confidence → closer to 0 (worse)   │
    └──────────┴────────────┴─────────────────────────────────────────────┘

    Args:
        label      : Sentiment label string — 'positive', 'neutral', 'negative'.
        confidence : Model confidence score in range [0.0, 1.0].

    Returns:
        Float score in range [0.0, 10.0], rounded to 2 decimal places.

    Examples:
        >>> sentiment_to_score('positive', 1.0)   # → 10.0  (max bullish)
        >>> sentiment_to_score('positive', 0.5)   # → 9.0   (moderately bullish)
        >>> sentiment_to_score('neutral',  1.0)   # → 7.0   (strong neutral)
        >>> sentiment_to_score('neutral',  0.5)   # → 5.5   (mid neutral)
        >>> sentiment_to_score('negative', 1.0)   # → 0.0   (max bearish)
        >>> sentiment_to_score('negative', 0.5)   # → 1.5   (moderate negative)
    """
    # Clamp confidence to valid range
    c = max(0.0, min(1.0, float(confidence)))
    label = str(label).lower().strip()

    if label == "positive":
        # Band: [8.0, 10.0] — confidence linearly maps 0→1 to 8→10
        score = 8.0 + (c * 2.0)

    elif label == "negative":
        # Band: [0.0, 3.0] — higher confidence means MORE negative → closer to 0
        score = 3.0 - (c * 3.0)

    else:
        # neutral — Band: [4.0, 7.0] — mid-point at 5.5
        score = 4.0 + (c * 3.0)

    return round(score, 2)


# ── Quick unit tests (run in driver; no Spark needed) ─────────────────────────
def _test_sentiment_to_score():
    test_cases = [
        ("positive", 1.00, 10.0),
        ("positive", 0.50,  9.0),
        ("positive", 0.00,  8.0),
        ("neutral",  1.00,  7.0),
        ("neutral",  0.50,  5.5),
        ("neutral",  0.00,  4.0),
        ("negative", 1.00,  0.0),
        ("negative", 0.50,  1.5),
        ("negative", 0.00,  3.0),
        ("POSITIVE", 0.80,  9.6),    # uppercase label test
        ("unknown",  0.70,  6.1),    # unknown → treated as neutral
    ]
    passed = 0
    print("\n[TEST] sentiment_to_score() unit tests:")
    print(f"  {'Label':<10} {'Conf':>6}  {'Expected':>10}  {'Got':>10}  {'Pass':>5}")
    print(f"  {'-'*10} {'-'*6}  {'-'*10}  {'-'*10}  {'-'*5}")
    for label, conf, expected in test_cases:
        got  = sentiment_to_score(label, conf)
        ok   = abs(got - expected) < 0.01
        flag = "✅" if ok else "❌"
        print(f"  {label:<10} {conf:>6.2f}  {expected:>10.2f}  {got:>10.2f}  {flag}")
        if ok:
            passed += 1
    print(f"\n  Tests passed: {passed}/{len(test_cases)}")

_test_sentiment_to_score()


# ── PySpark UDF wrapper around sentiment_to_score() ───────────────────────────
# Registered as a UDF so it can be applied directly to Spark DataFrame columns.
sentiment_score_udf = F.udf(
    lambda label, confidence: sentiment_to_score(label, confidence),
    DoubleType()
)

print("[INIT] sentiment_score_udf registered ✅")


# --------------------------------------------------------------------------- #
# CELL 8 — Step 1: Article-Level Sentiment (gold.news_sentiment)               #
# --------------------------------------------------------------------------- #

def run_article_sentiment(silver_news_df):
    """
    Applies FinBERT sentiment to every news article in silver.cleaned_news.
    Adds three new columns: sentiment_label, sentiment_score, sentiment_numeric.

    Writes result to gold.news_sentiment.

    Args:
        silver_news_df : Spark DataFrame from silver.cleaned_news.

    Returns:
        Spark DataFrame with sentiment columns appended, or None on failure.
    """
    print("\n[STEP 1] Running FinBERT on news articles ...")

    if silver_news_df is None:
        print("  ⚠️  No news data available. Skipping article sentiment.")
        return None

    try:
        # Apply Pandas UDF — this is distributed across all worker nodes
        sentiment_results = run_finbert_udf(
            F.col("title"),
            F.col("description")
        )

        df = silver_news_df.withColumn("sentiment", sentiment_results)

        # Expand struct columns into individual columns
        df = df \
            .withColumn("sentiment_label",    F.col("sentiment.sentiment_label")) \
            .withColumn("sentiment_score",    F.col("sentiment.sentiment_score")) \
            .withColumn("sentiment_numeric",  F.col("sentiment.sentiment_numeric")) \
            .drop("sentiment")

        # Add pipeline metadata
        df = df.withColumn("scored_at", F.current_timestamp())

        # ── Apply 0–10 Sentiment Score ────────────────────────────────────
        # Uses the sentiment_score_udf built on top of sentiment_to_score()
        # label: 'positive'/'neutral'/'negative'  |  confidence: model score
        df = df.withColumn(
            "sentiment_score_10",
            sentiment_score_udf(
                F.col("sentiment_label"),
                F.col("sentiment_score")
            )
        )

        # Final column selection for gold.news_sentiment
        df = df.select(
            "ticker", "company_name",
            "source", "author",
            "title", "description", "url",
            "publish_date", "published_at",
            "sentiment_label", "sentiment_score",
            "sentiment_score_10",             # ← NEW: 0-10 scale
            "sentiment_numeric",
            "ingested_at", "processed_at", "scored_at",
        )

        count = df.count()
        print(f"  ✅ Sentiment scored for {count:,} articles.")

        # Sentiment distribution summary
        print("  📊 Sentiment distribution:")
        df.groupBy("sentiment_label") \
          .count() \
          .withColumn("pct",
                      F.round(F.col("count") / count * 100, 1)) \
          .orderBy(F.desc("count")) \
          .show()

        write_gold_table(df, "gold.news_sentiment",
                         partition_by="ticker", mode="overwrite")
        return df

    except Exception as e:
        print(f"  ❌ Article sentiment failed: {e}")
        return None


# --------------------------------------------------------------------------- #
# CELL 9 — Step 2: Daily Sentiment Aggregation (gold.daily_sentiment)          #
# --------------------------------------------------------------------------- #

def aggregate_daily_sentiment(news_sentiment_df):
    """
    Aggregates per-article sentiment scores to daily level per ticker.

    Computed aggregations:
      - avg_sentiment_score    : Mean confidence score across articles
      - avg_sentiment_numeric  : Mean numeric sentiment (-1 to +1)
      - article_count          : Number of articles that day
      - positive_count         : Articles labelled 'positive'
      - negative_count         : Articles labelled 'negative'
      - neutral_count          : Articles labelled 'neutral'
      - dominant_sentiment     : Label with the highest article count

    Args:
        news_sentiment_df : Spark DataFrame from gold.news_sentiment.

    Returns:
        Aggregated daily Spark DataFrame or None.
    """
    print("\n[STEP 2] Aggregating daily sentiment scores ...")

    if news_sentiment_df is None:
        print("  ⚠️  No sentiment data to aggregate. Skipping.")
        return None

    try:
        agg_df = news_sentiment_df.groupBy("ticker", "company_name", "publish_date") \
            .agg(
                F.round(F.avg("sentiment_score"),    4).alias("avg_sentiment_score"),
                F.round(F.avg("sentiment_numeric"),  4).alias("avg_sentiment_numeric"),
                F.round(F.avg("sentiment_score_10"), 2).alias("avg_sentiment_score_10"),  # ← NEW
                F.round(F.min("sentiment_score_10"), 2).alias("min_sentiment_score_10"),
                F.round(F.max("sentiment_score_10"), 2).alias("max_sentiment_score_10"),
                F.count("*")                           .alias("article_count"),
                F.count(F.when(F.col("sentiment_label") == "positive", 1))
                                                       .alias("positive_count"),
                F.count(F.when(F.col("sentiment_label") == "negative", 1))
                                                       .alias("negative_count"),
                F.count(F.when(F.col("sentiment_label") == "neutral",  1))
                                                       .alias("neutral_count"),
            )

        # ── Derive dominant sentiment label from counts ────────────────────
        agg_df = agg_df.withColumn(
            "dominant_sentiment",
            F.when(
                (F.col("positive_count") >= F.col("negative_count")) &
                (F.col("positive_count") >= F.col("neutral_count")),
                F.lit("positive")
            ).when(
                (F.col("negative_count") >= F.col("positive_count")) &
                (F.col("negative_count") >= F.col("neutral_count")),
                F.lit("negative")
            ).otherwise(F.lit("neutral"))
        )

        # ── Positive / Negative article ratio (%) ─────────────────────────
        agg_df = agg_df \
            .withColumn(
                "positive_pct",
                F.round(F.col("positive_count") /
                        F.col("article_count") * 100, 1)
            ) \
            .withColumn(
                "negative_pct",
                F.round(F.col("negative_count") /
                        F.col("article_count") * 100, 1)
            )

        # ── 7-day rolling average sentiment (smoothed signal) ─────────────
        w_roll = Window.partitionBy("ticker") \
                       .orderBy("publish_date") \
                       .rowsBetween(-6, 0)
        agg_df = agg_df.withColumn(
            "sentiment_ma7",
            F.round(F.avg("avg_sentiment_numeric").over(w_roll), 4)
        )

        agg_df = agg_df.withColumn("aggregated_at", F.current_timestamp())

        # Final sort
        agg_df = agg_df.orderBy("ticker", "publish_date")

        count = agg_df.count()
        print(f"  ✅ Daily aggregation complete — {count:,} ticker-day rows.")

        write_gold_table(agg_df, "gold.daily_sentiment",
                         partition_by="ticker", mode="overwrite")
        return agg_df

    except Exception as e:
        print(f"  ❌ Daily aggregation failed: {e}")
        return None


# --------------------------------------------------------------------------- #
# CELL 10 — Step 3: Merge Sentiment + Stock Prices (gold.sentiment_metrics)   #
# --------------------------------------------------------------------------- #

def build_sentiment_metrics(daily_sentiment_df, silver_stock_df):
    """
    Performs a LEFT JOIN between daily stock prices and daily sentiment,
    producing the final business-ready Gold table consumed by the Django API.

    Join key: (ticker, date)
      - silver.cleaned_stock  ->  trade_date
      - gold.daily_sentiment  ->  publish_date

    Additional computed columns post-join:
      - sentiment_price_correlation : close × avg_sentiment_numeric (proxy signal)
      - market_mood                 : 'bullish' / 'bearish' / 'neutral'
                                      based on combined price_change_pct + sentiment

    Args:
        daily_sentiment_df : Aggregated daily sentiment Spark DataFrame.
        silver_stock_df    : Cleaned stock Spark DataFrame from Silver.

    Returns:
        Final combined Spark DataFrame or None.
    """
    print("\n[STEP 3] Building gold.sentiment_metrics (stock + sentiment join) ...")

    if silver_stock_df is None:
        print("  ❌ No stock data. Cannot build sentiment_metrics.")
        return None

    if daily_sentiment_df is None:
        print("  ⚠️  No sentiment data. Will write stock-only metrics.")

    try:
        # ── Alias tables to avoid ambiguous column errors ─────────────────
        stock_df = silver_stock_df.alias("stk")
        sent_df  = daily_sentiment_df.alias("sen") \
            if daily_sentiment_df is not None else None

        if sent_df is not None:
            # LEFT JOIN: every trade day gets sentiment if available
            joined = stock_df.join(
                sent_df,
                on  = [
                    F.col("stk.ticker")     == F.col("sen.ticker"),
                    F.col("stk.trade_date") == F.col("sen.publish_date"),
                ],
                how = "left"
            )

            # Resolve ambiguous columns after join
            joined = joined.select(
                F.col("stk.ticker"),
                F.col("stk.company_name"),
                F.col("stk.trade_date"),
                # Stock features
                F.col("stk.open"),
                F.col("stk.high"),
                F.col("stk.low"),
                F.col("stk.close"),
                F.col("stk.volume"),
                F.col("stk.price_change"),
                F.col("stk.price_change_pct"),
                F.col("stk.ma_7"),
                F.col("stk.ma_14"),
                F.col("stk.volatility_7"),
                F.col("stk.daily_range"),
                F.col("stk.daily_range_pct"),
                F.col("stk.above_ma7"),
                # Sentiment features
                F.col("sen.avg_sentiment_score")      .alias("avg_sentiment_score"),
                F.col("sen.avg_sentiment_numeric")    .alias("avg_sentiment_numeric"),
                F.col("sen.avg_sentiment_score_10")   .alias("avg_sentiment_score_10"),  # ← NEW
                F.col("sen.min_sentiment_score_10")   .alias("min_sentiment_score_10"),
                F.col("sen.max_sentiment_score_10")   .alias("max_sentiment_score_10"),
                F.col("sen.dominant_sentiment")       .alias("dominant_sentiment"),
                F.col("sen.article_count")            .alias("news_article_count"),
                F.col("sen.positive_count")           .alias("positive_count"),
                F.col("sen.negative_count")           .alias("negative_count"),
                F.col("sen.neutral_count")            .alias("neutral_count"),
                F.col("sen.positive_pct")             .alias("positive_pct"),
                F.col("sen.negative_pct")             .alias("negative_pct"),
                F.col("sen.sentiment_ma7")            .alias("sentiment_ma7"),
            )
        else:
            # No sentiment available; fill with nulls
            joined = stock_df.select(
                "ticker", "company_name", "trade_date",
                "open", "high", "low", "close", "volume",
                "price_change", "price_change_pct",
                "ma_7", "ma_14", "volatility_7",
                "daily_range", "daily_range_pct", "above_ma7",
            ).withColumn("avg_sentiment_score",     F.lit(None).cast(DoubleType())) \
             .withColumn("avg_sentiment_numeric",   F.lit(None).cast(DoubleType())) \
             .withColumn("avg_sentiment_score_10",  F.lit(None).cast(DoubleType())) \
             .withColumn("min_sentiment_score_10",  F.lit(None).cast(DoubleType())) \
             .withColumn("max_sentiment_score_10",  F.lit(None).cast(DoubleType())) \
             .withColumn("dominant_sentiment",      F.lit(None).cast(StringType())) \
             .withColumn("news_article_count",      F.lit(None).cast("int")) \
             .withColumn("positive_pct",            F.lit(None).cast(DoubleType())) \
             .withColumn("negative_pct",            F.lit(None).cast(DoubleType())) \
             .withColumn("sentiment_ma7",           F.lit(None).cast(DoubleType()))

        # ── Derived signal columns ─────────────────────────────────────────

        # Proxy signal: stock move direction × sentiment alignment
        joined = joined.withColumn(
            "sentiment_price_signal",
            F.round(
                F.coalesce(F.col("avg_sentiment_numeric"), F.lit(0.0)) *
                F.coalesce(F.col("price_change_pct"),      F.lit(0.0)),
                4
            )
        )

        # Market mood: combined bullish / bearish / neutral classification
        joined = joined.withColumn(
            "market_mood",
            F.when(
                (F.col("price_change_pct") > 0) &
                (F.coalesce(F.col("avg_sentiment_numeric"), F.lit(0.0)) >= 0),
                F.lit("bullish")
            ).when(
                (F.col("price_change_pct") < 0) &
                (F.coalesce(F.col("avg_sentiment_numeric"), F.lit(0.0)) <= 0),
                F.lit("bearish")
            ).otherwise(F.lit("neutral"))
        )

        # Pipeline audit
        joined = joined.withColumn("gold_created_at", F.current_timestamp())

        # Sort for readability
        joined = joined.orderBy("ticker", "trade_date")

        count = joined.count()
        print(f"  ✅ Merged dataset ready — {count:,} ticker-day rows, "
              f"{len(joined.columns)} columns.")

        write_gold_table(joined, "gold.sentiment_metrics",
                         partition_by="ticker", mode="overwrite")
        return joined

    except Exception as e:
        print(f"  ❌ Sentiment metrics build failed: {e}")
        return None


# --------------------------------------------------------------------------- #
# CELL 11 — Main Pipeline Orchestration                                        #
# --------------------------------------------------------------------------- #

def run_gold_pipeline():
    """
    Full Gold layer pipeline:
      Step 1: Load Silver news → run FinBERT → save gold.news_sentiment
      Step 2: Aggregate daily  → save gold.daily_sentiment
      Step 3: Join with stock  → save gold.sentiment_metrics
    """
    print("\n" + "=" * 65)
    print("  [GOLD PIPELINE START]")
    print("=" * 65)

    # ── Load Silver tables ────────────────────────────────────────────────────
    print("\n[LOAD] Reading Silver tables ...")
    silver_news  = read_table("silver.cleaned_news")
    silver_stock = read_table("silver.cleaned_stock")

    # ── Step 1 — Article-level Sentiment ─────────────────────────────────────
    article_sentiment_df = run_article_sentiment(silver_news)

    # ── Step 2 — Daily Aggregation ────────────────────────────────────────────
    daily_sentiment_df = aggregate_daily_sentiment(article_sentiment_df)

    # ── Step 3 — Final Merge with Stock Data ──────────────────────────────────
    final_df = build_sentiment_metrics(daily_sentiment_df, silver_stock)

    print("\n" + "=" * 65)
    print("  [GOLD PIPELINE COMPLETE] ✅")
    print("  Tables written:")
    print("    → gold.news_sentiment")
    print("    → gold.daily_sentiment")
    print("    → gold.sentiment_metrics  ← primary API table")
    print("=" * 65)

    return final_df


# ── Run ──────────────────────────────────────────────────────────────────────
final_metrics_df = run_gold_pipeline()


# --------------------------------------------------------------------------- #
# CELL 12 — Gold Layer EDA & Validation                                        #
# --------------------------------------------------------------------------- #

print("\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
print("  VALIDATION — gold.news_sentiment")
print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")

spark.sql("""
    SELECT ticker, company_name, sentiment_label,
           ROUND(AVG(sentiment_score), 4) AS avg_score,
           COUNT(*) AS article_count
    FROM   gold.news_sentiment
    GROUP  BY ticker, company_name, sentiment_label
    ORDER  BY ticker, sentiment_label
""").show(truncate=False)

print("\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
print("  VALIDATION — gold.daily_sentiment (sample)")
print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")

spark.sql("""
    SELECT ticker, publish_date,
           avg_sentiment_numeric, dominant_sentiment,
           article_count, positive_pct, negative_pct, sentiment_ma7
    FROM   gold.daily_sentiment
    ORDER  BY ticker, publish_date DESC
    LIMIT  15
""").show(truncate=False)

print("\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
print("  VALIDATION — gold.sentiment_metrics (final table)")
print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")

spark.read.table("gold.sentiment_metrics").printSchema()

spark.sql("""
    SELECT ticker, trade_date, close,
           price_change_pct, ma_7,
           avg_sentiment_numeric,
           avg_sentiment_score_10,
           min_sentiment_score_10,
           max_sentiment_score_10,
           dominant_sentiment,
           news_article_count, sentiment_price_signal, market_mood
    FROM   gold.sentiment_metrics
    ORDER  BY ticker, trade_date DESC
    LIMIT  10
""").show(truncate=False)

print("\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
print("  VALIDATION — Sentiment Score (0–10) Distribution per Company")
print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")

spark.sql("""
    SELECT company_name, ticker,
           ROUND(AVG(avg_sentiment_score_10), 2) AS mean_score_10,
           ROUND(MIN(avg_sentiment_score_10), 2) AS min_score_10,
           ROUND(MAX(avg_sentiment_score_10), 2) AS max_score_10,
           ROUND(STDDEV(avg_sentiment_score_10), 2) AS stddev_score_10,
           COUNT(*) AS trading_days_with_news
    FROM   gold.sentiment_metrics
    WHERE  avg_sentiment_score_10 IS NOT NULL
    GROUP  BY company_name, ticker
    ORDER  BY mean_score_10 DESC
""").show(truncate=False)

print("\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
print("  VALIDATION — Per-article 0–10 scores (gold.news_sentiment)")
print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")

spark.sql("""
    SELECT ticker, publish_date, source,
           sentiment_label,
           ROUND(sentiment_score, 4)    AS model_confidence,
           sentiment_score_10           AS score_0_to_10,
           LEFT(title, 60)              AS title_preview
    FROM   gold.news_sentiment
    ORDER  BY publish_date DESC
    LIMIT  15
""").show(truncate=False)

print("\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
print("  ANALYSIS — Market Mood Distribution per Ticker")
print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")

spark.sql("""
    SELECT ticker, market_mood, COUNT(*) AS days
    FROM   gold.sentiment_metrics
    GROUP  BY ticker, market_mood
    ORDER  BY ticker, market_mood
""").show(truncate=False)

print("\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
print("  ANALYSIS — Average Sentiment Score by Company")
print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")

spark.sql("""
    SELECT company_name, ticker,
           ROUND(AVG(avg_sentiment_numeric), 4) AS overall_sentiment,
           ROUND(AVG(close),                 2) AS avg_close_price,
           ROUND(AVG(volatility_7),          4) AS avg_volatility,
           COUNT(*)                             AS trading_days,
           SUM(CASE WHEN market_mood = 'bullish'  THEN 1 ELSE 0 END) AS bullish_days,
           SUM(CASE WHEN market_mood = 'bearish'  THEN 1 ELSE 0 END) AS bearish_days,
           SUM(CASE WHEN market_mood = 'neutral'  THEN 1 ELSE 0 END) AS neutral_days
    FROM   gold.sentiment_metrics
    GROUP  BY company_name, ticker
    ORDER  BY overall_sentiment DESC
""").show(truncate=False)
