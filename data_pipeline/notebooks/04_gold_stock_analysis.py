# =============================================================================
# NOTEBOOK: 04_gold_stock_analysis.py
# LAYER   : Gold (Final Business Analytics Layer)
# PURPOSE : Combine stock price data and sentiment scores to produce a
#           company-level summary dataset with trend and risk classification.
#
# READS FROM:
#   - gold.sentiment_metrics   (joined stock + daily sentiment from notebook 03)
#   - silver.cleaned_stock     (fallback if sentiment_metrics unavailable)
#
# WRITES TO:
#   - gold.stock_analysis      (one row per company — final API/dashboard dataset)
#
# COLUMNS IN gold.stock_analysis:
#   company_name          : Human-readable company name
#   ticker                : NSE ticker symbol
#   avg_sentiment_score   : Average 0–10 sentiment score over the period
#   sentiment_label       : 'Positive' / 'Neutral' / 'Negative'  (from score)
#   current_price         : Most recent closing price (INR)
#   start_price           : Earliest closing price in the window
#   price_change_pct      : Overall % change across the analysis window
#   trend                 : 'Uptrend' / 'Downtrend' / 'Sideways'
#   trend_strength        : 'Strong' / 'Moderate' / 'Weak'
#   avg_volatility        : Mean 7-day rolling volatility
#   max_volatility        : Peak 7-day volatility (worst day)
#   risk_level            : 'High' / 'Medium' / 'Low'
#   risk_score            : Composite 0–10 numeric risk (10 = highest risk)
#   total_news_articles   : Total news articles in the window
#   bullish_days          : Count of days with market_mood = 'bullish'
#   bearish_days          : Count of days with market_mood = 'bearish'
#   analysis_from         : Start date of analysis window
#   analysis_to           : End date of analysis window
#   last_updated          : Pipeline run timestamp
# =============================================================================


# --------------------------------------------------------------------------- #
# CELL 1 — Imports & Spark Session                                             #
# --------------------------------------------------------------------------- #

from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType, StructField,
    StringType, DoubleType, IntegerType, DateType, TimestampType
)

# ── Spark Session ──────────────────────────────────────────────────────────────
spark = SparkSession.builder \
    .appName("GoldStockAnalysis_IndianAutoStocks") \
    .getOrCreate()

spark.conf.set("spark.sql.extensions",   "io.delta.sql.DeltaSparkSessionExtension")
spark.conf.set(
    "spark.sql.catalog.spark_catalog",
    "org.apache.spark.sql.delta.catalog.DeltaCatalog"
)

print("=" * 65)
print("  GOLD STOCK ANALYSIS — Indian Automobile Companies")
print("=" * 65)
print(f"[INIT] Spark version : {spark.version}")

spark.sql("CREATE DATABASE IF NOT EXISTS gold")
print("[INIT] gold database ready.\n")


# --------------------------------------------------------------------------- #
# CELL 2 — Configuration                                                       #
# --------------------------------------------------------------------------- #

# ── Trend classification thresholds ───────────────────────────────────────────
# price_change_pct (overall window) threshold
TREND_UP_THRESHOLD   =  2.0   # > +2%  → Uptrend
TREND_DOWN_THRESHOLD = -2.0   # < -2%  → Downtrend
                               # else  → Sideways

# Trend strength based on absolute magnitude of price_change_pct
TREND_STRONG_THRESHOLD   = 10.0   # |pct| > 10% → Strong
TREND_MODERATE_THRESHOLD =  4.0   # |pct| > 4%  → Moderate; else Weak

# ── Volatility thresholds (in INR — 7-day rolling std dev of close price) ────
VOLATILITY_HIGH_THRESHOLD   = 50.0   # avg_volatility > ₹50   → High
VOLATILITY_MEDIUM_THRESHOLD = 20.0   # avg_volatility > ₹20   → Medium; else Low

# ── Sentiment score thresholds (0–10 scale) ──────────────────────────────────
SENTIMENT_POSITIVE_THRESHOLD = 7.0   # avg_score >= 7 → Positive
SENTIMENT_NEGATIVE_THRESHOLD = 4.0   # avg_score <  4 → Negative; else Neutral

print(f"[CONFIG] Trend up threshold  : > {TREND_UP_THRESHOLD}%")
print(f"[CONFIG] Trend dn threshold  : < {TREND_DOWN_THRESHOLD}%")
print(f"[CONFIG] Volatility HIGH     : > ₹{VOLATILITY_HIGH_THRESHOLD}")
print(f"[CONFIG] Volatility MEDIUM   : > ₹{VOLATILITY_MEDIUM_THRESHOLD}")
print(f"[CONFIG] Sentiment POSITIVE  : >= {SENTIMENT_POSITIVE_THRESHOLD}")
print(f"[CONFIG] Sentiment NEGATIVE  : <  {SENTIMENT_NEGATIVE_THRESHOLD}")


# --------------------------------------------------------------------------- #
# CELL 3 — Helpers: Safe Reader & Writer                                       #
# --------------------------------------------------------------------------- #

def read_table(table_name: str):
    """
    Reads a Gold/Silver Delta table, logs row/col counts.
    Returns Spark DataFrame or None if unavailable.
    """
    try:
        df   = spark.read.table(table_name)
        rows = df.count()
        if rows == 0:
            print(f"  [READ] ⚠️  '{table_name}' is empty. Skipping.")
            return None
        print(f"  [READ] ✅ '{table_name}' — {rows:,} rows × {len(df.columns)} cols.")
        return df
    except Exception as e:
        print(f"  [READ] ❌ Could not read '{table_name}': {e}")
        return None


def write_gold_table(df, table_name: str,
                     partition_by: str = None,
                     mode: str = "overwrite") -> bool:
    """
    Writes a Spark DataFrame to a Gold Delta table.
    Returns True on success, False on failure.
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
        print(f"  [WRITE] ✅ '{table_name}' — {saved:,} rows saved.")
        return True
    except Exception as e:
        print(f"  [WRITE] ❌ Failed to write '{table_name}': {e}")
        return False


# --------------------------------------------------------------------------- #
# CELL 4 — Step 1: Aggregate Stock Metrics per Company                         #
# --------------------------------------------------------------------------- #

def aggregate_stock_metrics(df):
    """
    Computes company-level stock price aggregations from gold.sentiment_metrics:

    Metrics computed:
      - current_price   : Latest close price (max trade_date per ticker)
      - start_price     : Earliest close price (min trade_date)
      - price_change_pct: (current - start) / start × 100
      - avg_close       : Mean close across all trading days
      - avg_volatility  : Mean of volatility_7 across all days
      - max_volatility  : Peak volatility in the analysis window
      - trading_days    : Total days with price data
      - bullish_days    : Days where market_mood = 'bullish'
      - bearish_days    : Days where market_mood = 'bearish'
      - analysis_from   : Earliest trade_date
      - analysis_to     : Latest trade_date

    Args:
        df : Spark DataFrame from gold.sentiment_metrics.

    Returns:
        Company-level aggregated Spark DataFrame.
    """
    print("\n[STEP 1] Aggregating stock metrics per company ...")

    # ── Window to get current (latest) and start (earliest) close price ──────
    w_latest  = Window.partitionBy("ticker").orderBy(F.desc("trade_date"))
    w_earliest = Window.partitionBy("ticker").orderBy(F.asc("trade_date"))

    # Tag rows as first/last
    df = df \
        .withColumn("_latest_rank",   F.row_number().over(w_latest)) \
        .withColumn("_earliest_rank", F.row_number().over(w_earliest))

    # Extract current and start prices
    current_df = df.filter(F.col("_latest_rank")   == 1) \
                   .select("ticker", F.col("close").alias("current_price"))

    start_df   = df.filter(F.col("_earliest_rank") == 1) \
                   .select("ticker", F.col("close").alias("start_price"))

    # ── Main aggregation ──────────────────────────────────────────────────────
    agg = df.groupBy("ticker", "company_name").agg(
        F.count("trade_date")                           .alias("trading_days"),
        F.round(F.avg("close"),         2)              .alias("avg_close"),
        F.round(F.avg("volatility_7"),  4)              .alias("avg_volatility"),
        F.round(F.max("volatility_7"),  4)              .alias("max_volatility"),
        F.min("trade_date")                             .alias("analysis_from"),
        F.max("trade_date")                             .alias("analysis_to"),
        # Market mood counts
        F.count(F.when(F.col("market_mood") == "bullish", 1)) .alias("bullish_days"),
        F.count(F.when(F.col("market_mood") == "bearish", 1)) .alias("bearish_days"),
        F.count(F.when(F.col("market_mood") == "neutral", 1)) .alias("neutral_days"),
        # News stats
        F.sum(F.coalesce("news_article_count", F.lit(0))) .alias("total_news_articles"),
    )

    # ── Join current and start prices ─────────────────────────────────────────
    agg = agg.join(current_df, on="ticker", how="left") \
             .join(start_df,   on="ticker", how="left")

    # ── Overall price change % across the analysis window ────────────────────
    agg = agg.withColumn(
        "price_change_pct",
        F.round(
            ((F.col("current_price") - F.col("start_price")) /
              F.col("start_price")) * 100, 2
        )
    )

    count = agg.count()
    print(f"  ✅ Stock aggregation done — {count} companies.")
    return agg


# --------------------------------------------------------------------------- #
# CELL 5 — Step 2: Aggregate Sentiment Metrics per Company                     #
# --------------------------------------------------------------------------- #

def aggregate_sentiment_metrics(df):
    """
    Computes company-level sentiment aggregations:

      - avg_sentiment_score_10 : Mean 0–10 score across all trading days
      - min_sentiment_score_10 : Lowest daily sentiment score (worst news day)
      - max_sentiment_score_10 : Highest daily sentiment score (best news day)
      - avg_sentiment_numeric  : Mean numeric sentiment (-1 to +1)
      - positive_days          : Count of days avg_sentiment_numeric > 0
      - negative_days          : Count of days avg_sentiment_numeric < 0

    Args:
        df : Spark DataFrame from gold.sentiment_metrics (daily level).

    Returns:
        Company-level sentiment Spark DataFrame; null-safe (no sentiment = 5.0).
    """
    print("\n[STEP 2] Aggregating sentiment metrics per company ...")

    # Fill null sentiment scores with 5.0 (neutral mid-point) for companies
    # with no news coverage — avoids skewing aggregations.
    df = df.withColumn(
        "avg_sentiment_score_10",
        F.coalesce(F.col("avg_sentiment_score_10"), F.lit(5.0))
    ).withColumn(
        "avg_sentiment_numeric",
        F.coalesce(F.col("avg_sentiment_numeric"), F.lit(0.0))
    )

    sent_agg = df.groupBy("ticker", "company_name").agg(
        F.round(F.avg("avg_sentiment_score_10"),  2)  .alias("avg_sentiment_score"),
        F.round(F.min("avg_sentiment_score_10"),  2)  .alias("min_sentiment_score"),
        F.round(F.max("avg_sentiment_score_10"),  2)  .alias("max_sentiment_score"),
        F.round(F.avg("avg_sentiment_numeric"),   4)  .alias("avg_sentiment_numeric"),

        # Days where news was net-positive / net-negative
        F.count(F.when(F.col("avg_sentiment_numeric") > 0,  1)) .alias("positive_news_days"),
        F.count(F.when(F.col("avg_sentiment_numeric") < 0,  1)) .alias("negative_news_days"),
        F.count(F.when(F.col("avg_sentiment_numeric") == 0, 1)) .alias("neutral_news_days"),
    )

    print(f"  ✅ Sentiment aggregation done — {sent_agg.count()} companies.")
    return sent_agg


# --------------------------------------------------------------------------- #
# CELL 6 — Step 3: Classify Trend                                              #
# --------------------------------------------------------------------------- #

def apply_trend_classification(df):
    """
    Derives 'trend' and 'trend_strength' columns from price_change_pct.

    Trend:
      price_change_pct > +TREND_UP_THRESHOLD    → 'Uptrend'
      price_change_pct < TREND_DOWN_THRESHOLD   → 'Downtrend'
      else                                       → 'Sideways'

    Trend Strength (from absolute % change):
      |pct| > TREND_STRONG_THRESHOLD   → 'Strong'
      |pct| > TREND_MODERATE_THRESHOLD → 'Moderate'
      else                             → 'Weak'

    Args:
        df : Company-level Spark DataFrame (must have price_change_pct).

    Returns:
        DataFrame with 'trend' and 'trend_strength' columns added.
    """
    print("\n[STEP 3] Classifying price trend ...")

    df = df.withColumn(
        "trend",
        F.when(F.col("price_change_pct") >  TREND_UP_THRESHOLD,   F.lit("Uptrend"))
         .when(F.col("price_change_pct") <  TREND_DOWN_THRESHOLD,  F.lit("Downtrend"))
         .otherwise(F.lit("Sideways"))
    )

    df = df.withColumn(
        "trend_strength",
        F.when(
            F.abs(F.col("price_change_pct")) > TREND_STRONG_THRESHOLD,
            F.lit("Strong")
        ).when(
            F.abs(F.col("price_change_pct")) > TREND_MODERATE_THRESHOLD,
            F.lit("Moderate")
        ).otherwise(F.lit("Weak"))
    )

    print("  ✅ Trend classification done.")
    return df


# --------------------------------------------------------------------------- #
# CELL 7 — Step 4: Classify Sentiment Label                                    #
# --------------------------------------------------------------------------- #

def apply_sentiment_label(df):
    """
    Converts avg_sentiment_score (0–10) into a human-readable label.

    Score range:
      >= SENTIMENT_POSITIVE_THRESHOLD (7.0) → 'Positive'
      <  SENTIMENT_NEGATIVE_THRESHOLD (4.0) → 'Negative'
      else                                  → 'Neutral'

    Args:
        df : Company-level DataFrame (must have avg_sentiment_score).

    Returns:
        DataFrame with 'sentiment_label' column added.
    """
    print("\n[STEP 4] Deriving sentiment label from 0–10 score ...")

    df = df.withColumn(
        "sentiment_label",
        F.when(F.col("avg_sentiment_score") >= SENTIMENT_POSITIVE_THRESHOLD,
               F.lit("Positive"))
         .when(F.col("avg_sentiment_score") <  SENTIMENT_NEGATIVE_THRESHOLD,
               F.lit("Negative"))
         .otherwise(F.lit("Neutral"))
    )

    print("  ✅ Sentiment labels applied.")
    return df


# --------------------------------------------------------------------------- #
# CELL 8 — Step 5: Classify Risk Level                                         #
# --------------------------------------------------------------------------- #

def apply_risk_classification(df):
    """
    Computes 'risk_level' and 'risk_score' (0–10) based on a combination of:

      Factor 1 — Volatility:     avg_volatility vs thresholds
      Factor 2 — Sentiment:      negative_news_days ratio
      Factor 3 — Price trend:    Downtrend = higher risk

    Risk Score Formula (weights):
      volatility_component  = (avg_volatility / max_possible_vol) × 4   [0–4]
      sentiment_component   = (1 - avg_sentiment_score/10) × 3          [0–3]
      trend_component       = 3 if Downtrend else 1 if Sideways else 0  [0–3]
      risk_score (raw)      = sum of components, clamped to [0–10]

    Risk Level from risk_score:
      >= 6.5  → 'High'
      >= 3.5  → 'Medium'
      else    → 'Low'

    Args:
        df : Company-level DataFrame with avg_volatility, avg_sentiment_score,
             and trend columns present.

    Returns:
        DataFrame with 'risk_score' and 'risk_level' columns added.
    """
    print("\n[STEP 5] Computing risk level and risk score ...")

    # Assume max possible 7-day vol for Indian auto stocks ≈ ₹200
    MAX_VOL = 200.0

    # ── Component 1: Volatility (0–4 range) ──────────────────────────────────
    df = df.withColumn(
        "_vol_component",
        F.round(
            F.least(F.col("avg_volatility") / MAX_VOL, F.lit(1.0)) * 4.0,
            4
        )
    )

    # ── Component 2: Negative Sentiment (0–3 range) ───────────────────────────
    # (10 - avg_score) / 10 linearly maps worst sentiment to 3 points
    df = df.withColumn(
        "_sent_component",
        F.round(
            ((10.0 - F.col("avg_sentiment_score")) / 10.0) * 3.0,
            4
        )
    )

    # ── Component 3: Price Trend Direction (0–3) ──────────────────────────────
    df = df.withColumn(
        "_trend_component",
        F.when(F.col("trend") == "Downtrend", F.lit(3.0))
         .when(F.col("trend") == "Sideways",  F.lit(1.0))
         .otherwise(F.lit(0.0))          # Uptrend = low risk contribution
    )

    # ── Composite Risk Score (clamped 0–10) ───────────────────────────────────
    df = df.withColumn(
        "risk_score",
        F.round(
            F.least(
                F.col("_vol_component") +
                F.col("_sent_component") +
                F.col("_trend_component"),
                F.lit(10.0)
            ),
            2
        )
    )

    # ── Risk Level from risk_score ────────────────────────────────────────────
    df = df.withColumn(
        "risk_level",
        F.when(F.col("risk_score") >= 6.5, F.lit("High"))
         .when(F.col("risk_score") >= 3.5, F.lit("Medium"))
         .otherwise(F.lit("Low"))
    )

    # Drop helper columns
    df = df.drop("_vol_component", "_sent_component", "_trend_component")

    print("  ✅ Risk classification done.")
    return df


# --------------------------------------------------------------------------- #
# CELL 9 — Step 6: Combine & Finalize gold.stock_analysis                     #
# --------------------------------------------------------------------------- #

def build_stock_analysis(sentiment_metrics_df):
    """
    Orchestrates all aggregation and classification steps:
      1. Aggregate stock metrics
      2. Aggregate sentiment metrics
      3. Join both aggregations on ticker
      4. Classify trend
      5. Classify sentiment label
      6. Classify risk
      7. Select final canonical columns

    Args:
        sentiment_metrics_df : Spark DataFrame from gold.sentiment_metrics.

    Returns:
        Final Spark DataFrame for gold.stock_analysis or None on failure.
    """
    print("\n[BUILD] Constructing gold.stock_analysis ...")

    try:
        # ── Step 1 & 2: Aggregations ──────────────────────────────────────────
        stock_agg = aggregate_stock_metrics(sentiment_metrics_df)
        sent_agg  = aggregate_sentiment_metrics(sentiment_metrics_df)

        # ── Step 3: Join aggregations on ticker ───────────────────────────────
        # Both have (ticker, company_name) — join only on ticker to avoid dup
        merged = stock_agg.alias("stk").join(
            sent_agg.alias("sen").drop("company_name"),
            on  = "ticker",
            how = "left"
        )

        # ── Step 4: Trend classification ──────────────────────────────────────
        merged = apply_trend_classification(merged)

        # ── Step 5: Sentiment label ───────────────────────────────────────────
        merged = apply_sentiment_label(merged)

        # ── Step 6: Risk classification ───────────────────────────────────────
        merged = apply_risk_classification(merged)

        # ── Step 7: Add pipeline audit ────────────────────────────────────────
        merged = merged.withColumn("last_updated", F.current_timestamp())

        # ── Step 8: Final column selection in canonical order ─────────────────
        final = merged.select(
            # Identity
            F.col("company_name"),
            F.col("ticker"),

            # Sentiment
            F.col("avg_sentiment_score")          .alias("avg_sentiment_score"),
            F.col("min_sentiment_score"),
            F.col("max_sentiment_score"),
            F.col("avg_sentiment_numeric"),
            F.col("sentiment_label"),
            F.col("positive_news_days"),
            F.col("negative_news_days"),
            F.col("neutral_news_days"),

            # Price
            F.col("start_price"),
            F.col("current_price"),
            F.col("avg_close"),
            F.col("price_change_pct"),

            # Trend
            F.col("trend"),
            F.col("trend_strength"),

            # Volatility & Risk
            F.col("avg_volatility"),
            F.col("max_volatility"),
            F.col("risk_score"),
            F.col("risk_level"),

            # Engagement & Volume
            F.col("total_news_articles"),
            F.col("trading_days"),
            F.col("bullish_days"),
            F.col("bearish_days"),
            F.col("neutral_days"),

            # Window
            F.col("analysis_from"),
            F.col("analysis_to"),
            F.col("last_updated"),
        )

        # Sort by risk_score descending (most critical at top)
        final = final.orderBy(F.desc("risk_score"))

        count = final.count()
        print(f"\n  ✅ gold.stock_analysis built — {count} companies, "
              f"{len(final.columns)} columns.")
        return final

    except Exception as e:
        print(f"\n  ❌ build_stock_analysis failed: {e}")
        import traceback
        traceback.print_exc()
        return None


# --------------------------------------------------------------------------- #
# CELL 10 — Main Pipeline Run                                                  #
# --------------------------------------------------------------------------- #

def run_gold_analysis_pipeline():
    """
    Entry point for the Gold Stock Analysis pipeline.
    Reads gold.sentiment_metrics, builds gold.stock_analysis.
    """
    print("\n" + "=" * 65)
    print("  [GOLD ANALYSIS PIPELINE START]")
    print("=" * 65)

    # ── Load the primary Gold source table ────────────────────────────────────
    print("\n[LOAD] Reading gold.sentiment_metrics ...")
    metrics_df = read_table("gold.sentiment_metrics")

    if metrics_df is None:
        print("\n❌ Cannot proceed — gold.sentiment_metrics not available.")
        print("   Please run notebook 03_sentiment_gold.py first.")
        return None

    # ── Build and save gold.stock_analysis ───────────────────────────────────
    analysis_df = build_stock_analysis(metrics_df)

    if analysis_df:
        print("\n[WRITE] Saving to gold.stock_analysis ...")
        write_gold_table(analysis_df, "gold.stock_analysis",
                         partition_by=None, mode="overwrite")

    print("\n" + "=" * 65)
    print("  [GOLD ANALYSIS PIPELINE COMPLETE] ✅")
    print("  Table: gold.stock_analysis")
    print("=" * 65)

    return analysis_df


# ── Run ───────────────────────────────────────────────────────────────────────
analysis_df = run_gold_analysis_pipeline()


# --------------------------------------------------------------------------- #
# CELL 11 — Full Validation & Business Insights                                #
# --------------------------------------------------------------------------- #

print("\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
print("  SCHEMA — gold.stock_analysis")
print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
spark.read.table("gold.stock_analysis").printSchema()

print("\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
print("  COMPANY OVERVIEW — Sentiment + Trend + Risk")
print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
spark.sql("""
    SELECT company_name, ticker,
           avg_sentiment_score,
           sentiment_label,
           trend,
           trend_strength,
           risk_level,
           risk_score
    FROM   gold.stock_analysis
    ORDER  BY risk_score DESC
""").show(truncate=False)

print("\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
print("  PRICE MOVEMENT SUMMARY")
print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
spark.sql("""
    SELECT company_name, ticker,
           start_price          AS price_90d_ago,
           current_price        AS price_today,
           price_change_pct     AS change_pct,
           avg_volatility,
           max_volatility,
           analysis_from,
           analysis_to
    FROM   gold.stock_analysis
    ORDER  BY price_change_pct DESC
""").show(truncate=False)

print("\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
print("  MARKET MOOD SUMMARY")
print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
spark.sql("""
    SELECT company_name,
           bullish_days,
           bearish_days,
           neutral_days,
           trading_days,
           ROUND(bullish_days / trading_days * 100, 1) AS bullish_pct,
           total_news_articles
    FROM   gold.stock_analysis
    ORDER  BY bullish_pct DESC
""").show(truncate=False)

print("\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
print("  RISK LEADERBOARD (Highest → Lowest)")
print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
spark.sql("""
    SELECT RANK() OVER (ORDER BY risk_score DESC) AS risk_rank,
           company_name, ticker,
           risk_level, risk_score,
           avg_volatility,
           avg_sentiment_score,
           trend
    FROM   gold.stock_analysis
""").show(truncate=False)

print("\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
print("  SENTIMENT COVERAGE")
print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
spark.sql("""
    SELECT company_name,
           avg_sentiment_score,
           min_sentiment_score,
           max_sentiment_score,
           sentiment_label,
           positive_news_days,
           negative_news_days,
           neutral_news_days,
           total_news_articles
    FROM   gold.stock_analysis
    ORDER  BY avg_sentiment_score DESC
""").show(truncate=False)
