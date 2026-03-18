# =============================================================================
# NOTEBOOK: 02_process_silver.py
# LAYER   : Silver (Cleaning, Feature Engineering & EDA)
# PURPOSE : Read raw Bronze Delta tables → clean → engineer features →
#           run EDA → write into Silver Delta tables.
#
# READS FROM:
#   - bronze.stock_data
#   - bronze.news_data
#
# WRITES TO:
#   - silver.cleaned_stock   (OHLCV + price_change_pct + moving_avg + volatility)
#   - silver.cleaned_news    (cleaned, normalised, typed news articles)
#
# FEATURE ENGINEERING (Stock):
#   - price_change_pct  : Daily % change in closing price
#   - ma_7 / ma_14      : 7-day and 14-day simple moving averages
#   - volatility_7      : 7-day rolling standard deviation of close price
#   - daily_range       : High - Low per day
#   - daily_range_pct   : daily_range / open * 100
#
# EDA (inline with Spark):
#   - Summary statistics per company
#   - Price trend analysis (monthly avg close)
#   - News volume per company per week
#   - Null/missing value audit
# =============================================================================


# --------------------------------------------------------------------------- #
# CELL 1 — Install Dependencies (Databricks magic command)                     #
# --------------------------------------------------------------------------- #
# %pip install tabulate   # optional: for pretty-print EDA tables


# --------------------------------------------------------------------------- #
# CELL 2 — Imports & Spark Session                                             #
# --------------------------------------------------------------------------- #

from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import (
    DateType, TimestampType, DoubleType, LongType, StringType
)

# ── Spark Session ─────────────────────────────────────────────────────────────
spark = SparkSession.builder \
    .appName("SilverProcessing_IndianAutoStocks") \
    .getOrCreate()

spark.conf.set("spark.sql.extensions",   "io.delta.sql.DeltaSparkSessionExtension")
spark.conf.set(
    "spark.sql.catalog.spark_catalog",
    "org.apache.spark.sql.delta.catalog.DeltaCatalog"
)

print("=" * 65)
print("  SILVER PROCESSING PIPELINE — Indian Automobile Stocks")
print("=" * 65)
print(f"[INIT] Spark version : {spark.version}")
print(f"[INIT] App name      : {spark.sparkContext.appName}")

# ── Ensure Silver database exists ─────────────────────────────────────────────
spark.sql("CREATE DATABASE IF NOT EXISTS silver")
print("[INIT] silver database ready.\n")


# --------------------------------------------------------------------------- #
# CELL 3 — Helper: Safe Bronze Table Reader                                    #
# --------------------------------------------------------------------------- #

def read_bronze_table(table_name: str):
    """
    Safely reads a Bronze Delta table into a Spark DataFrame.
    Prints row / column counts for visibility.

    Returns:
        Spark DataFrame or None if unavailable / empty.
    """
    try:
        df    = spark.read.table(table_name)
        rows  = df.count()
        cols  = len(df.columns)

        if rows == 0:
            print(f"  [READ] ⚠️  '{table_name}' is empty (0 rows). Skipping.")
            return None

        print(f"  [READ] ✅ '{table_name}' loaded — {rows:,} rows × {cols} cols.")
        return df
    except Exception as e:
        print(f"  [READ] ❌ Could not read '{table_name}': {e}")
        return None


# --------------------------------------------------------------------------- #
# CELL 4 — Helper: Safe Silver Table Writer                                    #
# --------------------------------------------------------------------------- #

def write_silver_table(df, table_name: str,
                        partition_by: str = None,
                        mode: str = "overwrite") -> bool:
    """
    Writes a Spark DataFrame to a managed Silver Delta table.

    Args:
        df           : Cleaned / enriched Spark DataFrame.
        table_name   : Full target table name (e.g. 'silver.cleaned_stock').
        partition_by : Optional partition column name.
        mode         : 'overwrite' (default) for daily full refresh.

    Returns:
        True on success, False on failure.
    """
    if df is None or df.rdd.isEmpty():
        print(f"  [WRITE] ⚠️  No data to write for '{table_name}'. Skipping.")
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
        print(f"  [WRITE] ✅ '{table_name}' → {saved:,} rows saved (partition={partition_by}).")
        return True

    except Exception as e:
        print(f"  [WRITE] ❌ Failed to write '{table_name}': {e}")
        return False


# --------------------------------------------------------------------------- #
# CELL 5 — Null Value Audit Helper                                             #
# --------------------------------------------------------------------------- #

def audit_nulls(df, label: str):
    """
    Prints a per-column null count for quick data quality inspection.

    Args:
        df    : Spark DataFrame to audit.
        label : Label to display in output header.
    """
    print(f"\n  [AUDIT] Null counts — {label}")
    print(f"  {'Column':<25} {'Nulls':>8}  {'% Null':>8}")
    print(f"  {'-'*25} {'-'*8}  {'-'*8}")
    total = df.count()
    for col_name in df.columns:
        null_count = df.filter(F.col(col_name).isNull()).count()
        pct        = (null_count / total * 100) if total > 0 else 0.0
        flag       = " ⚠️" if pct > 10 else ""
        print(f"  {col_name:<25} {null_count:>8,}  {pct:>7.1f}%{flag}")


# --------------------------------------------------------------------------- #
# CELL 6 — Clean Stock Data                                                    #
# --------------------------------------------------------------------------- #

def clean_stock_data(df):
    """
    Cleans raw bronze stock data:
      1.  Remove fully null rows
      2.  Cast date → DateType          (trade_date)
      3.  Cast numeric columns → Double / Long
      4.  Drop rows where close <= 0 or volume <= 0 (invalid market data)
      5.  Deduplicate on (ticker, trade_date) — keep latest ingested_at
      6.  Add 'processed_at' metadata column

    Returns:
        Cleaned Spark DataFrame or None.
    """
    print("\n[CLEAN STOCK] Starting ...")

    # Step 1 — Audit nulls before cleaning
    audit_nulls(df, "bronze.stock_data (before cleaning)")

    # Step 2 — Drop rows that are entirely null
    df = df.dropna(how="all")

    # Step 3 — Cast date string to proper DateType
    df = df.withColumn("trade_date",
                        F.to_date(F.col("date"), "yyyy-MM-dd").cast(DateType()))

    # Step 4 — Cast numeric columns
    for col_name in ["open", "high", "low", "close"]:
        df = df.withColumn(col_name, F.col(col_name).cast(DoubleType()))
    df = df.withColumn("volume", F.col("volume").cast(LongType()))

    # Step 5 — Fill remaining nulls in price cols with 0.0 (safer downstream)
    price_cols = ["open", "high", "low", "close"]
    df = df.fillna(0.0, subset=price_cols)
    df = df.fillna(0,   subset=["volume"])

    # Step 6 — Round prices to 2 decimal places
    for col_name in price_cols:
        df = df.withColumn(col_name, F.round(F.col(col_name), 2))

    # Step 7 — Filter invalid rows
    before = df.count()
    df = df.filter((F.col("close") > 0) & (F.col("volume") > 0))
    after  = df.count()
    print(f"  ✂️  Removed {before - after:,} invalid rows (close ≤ 0 or volume ≤ 0).")

    # Step 8 — Deduplicate on (ticker, date) keeping latest ingested_at
    w_dedup = Window.partitionBy("ticker", "date").orderBy(F.desc("ingested_at"))
    df = df.withColumn("_rank", F.row_number().over(w_dedup)) \
           .filter(F.col("_rank") == 1) \
           .drop("_rank")

    # Step 9 — Add Silver metadata
    df = df.withColumn("processed_at", F.current_timestamp())

    print(f"  ✅ Clean stock rows: {df.count():,}")
    return df


# --------------------------------------------------------------------------- #
# CELL 7 — Normalize Text (News)                                               #
# --------------------------------------------------------------------------- #

def normalize_text(text_col: str) -> F.Column:
    """
    Applies a chain of text normalisation transforms to a string column:
      - Lowercase
      - Strip HTML tags
      - Remove URLs
      - Remove special characters (keep alphanumeric + spaces + basic punct)
      - Collapse multiple whitespace into single space
      - Trim leading / trailing whitespace

    Args:
        text_col : Column name (string)

    Returns:
        PySpark Column expression
    """
    col = F.col(text_col)
    col = F.lower(col)                                              # lowercase
    col = F.regexp_replace(col, r"<[^>]+>",          " ")          # HTML tags
    col = F.regexp_replace(col, r"http\S+|www\.\S+", " ")          # URLs
    col = F.regexp_replace(col, r"[^\w\s.,!?'\"-]",  " ")          # special chars
    col = F.regexp_replace(col, r"\s+",              " ")           # multi-space
    col = F.trim(col)                                               # trim ends
    return col


# --------------------------------------------------------------------------- #
# CELL 8 — Clean News Data                                                     #
# --------------------------------------------------------------------------- #

def clean_news_data(df):
    """
    Cleans raw bronze news data:
      1.  Audit nulls
      2.  Fill missing str fields with 'unknown'
      3.  Cast published_at → TimestampType
      4.  Drop rows with null published_at or empty title
      5.  Normalise title & description text
      6.  Deduplicate on (ticker, url)
      7.  Derive publish_date (DateType) for partitioning
      8.  Add processed_at metadata

    Returns:
        Cleaned Spark DataFrame or None.
    """
    print("\n[CLEAN NEWS] Starting ...")

    # Step 1 — Audit nulls before
    audit_nulls(df, "bronze.news_data (before cleaning)")

    # Step 2 — Fill string nulls
    for col_name in ["source", "author", "title", "description", "url"]:
        df = df.withColumn(col_name,
                            F.when(
                                F.col(col_name).isNull() |
                                (F.trim(F.col(col_name)) == ""),
                                F.lit("unknown")
                            ).otherwise(F.trim(F.col(col_name))))

    # Step 3 — Cast published_at to TimestampType
    df = df.withColumn(
        "published_at",
        F.to_timestamp(F.col("published_at"), "yyyy-MM-dd'T'HH:mm:ss'Z'")
         .cast(TimestampType())
    )

    # Step 4 — Drop rows with null published_at or still-empty title
    before = df.count()
    df = df.filter(
        F.col("published_at").isNotNull() &
        (F.lower(F.col("title")) != "unknown")
    )
    after = df.count()
    print(f"  ✂️  Removed {before - after:,} rows (null timestamp / empty title).")

    # Step 5 — Normalise title and description
    df = df.withColumn("title",       normalize_text("title"))
    df = df.withColumn("description", normalize_text("description"))

    # Step 6 — Replace "[Removed]" articles
    df = df.filter(~F.col("title").contains("[removed]"))

    # Step 7 — Deduplicate on (ticker, url)
    before_dedup = df.count()
    df = df.dropDuplicates(["ticker", "url"])
    after_dedup  = df.count()
    print(f"  ✂️  Removed {before_dedup - after_dedup:,} duplicate articles.")

    # Step 8 — Publish date (date only) for partitioning & joins
    df = df.withColumn("publish_date", F.to_date(F.col("published_at")))

    # Step 9 — Standardise author: replace 'unknown' literal with null
    df = df.withColumn(
        "author",
        F.when(F.col("author") == "unknown", F.lit(None).cast(StringType()))
         .otherwise(F.col("author"))
    )

    # Step 10 — Silver metadata
    df = df.withColumn("processed_at", F.current_timestamp())

    # Step 11 — Final column selection
    df = df.select(
        "company_name", "ticker", "source", "author",
        "title", "description", "url",
        "published_at", "publish_date",
        "ingested_at", "processed_at"
    )

    print(f"  ✅ Clean news rows: {df.count():,}")
    return df


# --------------------------------------------------------------------------- #
# CELL 9 — Feature Engineering: Stock                                          #
# --------------------------------------------------------------------------- #

def engineer_stock_features(df):
    """
    Adds derived financial features to the cleaned stock DataFrame:

    | Feature           | Description                                       |
    |-------------------|---------------------------------------------------|
    | price_change      | close(t) - close(t-1)                             |
    | price_change_pct  | % change in close price vs previous day           |
    | ma_7              | 7-day simple moving average of close price        |
    | ma_14             | 14-day simple moving average of close price       |
    | volatility_7      | 7-day rolling standard deviation of close price  |
    | daily_range       | high - low (intraday range in INR)                |
    | daily_range_pct   | daily_range / open × 100  (%)                    |
    | above_ma7         | Boolean flag: close > ma_7                        |

    Args:
        df : Cleaned stock Spark DataFrame (with trade_date & close columns).

    Returns:
        Feature-enriched Spark DataFrame.
    """
    print("\n[FEATURES] Engineering stock features ...")

    # ── Window specs ──────────────────────────────────────────────────────────
    # Ordered by trade_date within each ticker
    w_ticker      = Window.partitionBy("ticker").orderBy("trade_date")
    w_ticker_7d   = Window.partitionBy("ticker").orderBy("trade_date") \
                          .rowsBetween(-6, 0)          # last 7 rows inclusive
    w_ticker_14d  = Window.partitionBy("ticker").orderBy("trade_date") \
                          .rowsBetween(-13, 0)         # last 14 rows inclusive

    # ── 1. Daily Price Change ─────────────────────────────────────────────────
    df = df.withColumn("prev_close",       F.lag("close", 1).over(w_ticker))
    df = df.withColumn("price_change",
                        F.round(F.col("close") - F.col("prev_close"), 2))
    df = df.withColumn("price_change_pct",
                        F.round(
                            (F.col("price_change") / F.col("prev_close")) * 100,
                            4
                        ))

    # ── 2. Moving Averages ────────────────────────────────────────────────────
    df = df.withColumn("ma_7",  F.round(F.avg("close").over(w_ticker_7d),  2))
    df = df.withColumn("ma_14", F.round(F.avg("close").over(w_ticker_14d), 2))

    # ── 3. Rolling Volatility (7-day Std Dev of Close) ───────────────────────
    df = df.withColumn("volatility_7",
                        F.round(F.stddev("close").over(w_ticker_7d), 4))

    # ── 4. Intraday Range ─────────────────────────────────────────────────────
    df = df.withColumn("daily_range",
                        F.round(F.col("high") - F.col("low"), 2))
    df = df.withColumn("daily_range_pct",
                        F.round(
                            (F.col("daily_range") / F.col("open")) * 100,
                            4
                        ))

    # ── 5. Close Above MA7 flag ───────────────────────────────────────────────
    df = df.withColumn("above_ma7",
                        (F.col("close") > F.col("ma_7")).cast("boolean"))

    # ── Drop helper column ────────────────────────────────────────────────────
    df = df.drop("prev_close")

    # ── Final column order ────────────────────────────────────────────────────
    df = df.select(
        "ticker", "company_name", "trade_date",
        "open", "high", "low", "close", "volume",
        "price_change", "price_change_pct",
        "ma_7", "ma_14",
        "volatility_7",
        "daily_range", "daily_range_pct",
        "above_ma7",
        "ingested_at", "processed_at",
    )

    print(f"  ✅ Feature engineering done — {df.count():,} rows, {len(df.columns)} columns.")
    return df


# --------------------------------------------------------------------------- #
# CELL 10 — EDA: Stock Data                                                    #
# --------------------------------------------------------------------------- #

def eda_stock(df):
    """
    Runs Exploratory Data Analysis on the Silver stock DataFrame.
    Outputs:
      A. Summary statistics (count, avg, min, max, stddev per company)
      B. Monthly average closing price trend
      C. Most volatile trading days per company
      D. Bull/Bear day ratio (price_change_pct > 0 vs <= 0)
    """
    print("\n" + "─" * 65)
    print("  EDA: STOCK DATA")
    print("─" * 65)

    # ── A. Summary Statistics ─────────────────────────────────────────────────
    print("\n[EDA-A] Summary Statistics per Company:")
    df.groupBy("company_name", "ticker") \
      .agg(
          F.count("trade_date")           .alias("trading_days"),
          F.round(F.avg("close"),    2)   .alias("avg_close"),
          F.round(F.min("close"),    2)   .alias("min_close"),
          F.round(F.max("close"),    2)   .alias("max_close"),
          F.round(F.stddev("close"), 2)   .alias("stddev_close"),
          F.round(F.avg("volume"),   0)   .alias("avg_volume"),
          F.round(F.avg("volatility_7"), 4).alias("avg_volatility_7d"),
      ) \
      .orderBy("ticker") \
      .show(truncate=False)

    # ── B. Monthly Average Close Price Trend ─────────────────────────────────
    print("[EDA-B] Monthly Average Closing Price Trend:")
    df.withColumn("year_month", F.date_format("trade_date", "yyyy-MM")) \
      .groupBy("ticker", "company_name", "year_month") \
      .agg(F.round(F.avg("close"), 2).alias("avg_monthly_close")) \
      .orderBy("ticker", "year_month") \
      .show(50, truncate=False)

    # ── C. Top 5 Most Volatile Trading Days per Company ──────────────────────
    print("[EDA-C] Top 5 Most Volatile Days (highest price_change_pct) per Company:")
    from pyspark.sql.window import Window as W2
    w_rank = W2.partitionBy("ticker").orderBy(F.desc(F.abs(F.col("price_change_pct"))))
    df.withColumn("vol_rank", F.rank().over(w_rank)) \
      .filter(F.col("vol_rank") <= 5) \
      .select("ticker", "trade_date", "close", "price_change_pct", "vol_rank") \
      .orderBy("ticker", "vol_rank") \
      .show(truncate=False)

    # ── D. Bull / Bear Day Ratio ──────────────────────────────────────────────
    print("[EDA-D] Bull / Bear Day Ratio per Company:")
    df.filter(F.col("price_change_pct").isNotNull()) \
      .groupBy("ticker", "company_name") \
      .agg(
          F.count(F.when(F.col("price_change_pct") > 0,  1)).alias("bull_days"),
          F.count(F.when(F.col("price_change_pct") <= 0, 1)).alias("bear_days"),
      ) \
      .withColumn(
          "bull_bear_ratio",
          F.round(F.col("bull_days") / (F.col("bull_days") + F.col("bear_days")) * 100, 1)
      ) \
      .orderBy("ticker") \
      .show(truncate=False)


# --------------------------------------------------------------------------- #
# CELL 11 — EDA: News Data                                                     #
# --------------------------------------------------------------------------- #

def eda_news(df):
    """
    Runs Exploratory Data Analysis on the Silver news DataFrame.
    Outputs:
      A. Article count per company
      B. Top news sources per company
      C. Weekly news volume trend
    """
    print("\n" + "─" * 65)
    print("  EDA: NEWS DATA")
    print("─" * 65)

    # ── A. Article Count per Company ─────────────────────────────────────────
    print("\n[EDA-A] Total articles per company:")
    df.groupBy("company_name", "ticker") \
      .count() \
      .withColumnRenamed("count", "article_count") \
      .orderBy(F.desc("article_count")) \
      .show(truncate=False)

    # ── B. Top Sources per Company ───────────────────────────────────────────
    print("[EDA-B] Top 3 news sources per company:")
    w_src  = Window.partitionBy("ticker").orderBy(F.desc("article_count"))
    df.groupBy("ticker", "source") \
      .count() \
      .withColumnRenamed("count", "article_count") \
      .withColumn("src_rank", F.rank().over(w_src)) \
      .filter(F.col("src_rank") <= 3) \
      .orderBy("ticker", "src_rank") \
      .show(truncate=False)

    # ── C. Weekly News Volume ────────────────────────────────────────────────
    print("[EDA-C] Weekly news article volume:")
    df.withColumn("week", F.date_format("publish_date", "yyyy-'W'ww")) \
      .groupBy("ticker", "week") \
      .count() \
      .withColumnRenamed("count", "articles_that_week") \
      .orderBy("ticker", "week") \
      .show(50, truncate=False)


# --------------------------------------------------------------------------- #
# CELL 12 — Main Pipeline Orchestration                                        #
# --------------------------------------------------------------------------- #

def run_silver_pipeline():
    """
    Orchestrates the full Silver processing pipeline:
      1. Read Bronze tables
      2. Clean each dataset
      3. Run EDA
      4. Engineer stock features
      5. Write to Silver tables
    """
    print("\n" + "=" * 65)
    print("  [PIPELINE START] Silver Processing")
    print("=" * 65)

    # ════════════════════════════════════════════════════════════════
    #  STOCK DATA
    # ════════════════════════════════════════════════════════════════
    print("\n[STEP 1 / 2] — STOCK DATA")

    bronze_stock = read_bronze_table("bronze.stock_data")
    if bronze_stock is not None:

        # Clean
        clean_stock  = clean_stock_data(bronze_stock)

        # EDA on base cleaned data (before feature columns)
        eda_stock_df_temp = engineer_stock_features(clean_stock)
        eda_stock(eda_stock_df_temp)

        # Write Silver
        write_silver_table(
            df           = eda_stock_df_temp,
            table_name   = "silver.cleaned_stock",
            partition_by = "ticker",
            mode         = "overwrite",
        )
    else:
        print("[STEP 1] ⚠️  Skipped — no data in bronze.stock_data")

    # ════════════════════════════════════════════════════════════════
    #  NEWS DATA
    # ════════════════════════════════════════════════════════════════
    print("\n[STEP 2 / 2] — NEWS DATA")

    bronze_news = read_bronze_table("bronze.news_data")
    if bronze_news is not None:

        # Clean & normalise text
        clean_news = clean_news_data(bronze_news)

        # EDA
        eda_news(clean_news)

        # Write Silver
        write_silver_table(
            df           = clean_news,
            table_name   = "silver.cleaned_news",
            partition_by = "ticker",
            mode         = "overwrite",
        )
    else:
        print("[STEP 2] ⚠️  Skipped — no data in bronze.news_data")

    print("\n" + "=" * 65)
    print("  [PIPELINE COMPLETE] ✅  Silver tables written")
    print("=" * 65)


# ── Run ──────────────────────────────────────────────────────────────────────
run_silver_pipeline()


# --------------------------------------------------------------------------- #
# CELL 13 — Final Validation Queries                                           #
# --------------------------------------------------------------------------- #

print("\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
print("  FINAL VALIDATION — silver.cleaned_stock")
print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")

spark.read.table("silver.cleaned_stock").printSchema()

spark.sql("""
    SELECT ticker, trade_date, close,
           price_change_pct, ma_7, ma_14,
           volatility_7, daily_range_pct, above_ma7
    FROM   silver.cleaned_stock
    ORDER  BY ticker, trade_date DESC
    LIMIT  10
""").show(truncate=False)

print("\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
print("  FINAL VALIDATION — silver.cleaned_news")
print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")

spark.read.table("silver.cleaned_news").printSchema()

spark.sql("""
    SELECT ticker, source, title, publish_date
    FROM   silver.cleaned_news
    ORDER  BY publish_date DESC
    LIMIT  10
""").show(truncate=False)

spark.sql("""
    SELECT ticker, COUNT(*) AS total_articles,
           MIN(publish_date) AS earliest,
           MAX(publish_date) AS latest
    FROM   silver.cleaned_news
    GROUP  BY ticker
""").show(truncate=False)
