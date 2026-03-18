# =============================================================================
# NOTEBOOK: 01_ingest_bronze.py
# LAYER   : Bronze (Raw Ingestion)
# PURPOSE : Fetch raw stock price and news data for 5 Indian automobile
#           companies and store them into Bronze Delta tables.
#
# COMPANIES:
#   - Tata Motors       (TATAMOTORS.NS)
#   - Maruti Suzuki     (MARUTI.NS)
#   - Mahindra & Mahindra (M&M.NS)
#   - Ashok Leyland     (ASHOKLEY.NS)
#   - Bajaj Auto        (BAJAJ-AUTO.NS)
#
# TABLES CREATED:
#   - bronze.stock_data
#   - bronze.news_data
#
# DATABRICKS SETUP:
#   Run in a Databricks notebook or attach this as a Databricks job script.
#   Install dependencies via: %pip install yfinance newsapi-python
# =============================================================================

# --------------------------------------------------------------------------- #
# CELL 1 — Install dependencies (Run this as a magic command in Databricks)   #
# --------------------------------------------------------------------------- #
# %pip install yfinance newsapi-python

# --------------------------------------------------------------------------- #
# CELL 2 — Imports & Configuration                                             #
# --------------------------------------------------------------------------- #

import yfinance as yf
import requests
from datetime import datetime, timedelta

from pyspark.sql import SparkSession
from pyspark.sql.types import (
    StructType, StructField,
    StringType, DoubleType, LongType, TimestampType, DateType
)
from pyspark.sql import functions as F

# ── Spark Session (already available in Databricks; kept for local testing) ──
spark = SparkSession.builder \
    .appName("BronzeIngestion_IndianAutoStocks") \
    .getOrCreate()

spark.conf.set("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
spark.conf.set(
    "spark.sql.catalog.spark_catalog",
    "org.apache.spark.sql.delta.catalog.DeltaCatalog"
)

# ── NewsAPI Key  ─────────────────────────────────────────────────────────────
# Replace with your actual key from https://newsapi.org/
NEWS_API_KEY = "4caae7343e6c471bbdfc8bf7d921aa5d"

# ── Target Companies ─────────────────────────────────────────────────────────
COMPANIES = {
    "Tata Motors":           "TATAMOTORS.NS",
    "Maruti Suzuki":         "MARUTI.NS",
    "Mahindra and Mahindra": "M&M.NS",
    "Ashok Leyland":         "ASHOKLEY.NS",
    "Bajaj Auto":            "BAJAJ-AUTO.NS",
}

# ── Date Range (Last 3 months) ───────────────────────────────────────────────
END_DATE   = datetime.today()
START_DATE = END_DATE - timedelta(days=90)

START_STR = START_DATE.strftime("%Y-%m-%d")
END_STR   = END_DATE.strftime("%Y-%m-%d")

print(f"[CONFIG] Date range : {START_STR} → {END_STR}")
print(f"[CONFIG] Companies  : {list(COMPANIES.keys())}")
print(f"[CONFIG] NewsAPI key: {'SET' if NEWS_API_KEY != '4caae7343e6c471bbdfc8bf7d921aa5d' else 'NOT SET ⚠️'}")


# --------------------------------------------------------------------------- #
# CELL 3 — Schema Definitions                                                  #
# --------------------------------------------------------------------------- #

STOCK_SCHEMA = StructType([
    StructField("ticker",       StringType(),    True),
    StructField("company_name", StringType(),    True),
    StructField("date",         StringType(),    True),   # cast later in Silver
    StructField("open",         DoubleType(),    True),
    StructField("high",         DoubleType(),    True),
    StructField("low",          DoubleType(),    True),
    StructField("close",        DoubleType(),    True),
    StructField("volume",       LongType(),      True),
    StructField("ingested_at",  StringType(),    True),
])

NEWS_SCHEMA = StructType([
    StructField("company_name", StringType(), True),
    StructField("ticker",       StringType(), True),
    StructField("source",       StringType(), True),
    StructField("author",       StringType(), True),
    StructField("title",        StringType(), True),
    StructField("description",  StringType(), True),
    StructField("url",          StringType(), True),
    StructField("published_at", StringType(), True),  # cast later in Silver
    StructField("ingested_at",  StringType(), True),
])


# --------------------------------------------------------------------------- #
# CELL 4 — Stock Data Fetcher                                                  #
# --------------------------------------------------------------------------- #

def fetch_stock_data(company_name: str, ticker: str, start: str, end: str) -> list:
    """
    Fetches historical OHLCV stock data using yfinance for the given ticker
    and returns a list of row dictionaries.

    Args:
        company_name : Human-readable company name.
        ticker       : NSE ticker symbol (e.g. 'TATAMOTORS.NS').
        start        : Start date string 'YYYY-MM-DD'.
        end          : End date string 'YYYY-MM-DD'.

    Returns:
        List of dicts representing stock rows, empty list on failure.
    """
    print(f"  [STOCK] Fetching → {company_name} ({ticker}) ...")
    try:
        df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)

        if df is None or df.empty:
            print(f"  [STOCK]  No data returned for {ticker}. Skipping.")
            return []

        # yfinance returns a MultiIndex when auto_adjust=True for some versions
        if hasattr(df.columns, "levels"):
            df.columns = df.columns.get_level_values(0)

        ingested_at = datetime.now().isoformat()
        rows = []
        for idx, row in df.iterrows():
            rows.append({
                "ticker":       ticker,
                "company_name": company_name,
                "date":         str(idx.date()),
                "open":         float(row.get("Open",   0) or 0),
                "high":         float(row.get("High",   0) or 0),
                "low":          float(row.get("Low",    0) or 0),
                "close":        float(row.get("Close",  0) or 0),
                "volume":       int(row.get("Volume",   0) or 0),
                "ingested_at":  ingested_at,
            })

        print(f"  [STOCK]  {len(rows)} rows fetched for {ticker}.")
        return rows

    except Exception as e:
        print(f"  [STOCK]  Error fetching {ticker}: {e}")
        return []


# --------------------------------------------------------------------------- #
# CELL 5 — News Data Fetcher                                                   #
# --------------------------------------------------------------------------- #

def fetch_news_data(company_name: str, ticker: str, api_key: str,
                    start: str, end: str, page_size: int = 20) -> list:
    """
    Fetches financial news articles from NewsAPI for the given company name.

    Args:
        company_name : Search query string (company name).
        ticker       : Ticker symbol, stored alongside articles for reference.
        api_key      : Your NewsAPI key.
        start        : Start date string 'YYYY-MM-DD'.
        end          : End date string 'YYYY-MM-DD'.
        page_size    : Number of articles to retrieve (max 100 for free tier).

    Returns:
        List of dicts representing news article rows, empty list on failure.
    """
    print(f"  [NEWS ] Fetching → {company_name} ...")

    if not api_key or len(api_key) < 10:
        print(f"  [NEWS ] ⚠️  NewsAPI key not set or invalid. Skipping news fetch.")
        return []

    url = "https://newsapi.org/v2/everything"
    params = {
        "q":        f"{company_name} stock",
        "from":     start,
        "to":       end,
        "language": "en",
        "sortBy":   "publishedAt",
        "pageSize": page_size,
        "apiKey":   api_key,
    }

    try:
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()

        data     = response.json()
        articles = data.get("articles", [])

        if not articles:
            print(f"  [NEWS ] ⚠️  No articles found for '{company_name}'. Skipping.")
            return []

        ingested_at = datetime.now().isoformat()
        rows = []
        for article in articles:
            # Skip removed or null articles
            if article.get("title") in [None, "[Removed]"]:
                continue

            rows.append({
                "company_name": company_name,
                "ticker":       ticker,
                "source":       article.get("source", {}).get("name", "Unknown"),
                "author":       article.get("author")      or "Unknown",
                "title":        article.get("title")       or "",
                "description":  article.get("description") or "",
                "url":          article.get("url")         or "",
                "published_at": article.get("publishedAt") or "",
                "ingested_at":  ingested_at,
            })

        print(f"  [NEWS ] ✅ {len(rows)} articles fetched for '{company_name}'.")
        return rows

    except requests.exceptions.HTTPError as e:
        print(f"  [NEWS ] ❌ HTTP Error for '{company_name}': {e}")
        return []
    except requests.exceptions.ConnectionError:
        print(f"  [NEWS ] ❌ Connection error. Check your internet or NewsAPI status.")
        return []
    except Exception as e:
        print(f"  [NEWS ] ❌ Unexpected error for '{company_name}': {e}")
        return []


# --------------------------------------------------------------------------- #
# CELL 6 — Aggregate Data from All Companies                                   #
# --------------------------------------------------------------------------- #

def collect_all_data(companies: dict, api_key: str,
                     start: str, end: str) -> tuple:
    """
    Iterates over all companies, fetches stock and news data,
    and returns two aggregated lists.

    Returns:
        Tuple (all_stock_rows, all_news_rows)
    """
    all_stock_rows = []
    all_news_rows  = []

    for company_name, ticker in companies.items():
        print(f"\n[PIPELINE] ── Processing: {company_name} ({ticker})")

        stock_rows = fetch_stock_data(company_name, ticker, start, end)
        news_rows  = fetch_news_data(company_name, ticker, api_key, start, end)

        all_stock_rows.extend(stock_rows)
        all_news_rows.extend(news_rows)

    print(f"\n[PIPELINE] Total stock rows : {len(all_stock_rows)}")
    print(f"[PIPELINE] Total news rows  : {len(all_news_rows)}")
    return all_stock_rows, all_news_rows


# --------------------------------------------------------------------------- #
# CELL 7 — Save to Bronze Delta Tables                                         #
# --------------------------------------------------------------------------- #

def save_to_bronze(rows: list, schema: StructType,
                    table_name: str, mode: str = "append") -> bool:
    """
    Converts a list of row dicts into a Spark DataFrame and writes it
    to a managed Delta table in the 'bronze' database.

    Args:
        rows       : List of row dictionaries.
        schema     : PySpark StructType schema for the DataFrame.
        table_name : Full table name (e.g. 'bronze.stock_data').
        mode       : Write mode — 'append' (default) or 'overwrite'.

    Returns:
        True on success, False on failure.
    """
    if not rows:
        print(f"  [SAVE] ⚠️  No data to write for {table_name}. Skipping.")
        return False

    try:
        # Create Bronze database if not exists
        spark.sql("CREATE DATABASE IF NOT EXISTS bronze")

        sdf = spark.createDataFrame(rows, schema=schema)

        # Add a pipeline run partition column for traceability
        sdf = sdf.withColumn("run_date", F.current_date())

        print(f"  [SAVE] Writing {sdf.count()} rows → {table_name} (mode={mode}) ...")

        sdf.write \
           .format("delta") \
           .mode(mode) \
           .option("mergeSchema", "true") \
           .saveAsTable(table_name)

        print(f"  [SAVE]  Successfully saved to {table_name}.")
        return True

    except Exception as e:
        print(f"  [SAVE] Failed to write {table_name}: {e}")
        return False


# --------------------------------------------------------------------------- #
# CELL 8 — Main Execution                                                      #
# --------------------------------------------------------------------------- #

def run_bronze_ingestion():
    """
    Main entry point for the Bronze ingestion pipeline.
    Orchestrates data collection and storage.
    """
    print("=" * 65)
    print("  BRONZE INGESTION PIPELINE — Indian Automobile Stocks")
    print("=" * 65)

    # Step 1: Collect data
    stock_rows, news_rows = collect_all_data(
        companies = COMPANIES,
        api_key   = NEWS_API_KEY,
        start     = START_STR,
        end       = END_STR,
    )

    # Step 2: Save Stock data to Bronze
    print("\n[WRITE] Saving stock data ...")
    save_to_bronze(
        rows       = stock_rows,
        schema     = STOCK_SCHEMA,
        table_name = "bronze.stock_data",
        mode       = "append",
    )

    # Step 3: Save News data to Bronze
    print("\n[WRITE] Saving news data ...")
    save_to_bronze(
        rows       = news_rows,
        schema     = NEWS_SCHEMA,
        table_name = "bronze.news_data",
        mode       = "append",
    )

    print("\n" + "=" * 65)
    print("  BRONZE INGESTION COMPLETE ✅")
    print("=" * 65)


# ── Run ──────────────────────────────────────────────────────────────────────
run_bronze_ingestion()


# --------------------------------------------------------------------------- #
# CELL 9 — Quick Validation Queries                                            #
# --------------------------------------------------------------------------- #

print("\n[VALIDATE] bronze.stock_data — row count:")
spark.sql("SELECT COUNT(*) AS total_rows FROM bronze.stock_data").show()

print("[VALIDATE] bronze.stock_data — sample:")
spark.sql("""
    SELECT company_name, ticker, date, open, close, volume
    FROM   bronze.stock_data
    LIMIT  5
""").show(truncate=False)

print("\n[VALIDATE] bronze.news_data — row count:")
spark.sql("SELECT COUNT(*) AS total_rows FROM bronze.news_data").show()

print("[VALIDATE] bronze.news_data — sample:")
spark.sql("""
    SELECT company_name, ticker, source, title, published_at
    FROM   bronze.news_data
    LIMIT  5
""").show(truncate=False)
