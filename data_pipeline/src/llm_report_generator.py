# =============================================================================
# MODULE : llm_report_generator.py
# PATH   : data_pipeline/src/llm_report_generator.py
# PURPOSE: Generate financial analysis reports for Indian automobile stocks
#          using an LLM (OpenAI GPT or HuggingFace as fallback).
#
# USAGE (standalone):
#   python llm_report_generator.py
#
# USAGE (from Databricks notebook or Django):
#   from src.llm_report_generator import FinancialReportGenerator
#   gen = FinancialReportGenerator(api_key="sk-...")
#   report = gen.generate(company_name="Tata Motors", ...)
#
# LLM BACKENDS (priority order):
#   1. OpenAI GPT-4o  (if OPENAI_API_KEY set)
#   2. HuggingFace Inference API  (if HF_API_KEY set)
#   3. Rule-based fallback  (always available — no key needed)
#
# PROMPT FORMAT: Versioned JSON (prompt_version field for traceability)
# =============================================================================

import os
import sys
import json
import time
import textwrap
import requests
from datetime import datetime
from typing   import Optional

# Force UTF-8 output on Windows (fixes cp1252 UnicodeEncodeError in PowerShell)
if sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


# --------------------------------------------------------------------------- #
# SECTION 1 — Configuration & Version                                          #
# --------------------------------------------------------------------------- #

PROMPT_VERSION  = "1.0.0"                    # bump when prompt structure changes
REPORT_VERSION  = "1.0.0"                    # bump when output format changes

# OpenAI
OPENAI_API_URL  = "https://api.openai.com/v1/chat/completions"
# Allow overriding the model via environment variable (e.g., gpt-3.5-turbo, gpt-4)
OPENAI_MODEL    = os.getenv("OPENAI_MODEL", "gpt-4o")

# HuggingFace Inference API (free-tier fallback)
HF_API_URL      = "https://api-inference.huggingface.co/models/mistralai/Mistral-7B-Instruct-v0.2"

# Retry settings
MAX_RETRIES     = 3
RETRY_DELAY_SEC = 2


# --------------------------------------------------------------------------- #
# SECTION 2 — Prompt Builder (JSON-based, versioned)                           #
# --------------------------------------------------------------------------- #

def build_prompt_payload(
    company_name:      str,
    ticker:            str,
    sentiment_score:   float,
    sentiment_label:   str,
    trend:             str,
    trend_strength:    str,
    risk_level:        str,
    risk_score:        float,
    current_price:     float,
    price_change_pct:  float,
    avg_volatility:    float,
    analysis_from:     str,
    analysis_to:       str,
    bullish_days:      int   = 0,
    bearish_days:      int   = 0,
    total_news:        int   = 0,
) -> dict:
    """
    Builds a versioned JSON prompt payload for the LLM.

    The JSON structure separates:
      - 'task'         : Identifies what the LLM must do (for routing & versioning)
      - 'input'        : All quantitative data about the company
      - 'instructions' : Step-by-step output requirements for the LLM
      - 'output_schema': Exact field names the LLM must use in its JSON response
      - 'metadata'     : Traceability (version, timestamp, model hint)

    Args:
        All company-level financial & sentiment metrics from gold.stock_analysis.

    Returns:
        dict — the complete, JSON-serialisable prompt payload.
    """
    payload = {
        "task"          : "financial_report",
        "prompt_version": PROMPT_VERSION,

        "input": {
            "company_name"    : company_name,
            "ticker"          : ticker,
            "analysis_period" : {
                "from": analysis_from,
                "to"  : analysis_to,
            },
            "sentiment": {
                "score"  : round(sentiment_score,  2),
                "label"  : sentiment_label,           # Positive / Neutral / Negative
                "scale"  : "0 (most negative) to 10 (most positive)",
            },
            "price_trend": {
                "direction"       : trend,            # Uptrend / Downtrend / Sideways
                "strength"        : trend_strength,   # Strong / Moderate / Weak
                "change_pct_90d"  : round(price_change_pct, 2),
                "current_price_inr": round(current_price, 2),
            },
            "volatility": {
                "avg_7d_stddev_inr": round(avg_volatility, 2),
                "interpretation"   : (
                    "High"   if avg_volatility > 50 else
                    "Medium" if avg_volatility > 20 else
                    "Low"
                ),
            },
            "risk": {
                "level"       : risk_level,           # High / Medium / Low
                "score"       : round(risk_score, 2), # 0–10
                "scale"       : "0 (safe) to 10 (most risky)",
            },
            "market_activity": {
                "bullish_days"        : bullish_days,
                "bearish_days"        : bearish_days,
                "total_news_articles" : total_news,
            },
        },

        "instructions": [
            "You are a senior financial analyst specialising in Indian automobile equities.",
            "Analyse the provided data objectively and produce a structured financial report.",
            "The report must cover EXACTLY the following four sections:",
            "  1. performance_summary  : 3-month performance narrative (3–5 sentences).",
            "     - Mention price movement, trend direction and strength.",
            "     - Contextualise against the Indian auto sector if relevant.",
            "  2. profitability_insight : Assessment of profitability signals (2–4 sentences).",
            "     - Connect sentiment score with market activity (bullish/bearish days).",
            "     - Comment on whether the current trend supports or challenges profitability.",
            "  3. risk_assessment      : Plain-English risk explanation (2–3 sentences).",
            "     - Explain the risk level and score in simple terms.",
            "     - Mention the volatility level and what it means for investors.",
            "  4. recommendation       : Actionable recommendation (1–2 sentences).",
            "     - Must be one of: BUY / HOLD / SELL / REDUCE / ACCUMULATE.",
            "     - Justify the recommendation briefly.",
            "Do NOT use markdown formatting (no **, no #, no bullet points).",
            "Do NOT hallucinate numbers not present in the input data.",
            "Return ONLY a valid JSON object with the exact keys below.",
        ],

        "output_schema": {
            "company_name"         : "string",
            "ticker"               : "string",
            "report_date"          : "YYYY-MM-DD string",
            "performance_summary"  : "string (3–5 sentences)",
            "profitability_insight": "string (2–4 sentences)",
            "risk_assessment"      : "string (2–3 sentences)",
            "recommendation"       : "string (action + one-line justification)",
            "recommendation_action": "string — one of: BUY/HOLD/SELL/REDUCE/ACCUMULATE",
            "confidence"           : "string — one of: High/Moderate/Low",
        },

        "metadata": {
            "generated_at"   : datetime.utcnow().isoformat() + "Z",
            "report_version" : REPORT_VERSION,
            "model_hint"     : OPENAI_MODEL,
        },
    }

    return payload


# --------------------------------------------------------------------------- #
# SECTION 3 — LLM Backends                                                     #
# --------------------------------------------------------------------------- #

def _call_openai(prompt_json: str, api_key: str) -> Optional[str]:
    """
    Calls OpenAI Chat Completions API with the JSON prompt.
    Returns raw LLM response text or None on failure.

    Args:
        prompt_json : Serialised JSON string of the prompt payload.
        api_key     : OpenAI API key.

    Returns:
        LLM response string (should be JSON) or None.
    """
    system_msg = (
        "You are a senior financial analyst AI. "
        "You receive a structured JSON prompt and must respond with "
        "a single valid JSON object matching the output_schema. "
        "Do not include any text outside the JSON object."
    )

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type" : "application/json",
    }

    body = {
        "model"       : OPENAI_MODEL,
        "temperature" : 0.3,          # low temp for factual / consistent reports
        "max_tokens"  : 1024,
        "response_format": {"type": "json_object"},
        "messages"    : [
            {"role": "system",  "content": system_msg},
            {"role": "user",    "content": prompt_json},
        ],
    }

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.post(
                OPENAI_API_URL, headers=headers,
                json=body, timeout=30
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]

        except requests.exceptions.HTTPError as e:
            print(f"  [OpenAI] HTTP {e.response.status_code} on attempt {attempt}.")
            if e.response.status_code in [401, 403]:
                print("  [OpenAI] ❌ Invalid API key. Stopping retries.")
                return None
        except Exception as e:
            print(f"  [OpenAI] Error attempt {attempt}: {e}")

        if attempt < MAX_RETRIES:
            time.sleep(RETRY_DELAY_SEC)

    return None


def _call_huggingface(prompt_json: str, api_key: str) -> Optional[str]:
    """
    Calls HuggingFace Inference API (Mistral-7B-Instruct) with the JSON prompt.
    Returns raw response text or None on failure.

    Args:
        prompt_json : Serialised JSON string of the prompt payload.
        api_key     : HuggingFace API token.

    Returns:
        LLM response string or None.
    """
    instruction = (
        "[INST] You are a financial analyst AI. "
        "Read the JSON prompt below and respond ONLY with a valid JSON object "
        "matching the output_schema field. No extra text.\n\n"
        f"{prompt_json} [/INST]"
    )

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type" : "application/json",
    }

    body = {
        "inputs"    : instruction,
        "parameters": {
            "max_new_tokens" : 800,
            "temperature"    : 0.3,
            "return_full_text": False,
        },
    }

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.post(
                HF_API_URL, headers=headers,
                json=body, timeout=60
            )
            resp.raise_for_status()
            result = resp.json()

            # HF returns list of dicts
            if isinstance(result, list) and result:
                return result[0].get("generated_text", "")
            return str(result)

        except requests.exceptions.HTTPError as e:
            status = e.response.status_code
            print(f"  [HF] HTTP {status} on attempt {attempt}.")
            if status == 503:
                print("  [HF] Model loading (503). Waiting 20s ...")
                time.sleep(20)
            elif status in [401, 403]:
                print("  [HF] ❌ Invalid HF token.")
                return None
        except Exception as e:
            print(f"  [HF] Error attempt {attempt}: {e}")

        if attempt < MAX_RETRIES:
            time.sleep(RETRY_DELAY_SEC)

    return None


def _rule_based_fallback(payload: dict) -> dict:
    """
    Generates a structured report WITHOUT an LLM using deterministic rules.
    Used when no API keys are available or all LLM calls fail.

    This ensures the system always returns a usable report, even in
    offline / budget environments.

    Args:
        payload : The full prompt payload dict (containing 'input' key).

    Returns:
        Dict matching the output_schema.
    """
    d               = payload["input"]
    company         = d["company_name"]
    ticker          = d["ticker"]
    trend           = d["price_trend"]["direction"]
    strength        = d["price_trend"]["strength"]
    pct             = d["price_trend"]["change_pct_90d"]
    price           = d["price_trend"]["current_price_inr"]
    sentiment_score = d["sentiment"]["score"]
    sentiment_label = d["sentiment"]["label"]
    risk_level      = d["risk"]["level"]
    risk_score      = d["risk"]["score"]
    volatility      = d["volatility"]["avg_7d_stddev_inr"]
    vol_label       = d["volatility"]["interpretation"]
    bullish         = d["market_activity"]["bullish_days"]
    bearish         = d["market_activity"]["bearish_days"]
    period_from     = d["analysis_period"]["from"]
    period_to       = d["analysis_period"]["to"]

    # ── Determine recommendation from rules ───────────────────────────────────
    if trend == "Uptrend" and sentiment_label == "Positive" and risk_level != "High":
        action = "BUY"
    elif trend == "Uptrend" and risk_level == "High":
        action = "ACCUMULATE"
    elif trend == "Downtrend" and sentiment_label == "Negative":
        action = "SELL"
    elif trend == "Downtrend" and sentiment_label != "Negative":
        action = "REDUCE"
    else:
        action = "HOLD"

    # ── Determine confidence ──────────────────────────────────────────────────
    if abs(pct) > 10 and sentiment_label != "Neutral":
        confidence = "High"
    elif abs(pct) > 4:
        confidence = "Moderate"
    else:
        confidence = "Low"

    # ── Compose narrative sections ────────────────────────────────────────────
    performance_summary = (
        f"{company} ({ticker}) recorded a {trend.lower()} over the 90-day period "
        f"from {period_from} to {period_to}. "
        f"The stock price moved {abs(pct):.1f}% {'higher' if pct >= 0 else 'lower'}, "
        f"closing at INR {price:,.2f}. "
        f"The trend was classified as {strength.lower()} in nature, "
        f"with {bullish} bullish trading days versus {bearish} bearish days in the window."
    )

    profitability_insight = (
        f"News sentiment for {company} was {sentiment_label.lower()} with a score of "
        f"{sentiment_score}/10, suggesting the market perception "
        f"{'supports' if sentiment_label == 'Positive' else 'weighs against'} profitability. "
        f"The balance of {bullish} bullish versus {bearish} bearish days "
        f"{'reinforces an optimistic' if bullish > bearish else 'indicates a cautious'} "
        f"near-term profitability outlook for the company."
    )

    risk_assessment = (
        f"{company} carries a {risk_level.lower()} risk profile with a composite risk score "
        f"of {risk_score}/10. "
        f"The average 7-day price volatility of INR {volatility:.2f} is classified as "
        f"{vol_label.lower()}, meaning investors should expect "
        f"{'significant' if vol_label == 'High' else 'moderate' if vol_label == 'Medium' else 'minimal'} "
        f"short-term price fluctuations."
    )

    recommendation = (
        f"{action}: Given the {strength.lower()} {trend.lower()} and {sentiment_label.lower()} "
        f"market sentiment, a {action} stance is appropriate for {company} at this time."
    )

    return {
        "company_name"         : company,
        "ticker"               : ticker,
        "report_date"          : datetime.utcnow().strftime("%Y-%m-%d"),
        "performance_summary"  : performance_summary,
        "profitability_insight": profitability_insight,
        "risk_assessment"      : risk_assessment,
        "recommendation"       : recommendation,
        "recommendation_action": action,
        "confidence"           : confidence,
    }


# --------------------------------------------------------------------------- #
# SECTION 4 — Response Parser                                                  #
# --------------------------------------------------------------------------- #

def _parse_llm_response(raw_text: str, payload: dict) -> Optional[dict]:
    """
    Parses the raw LLM text output into a clean Python dict.
    Attempts to extract a valid JSON object from the response.
    Falls back to rule-based report if parsing fails.

    Args:
        raw_text : Raw string returned by the LLM API.
        payload  : Original prompt payload (used for fallback context).

    Returns:
        Parsed report dict or rule-based fallback dict.
    """
    if not raw_text:
        print("  [PARSE] ⚠️  Empty LLM response. Using rule-based fallback.")
        return _rule_based_fallback(payload)

    try:
        # Direct JSON parse
        report = json.loads(raw_text.strip())
        return report
    except json.JSONDecodeError:
        pass

    # Try to extract JSON block from mixed text
    try:
        start = raw_text.index("{")
        end   = raw_text.rindex("}") + 1
        report = json.loads(raw_text[start:end])
        return report
    except (ValueError, json.JSONDecodeError):
        print("  [PARSE] ⚠️  Could not extract JSON. Using rule-based fallback.")
        return _rule_based_fallback(payload)


# --------------------------------------------------------------------------- #
# SECTION 5 — Report Formatter                                                 #
# --------------------------------------------------------------------------- #

def format_report(report: dict, width: int = 72) -> str:
    """
    Converts a parsed report dict into a clean, human-readable text report.

    Args:
        report : Parsed dict matching the output_schema.
        width  : Line wrap width for narrative sections.

    Returns:
        Formatted multi-line string ready for display or storage.
    """
    wrap = lambda text: textwrap.fill(str(text), width=width)

    sep  = "=" * width
    line = "-" * width

    lines = [
        sep,
        "  FINANCIAL ANALYSIS REPORT",
        f"  {report.get('company_name', '')} ({report.get('ticker', '')})",
        f"  Report Date : {report.get('report_date', '')}",
        sep,

        "",
        "[ 1 ] 3-MONTH PERFORMANCE SUMMARY",
        line,
        wrap(report.get("performance_summary", "N/A")),

        "",
        "[ 2 ] PROFITABILITY INSIGHT",
        line,
        wrap(report.get("profitability_insight", "N/A")),

        "",
        "[ 3 ] RISK ASSESSMENT",
        line,
        wrap(report.get("risk_assessment", "N/A")),

        "",
        "[ 4 ] RECOMMENDATION",
        line,
        wrap(report.get("recommendation", "N/A")),

        "",
        f"  Action     : {report.get('recommendation_action', 'N/A')}",
        f"  Confidence : {report.get('confidence', 'N/A')}",
        sep,
    ]

    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# SECTION 6 — Main Generator Class                                             #
# --------------------------------------------------------------------------- #

class FinancialReportGenerator:
    """
    Main entry point for LLM-based financial report generation.

    Supports three backends in priority order:
      1. OpenAI GPT-4o
      2. HuggingFace Inference API (Mistral-7B)
      3. Rule-based deterministic fallback

    Usage:
        gen = FinancialReportGenerator(
            openai_api_key="sk-...",
            hf_api_key="hf_..."
        )
        report_text = gen.generate(
            company_name     = "Tata Motors",
            ticker           = "TATAMOTORS.NS",
            sentiment_score  = 7.5,
            sentiment_label  = "Positive",
            trend            = "Uptrend",
            trend_strength   = "Moderate",
            risk_level       = "Medium",
            risk_score       = 5.2,
            current_price    = 945.30,
            price_change_pct = 8.4,
            avg_volatility   = 28.5,
            analysis_from    = "2024-11-01",
            analysis_to      = "2025-01-31",
        )
        print(report_text)
    """

    def __init__(self,
                 openai_api_key: Optional[str] = None,
                 hf_api_key:     Optional[str] = None):
        """
        Initialises the generator with optional API keys.
        Falls back gracefully if keys are not provided.

        Args:
            openai_api_key : OpenAI API key (or set OPENAI_API_KEY env var).
            hf_api_key     : HuggingFace token (or set HF_API_KEY env var).
        """
        self.openai_key = (openai_api_key or
                           os.environ.get("OPENAI_API_KEY", "")).strip()
# Debug: print first 8 chars of key to verify it's set (without exposing full key)
if self.openai_key:
    print(f"[DEBUG] OpenAI key set: {self.openai_key[:8]}...")
        self.hf_key     = (hf_api_key or
                           os.environ.get("HF_API_KEY", "")).strip()

        if self.openai_key:
            print("[INIT] LLM backend: OpenAI GPT-4o (ready)")
        elif self.hf_key:
            print("[INIT] LLM backend: HuggingFace Mistral-7B (ready)")
        else:
            print("[INIT] LLM backend: Rule-based fallback (no API keys set)")

    def generate(
        self,
        company_name:      str,
        ticker:            str,
        sentiment_score:   float,
        sentiment_label:   str,
        trend:             str,
        trend_strength:    str,
        risk_level:        str,
        risk_score:        float,
        current_price:     float,
        price_change_pct:  float,
        avg_volatility:    float,
        analysis_from:     str,
        analysis_to:       str,
        bullish_days:      int   = 0,
        bearish_days:      int   = 0,
        total_news:        int   = 0,
        return_dict:       bool  = False,
    ) -> str:
        """
        Generates a complete financial analysis report for one company.

        Args:
            company_name      : Full company name (e.g. "Tata Motors").
            ticker            : NSE ticker (e.g. "TATAMOTORS.NS").
            sentiment_score   : 0–10 sentiment score from gold.stock_analysis.
            sentiment_label   : 'Positive' / 'Neutral' / 'Negative'.
            trend             : 'Uptrend' / 'Downtrend' / 'Sideways'.
            trend_strength    : 'Strong' / 'Moderate' / 'Weak'.
            risk_level        : 'High' / 'Medium' / 'Low'.
            risk_score        : 0–10 composite risk score.
            current_price     : Latest NSE closing price in INR.
            price_change_pct  : % change over the analysis window.
            avg_volatility    : Mean 7-day rolling std dev of close (INR).
            analysis_from     : Start date of the analysis window (YYYY-MM-DD).
            analysis_to       : End date of the analysis window (YYYY-MM-DD).
            bullish_days      : Count of bullish trading days.
            bearish_days      : Count of bearish trading days.
            total_news        : Total news articles in the window.
            return_dict       : If True, return parsed dict instead of text.

        Returns:
            Formatted report string (default), or parsed report dict if
            return_dict=True.
        """
        print(f"\n[REPORT] Generating report for {company_name} ({ticker}) ...")

        # ── Step 1: Build JSON prompt payload ─────────────────────────────────
        payload    = build_prompt_payload(
            company_name     = company_name,
            ticker           = ticker,
            sentiment_score  = sentiment_score,
            sentiment_label  = sentiment_label,
            trend            = trend,
            trend_strength   = trend_strength,
            risk_level       = risk_level,
            risk_score       = risk_score,
            current_price    = current_price,
            price_change_pct = price_change_pct,
            avg_volatility   = avg_volatility,
            analysis_from    = analysis_from,
            analysis_to      = analysis_to,
            bullish_days     = bullish_days,
            bearish_days     = bearish_days,
            total_news       = total_news,
        )
        prompt_json = json.dumps(payload, indent=2)
        print(f"  [PROMPT] Version {PROMPT_VERSION} built ({len(prompt_json)} chars).")

        # ── Step 2: Call LLM backend (priority: OpenAI → HF → Fallback) ──────
        raw_response = None
        backend_used  = "rule-based"

        if self.openai_key:
            print("  [LLM] Calling OpenAI GPT-4o ...")
            raw_response = _call_openai(prompt_json, self.openai_key)
            if raw_response:
                backend_used = "openai"

        if raw_response is None and self.hf_key:
            print("  [LLM] Calling HuggingFace Mistral-7B ...")
            raw_response = _call_huggingface(prompt_json, self.hf_key)
            if raw_response:
                backend_used = "huggingface"

        # ── Step 3: Parse / validate response ────────────────────────────────
        if raw_response:
            report_dict = _parse_llm_response(raw_response, payload)
        else:
            print("  [LLM] ⚠️  All LLM backends failed. Using rule-based fallback.")
            report_dict = _rule_based_fallback(payload)
            backend_used = "rule-based"

        # ── Step 4: Inject metadata ───────────────────────────────────────────
        report_dict["backend_used"]     = backend_used
        report_dict["prompt_version"]   = PROMPT_VERSION
        report_dict["report_version"]   = REPORT_VERSION
        report_dict["generated_at"]     = datetime.utcnow().isoformat() + "Z"

        print(f"  [REPORT] Report generated (backend={backend_used}).", flush=True)

        if return_dict:
            return report_dict

        return format_report(report_dict)

    def generate_batch(self, companies: list, delay_sec: float = 1.0) -> list:
        """
        Generates reports for a list of companies sequentially.
        Adds a delay between calls to respect rate limits.

        Args:
            companies  : List of dicts, each matching the kwargs of generate().
            delay_sec  : Seconds to wait between API calls (default 1.0).

        Returns:
            List of formatted report strings (one per company).
        """
        reports = []
        total   = len(companies)

        print(f"\n[BATCH] Generating reports for {total} companies ...")

        for i, company_kwargs in enumerate(companies, 1):
            print(f"\n[BATCH] [{i}/{total}] " + "-" * 40)
            try:
                report = self.generate(**company_kwargs)
                reports.append(report)
            except Exception as e:
                company_name = company_kwargs.get("company_name", "Unknown")
                print(f"  [BATCH] ❌ Failed for {company_name}: {e}")
                reports.append(f"ERROR: Could not generate report for {company_name}.")

            if i < total:
                time.sleep(delay_sec)

        print(f"\n[BATCH] Done: {len(reports)}/{total} reports generated.")
        return reports


# --------------------------------------------------------------------------- #
# SECTION 7 — Databricks Integration: Generate Reports from gold.stock_analysis#
# --------------------------------------------------------------------------- #

def generate_reports_from_spark(spark, openai_api_key: str = "",
                                 hf_api_key: str = "") -> list:
    """
    Reads gold.stock_analysis from Delta, generates one LLM report per
    company, and returns a list of formatted report strings.

    Intended to be called at the end of a Databricks pipeline run.

    Args:
        spark          : Active SparkSession.
        openai_api_key : OpenAI API key string.
        hf_api_key     : HuggingFace API token string.

    Returns:
        List of formatted report strings.
    """
    try:
        df = spark.read.table("gold.stock_analysis")
    except Exception as e:
        print(f"[SPARK] ❌ Could not read gold.stock_analysis: {e}")
        return []

    rows = df.collect()
    if not rows:
        print("[SPARK] ⚠️  gold.stock_analysis is empty.")
        return []

    gen = FinancialReportGenerator(
        openai_api_key = openai_api_key,
        hf_api_key     = hf_api_key,
    )

    companies = []
    for row in rows:
        companies.append({
            "company_name"     : row["company_name"],
            "ticker"           : row["ticker"],
            "sentiment_score"  : float(row["avg_sentiment_score"]  or 5.0),
            "sentiment_label"  : row["sentiment_label"]             or "Neutral",
            "trend"            : row["trend"]                       or "Sideways",
            "trend_strength"   : row["trend_strength"]              or "Weak",
            "risk_level"       : row["risk_level"]                  or "Medium",
            "risk_score"       : float(row["risk_score"]           or 5.0),
            "current_price"    : float(row["current_price"]        or 0.0),
            "price_change_pct" : float(row["price_change_pct"]     or 0.0),
            "avg_volatility"   : float(row["avg_volatility"]       or 0.0),
            "analysis_from"    : str(row["analysis_from"]),
            "analysis_to"      : str(row["analysis_to"]),
            "bullish_days"     : int(row["bullish_days"]           or 0),
            "bearish_days"     : int(row["bearish_days"]           or 0),
            "total_news"       : int(row["total_news_articles"]    or 0),
        })

    return gen.generate_batch(companies, delay_sec=1.5)


# --------------------------------------------------------------------------- #
# SECTION 8 — CLI Demo / Standalone Test                                       #
# --------------------------------------------------------------------------- #

if __name__ == "__main__":

    print("=" * 72)
    print("  Financial Report Generator - Demo Mode (Rule-Based Fallback)")
    print("=" * 72)

    # ── Sample data (mimics one row from gold.stock_analysis) ─────────────────
    SAMPLE_COMPANIES = [
        {
            "company_name"    : "Tata Motors",
            "ticker"          : "TATAMOTORS.NS",
            "sentiment_score" : 7.8,
            "sentiment_label" : "Positive",
            "trend"           : "Uptrend",
            "trend_strength"  : "Moderate",
            "risk_level"      : "Medium",
            "risk_score"      : 4.5,
            "current_price"   : 962.40,
            "price_change_pct": 9.2,
            "avg_volatility"  : 32.1,
            "analysis_from"   : "2024-11-01",
            "analysis_to"     : "2025-01-31",
            "bullish_days"    : 38,
            "bearish_days"    : 22,
            "total_news"      : 85,
        },
        {
            "company_name"    : "Ashok Leyland",
            "ticker"          : "ASHOKLEY.NS",
            "sentiment_score" : 3.4,
            "sentiment_label" : "Negative",
            "trend"           : "Downtrend",
            "trend_strength"  : "Strong",
            "risk_level"      : "High",
            "risk_score"      : 7.9,
            "current_price"   : 178.55,
            "price_change_pct": -14.6,
            "avg_volatility"  : 68.3,
            "analysis_from"   : "2024-11-01",
            "analysis_to"     : "2025-01-31",
            "bullish_days"    : 19,
            "bearish_days"    : 41,
            "total_news"      : 47,
        },
        {
            "company_name"    : "Maruti Suzuki",
            "ticker"          : "MARUTI.NS",
            "sentiment_score" : 5.5,
            "sentiment_label" : "Neutral",
            "trend"           : "Sideways",
            "trend_strength"  : "Weak",
            "risk_level"      : "Low",
            "risk_score"      : 2.8,
            "current_price"   : 11340.00,
            "price_change_pct": 1.3,
            "avg_volatility"  : 15.6,
            "analysis_from"   : "2024-11-01",
            "analysis_to"     : "2025-01-31",
            "bullish_days"    : 30,
            "bearish_days"    : 30,
            "total_news"      : 62,
        },
    ]

    # ── Read API keys from environment (set before running) ───────────────────
    OAI_KEY = os.environ.get("OPENAI_API_KEY", "")
    HF_KEY  = os.environ.get("HF_API_KEY",     "")

    gen = FinancialReportGenerator(
        openai_api_key = OAI_KEY,
        hf_api_key     = HF_KEY,
    )

    # ── Generate and print all reports ───────────────────────────────────────
    reports = gen.generate_batch(SAMPLE_COMPANIES, delay_sec=1.0)

    print("\n\n" + "=" * 72)
    print("  GENERATED REPORTS")
    print("=" * 72)
    for report in reports:
        print(report)
        print()
