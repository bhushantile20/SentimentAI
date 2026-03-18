from django.http import JsonResponse
from django.conf import settings
from databricks import sql
import pandas as pd
from pydantic import BaseModel, ValidationError, Field
from typing import List, Optional
from django.views.decorators.cache import cache_page
from datetime import date, datetime

class StockSentiment(BaseModel):
    ticker: str
    company_name: Optional[str] = None
    trade_date: date
    close: float
    price_change_pct: Optional[float] = None
    avg_sentiment_numeric: Optional[float] = Field(None, alias="avg_sentiment_numeric")
    sentiment_ma7: Optional[float] = None
    article_count: Optional[int] = 0
    report: Optional[str] = "AI analysis is being generated for this period..."
    
    # Using model_config for Pydantic v2
    model_config = {
        "populate_by_name": True,
        "arbitrary_types_allowed": True
    }

@cache_page(900)
def get_gold_data(request):
    """
    Fetches the latest stock sentiment data from the Databricks Gold layer
    and returns it as a JSON response. Provides mock data if credentials are missing.
    """
    ticker = request.GET.get('ticker', 'TATAMOTORS.NS')
    
    # Check if we have credentials; if not, serve high-quality mock data
    if not all([settings.DATABRICKS_SERVER_HOSTNAME, settings.DATABRICKS_HTTP_PATH, settings.DATABRICKS_ACCESS_TOKEN]):
        import random
        from datetime import timedelta
        
        # Generate 30 days of mock data
        mock_data = []
        base_date = date.today() - timedelta(days=30)
        
        # Adjust base price/sentiment based on ticker for realism
        price_seeds = {
            "TATAMOTORS.NS": 900,
            "MARUTI.NS": 12000,
            "M&M.NS": 2800,
            "ASHOKLEY.NS": 210,
            "BAJAJ-AUTO.NS": 10500
        }
        base_price = price_seeds.get(ticker, 1000)
        
        for i in range(31):
            curr_date = base_date + timedelta(days=i)
            # Random walk for sentiment (0-10)
            sentiment_score = round(max(2.0, min(9.5, 6.0 + random.uniform(-2, 3) + (i * 0.05))), 2)
            # Price roughly follows sentiment
            price_change = (sentiment_score - 5) * 0.005 + random.uniform(-0.01, 0.01)
            base_price *= (1 + price_change)
            
            mock_data.append({
                "ticker": ticker,
                "trade_date": curr_date.strftime("%Y-%m-%d"),
                "date": curr_date.strftime("%Y-%m-%d"),
                "symbol": ticker,
                "close": round(base_price, 2),
                "sentiment_score": sentiment_score,
                "avg_sentiment_numeric": sentiment_score,
                "report": f"### Analysis for {curr_date}\n\n**Market Sentiment**: { 'Positive' if sentiment_score > 7 else 'Neutral' if sentiment_score > 4 else 'Negative' }\n\nThe stock is showing { 'strong' if sentiment_score > 8 else 'moderate' } momentum based on social signals and news volume. Volume is { 'increasing' if random.random() > 0.5 else 'stable' }."
            })
            
        return JsonResponse(mock_data, safe=False)

    try:
        with sql.connect(
            server_hostname=settings.DATABRICKS_SERVER_HOSTNAME,
            http_path=settings.DATABRICKS_HTTP_PATH,
            access_token=settings.DATABRICKS_ACCESS_TOKEN,
        ) as connection:
            with connection.cursor() as cursor:
                # Query the sentiment_metrics table for the specific ticker
                query = f"SELECT * FROM gold.sentiment_metrics WHERE ticker = '{ticker}' ORDER BY trade_date ASC"
                cursor.execute(query)
                result = cursor.fetchall()

                # Convert the result to a pandas DataFrame
                df = pd.DataFrame(result, columns=[desc[0] for desc in cursor.description])

                # Convert the DataFrame to a list of dictionaries
                data = df.to_dict(orient="records")

                # Validate the data using the pydantic model
                try:
                    validated_data = []
                    for item in data:
                        # Handle potential nulls and type conversions
                        validated_data.append(StockSentiment(**item))
                    
                    # Transform for frontend: include 'date' and 'sentiment_score' aliases
                    response_data = []
                    for item in validated_data:
                        d = item.model_dump()
                        d['date'] = item.trade_date.strftime("%Y-%m-%d") # Format date for frontend
                        d['symbol'] = item.ticker # Frontend expects 'symbol'
                        d['sentiment_score'] = item.avg_sentiment_numeric or 0.0
                        response_data.append(d)
                        
                    return JsonResponse(response_data, safe=False)
                except ValidationError as e:
                    return JsonResponse({"error": f"Data validation error: {e}"}, status=500)

    except sql.exc.Error as e:
        return JsonResponse({"error": f"Databricks SQL error: {e}"}, status=500)

    except Exception as e:
        return JsonResponse({"error": f"An unexpected error occurred: {e}"}, status=500)
