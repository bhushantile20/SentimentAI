import React, { useState, useEffect } from "react";
import StockChart from "./StockChart";
import SentimentCard from "./SentimentCard";
import ReportPanel from "./ReportPanel";
import {
  BrainCircuit,
  TrendingUp,
  AlertCircle,
  RefreshCcw,
} from "lucide-react";

export default function Dashboard() {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  const [ticker, setTicker] = useState("TATAMOTORS.NS");

  useEffect(() => {
    const fetchData = async () => {
      setLoading(true);
      try {
        const response = await fetch(
          `http://localhost:8000/api/gold-data/?ticker=${ticker}`,
        );
        if (!response.ok) throw new Error("Failed to fetch data from API");
        const result = await response.json();
        if (result.length === 0)
          throw new Error("No data found for this ticker");
        setData(result);
        setError(null);
      } catch (err) {
        setError(err.message);
      } finally {
        setLoading(false);
      }
    };
    fetchData();
  }, [ticker]);

  if (loading) {
    return (
      <div className="flex flex-col items-center justify-center min-h-[400px] gap-4">
        <RefreshCcw className="w-10 h-10 text-primary animate-spin" />
        <p className="text-slate-400 font-medium animate-pulse">
          Analyzing market sentiment...
        </p>
      </div>
    );
  }

  if (error) {
    return (
      <div className="bg-red-500/10 border border-red-500/20 rounded-2xl p-10 text-center max-w-md mx-auto my-12">
        <AlertCircle className="w-12 h-12 text-red-500 mx-auto mb-4" />
        <h3 className="text-xl font-bold text-white mb-2">Connection Error</h3>
        <p className="text-red-400/80 mb-6">
          We couldn't reach the analysis server. Please check if the Django
          backend is running.
        </p>
        <button
          onClick={() => window.location.reload()}
          className="px-6 py-2.5 bg-red-500 text-white font-semibold rounded-xl hover:bg-red-600 active:scale-95 transition-all"
        >
          Try Again
        </button>
      </div>
    );
  }

  // Get the latest record for sentiment and report
  const latest = data[data.length - 1] || {
    sentiment_score: 0,
    label: "N/A",
    description: "No data available",
    report: "No report available",
    symbol: "STOCK",
  };

  // Prepare chart data from the list of results
  const chartData = {
    labels: data.map((item) => item.date),
    datasets: [
      {
        label: "Sentiment Score",
        data: data.map((item) => item.sentiment_score),
        borderColor: "#3B82F6",
        backgroundColor: "rgba(59, 130, 246, 0.1)",
        tension: 0.4,
        fill: true,
        pointBackgroundColor: "#3B82F6",
        pointBorderColor: "#fff",
        pointBorderWidth: 2,
        pointRadius: 4,
        pointHoverRadius: 6,
      },
    ],
  };

  const sentiment = {
    score: latest.sentiment_score,
    label:
      latest.sentiment_score >= 7.5
        ? "Positive"
        : latest.sentiment_score >= 5
          ? "Neutral"
          : "Negative",
    description: `Current sentiment for ${latest.symbol || "Stock"}`,
  };

  const tickers = [
    "TATAMOTORS.NS",
    "MARUTI.NS",
    "M&M.NS",
    "ASHOKLEY.NS",
    "BAJAJ-AUTO.NS",
  ];

  return (
    <div className="space-y-6">
      <div className="flex items-center gap-4 bg-slate-800/40 backdrop-blur-md border border-slate-700/50 rounded-2xl p-4 shadow-xl">
        <span className="text-sm font-medium text-slate-400">
          Select Asset:
        </span>
        <div className="flex flex-wrap gap-2">
          {tickers.map((t) => (
            <button
              key={t}
              onClick={() => setTicker(t)}
              className={`px-4 py-1.5 rounded-xl text-xs font-bold transition-all ${
                ticker === t
                  ? "bg-primary text-white shadow-lg shadow-primary/20"
                  : "bg-slate-700/50 text-slate-400 hover:bg-slate-700 hover:text-slate-200"
              }`}
            >
              {t.replace(".NS", "")}
            </button>
          ))}
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Stock Trend Graph - Takes 2 columns on large screens */}
        <div className="lg:col-span-2 bg-slate-800/40 backdrop-blur-md border border-slate-700/50 rounded-2xl p-6 shadow-xl hover:border-slate-600/50 transition-colors">
          <div className="flex items-center justify-between mb-8">
            <div className="flex items-center gap-3">
              <div className="p-2 rounded-xl bg-primary/20 text-primary">
                <TrendingUp className="w-5 h-5" />
              </div>
              <div>
                <h3 className="text-lg font-semibold text-white">
                  Sentiment Evolution
                </h3>
                <p className="text-sm text-slate-400">
                  {latest.symbol || "Stock"} • Time Series Analysis
                </p>
              </div>
            </div>
            <div className="flex items-center gap-2">
              <span
                className={`px-3 py-1 rounded-full ${latest.sentiment_score >= 5 ? "bg-green-500/10 text-green-400" : "bg-red-500/10 text-red-400"} text-xs font-bold border ${latest.sentiment_score >= 5 ? "border-green-500/20" : "border-red-500/20"}`}
              >
                {latest.sentiment_score.toFixed(1)} / 10.0
              </span>
            </div>
          </div>
          <div className="h-[320px]">
            <StockChart data={chartData} />
          </div>
        </div>

        {/* Right Column: Sentiment and AI Report */}
        <div className="flex flex-col gap-6">
          {/* Sentiment Card */}
          <div className="bg-slate-800/40 backdrop-blur-md border border-slate-700/50 rounded-2xl p-6 shadow-xl hover:border-slate-600/50 transition-colors">
            <h3 className="text-lg font-semibold text-white mb-6">
              Real-time Sentiment
            </h3>
            <SentimentCard {...sentiment} />
          </div>

          {/* AI Report Card */}
          <div className="flex-1 bg-slate-800/40 backdrop-blur-md border border-slate-700/50 rounded-2xl p-6 shadow-xl overflow-hidden flex flex-col hover:border-slate-600/50 transition-colors">
            <div className="flex items-center gap-3 mb-6">
              <div className="p-2 rounded-xl bg-accent/20 text-accent">
                <BrainCircuit className="w-5 h-5" />
              </div>
              <h3 className="text-lg font-semibold text-white">
                AI Analyst Insights
              </h3>
            </div>
            <div className="flex-1 overflow-y-auto pr-2 custom-scrollbar">
              <ReportPanel markdown={latest.report} />
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
