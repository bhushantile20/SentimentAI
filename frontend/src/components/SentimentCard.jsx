import React from "react";

export default function SentimentCard({ score, label, description }) {
  const colorClass = 
    score >= 7.5 ? "text-green-400" : 
    score >= 5 ? "text-yellow-400" : 
    "text-red-400";
  
  const bgClass = 
    score >= 7.5 ? "bg-green-400/10 border-green-400/20" : 
    score >= 5 ? "bg-yellow-400/10 border-yellow-400/20" : 
    "bg-red-400/10 border-red-400/20";

  return (
    <div className="flex flex-col items-center">
      <div className={`relative w-32 h-32 flex items-center justify-center rounded-full border-4 border-slate-700/50 mb-4`}>
        {/* Simple SVG ring to show progress */}
        <svg className="absolute inset-0 w-full h-full -rotate-90">
          <circle
            cx="64"
            cy="64"
            r="60"
            fill="none"
            stroke="currentColor"
            strokeWidth="8"
            strokeDasharray={2 * Math.PI * 60}
            strokeDashoffset={2 * Math.PI * 60 * (1 - score / 10)}
            className={`${colorClass.replace('text', 'stroke')} transition-all duration-1000 ease-out`}
          />
        </svg>
        <div className="text-center z-10">
          <span className={`text-3xl font-bold ${colorClass}`}>{score.toFixed(1)}</span>
          <p className="text-[10px] text-slate-400 uppercase tracking-wider font-semibold">Scale 0-10</p>
        </div>
      </div>
      
      <div className={`w-full px-4 py-2 rounded-xl border ${bgClass} text-center mb-4`}>
        <span className={`text-sm font-bold uppercase tracking-widest ${colorClass}`}>
          {label}
        </span>
      </div>
      
      <p className="text-sm text-slate-400 text-center leading-relaxed italic">
        "{description}"
      </p>
    </div>
  );
}

