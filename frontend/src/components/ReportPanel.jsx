import React from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

export default function ReportPanel({ markdown }) {
  return (
    <div className="text-slate-300 text-sm leading-relaxed space-y-4">
      <ReactMarkdown 
        remarkPlugins={[remarkGfm]}
        components={{
          h2: ({node, ...props}) => <h2 className="text-base font-bold text-white mt-6 mb-2 border-b border-slate-700/50 pb-1" {...props} />,
          h3: ({node, ...props}) => <h3 className="text-sm font-bold text-slate-100 mt-4 mb-2" {...props} />,
          p: ({node, ...props}) => <p className="mb-4 text-slate-400" {...props} />,
          strong: ({node, ...props}) => <strong className="font-bold text-primary" {...props} />,
          ul: ({node, ...props}) => <ul className="list-disc list-inside mb-4 space-y-1" {...props} />,
          li: ({node, ...props}) => <li className="text-slate-400" {...props} />,
        }}
      >
        {markdown}
      </ReactMarkdown>
    </div>
  );
}

