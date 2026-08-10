"use client";

import { Check, Copy } from "lucide-react";
import { useState } from "react";
import { cn } from "@/utils/cn";

interface CodeBlockProps {
  language: string;
  code: string;
  className?: string;
}

export default function CodeBlock({ language, code, className }: CodeBlockProps) {
  const [isCopied, setIsCopied] = useState(false);

  const copyToClipboard = async () => {
    await navigator.clipboard.writeText(code);
    setIsCopied(true);
    setTimeout(() => setIsCopied(false), 2000);
  };

  return (
    <div className={cn("relative my-6 rounded-xl overflow-hidden bg-slate-900 border border-slate-800", className)}>
      <div className="flex items-center justify-between px-4 py-2 bg-slate-900/50 border-b border-slate-800">
        <span className="text-xs font-mono text-slate-400">{language}</span>
        <button
          onClick={copyToClipboard}
          className="p-1.5 text-slate-400 hover:text-slate-100 transition-colors rounded-md hover:bg-slate-800"
          aria-label="Copy code"
        >
          {isCopied ? <Check className="w-4 h-4 text-green-400" /> : <Copy className="w-4 h-4" />}
        </button>
      </div>
      <div className="p-4 overflow-x-auto">
        <pre className="text-sm text-slate-50 font-mono !bg-transparent !m-0 !p-0">
          <code>{code}</code>
        </pre>
      </div>
    </div>
  );
}
