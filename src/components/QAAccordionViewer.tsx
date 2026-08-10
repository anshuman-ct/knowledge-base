"use client";

import React, { useState, useMemo } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";
import { ChevronDown, ChevronRight, HelpCircle } from "lucide-react";

interface QASection {
  title: string;
  preamble: string;
  questions: QAItem[];
}

interface QAItem {
  title: string;
  body: string;
}

interface QAAccordionViewerProps {
  content: string;
}

export default function QAAccordionViewer({ content }: QAAccordionViewerProps) {
  const parsedSections = useMemo(() => {
    const sections: QASection[] = [];
    const sectionChunks = content.split(/(?=### )/);

    sectionChunks.forEach((chunk) => {
      if (!chunk.trim()) return;

      let sectionTitle = "";
      let sectionContent = chunk;

      if (chunk.startsWith("### ")) {
        const newlineIdx = chunk.indexOf("\n");
        sectionTitle = chunk.substring(4, newlineIdx).trim();
        sectionContent = chunk.substring(newlineIdx);
      }

      // Split content by "**Question "
      const questionChunks = sectionContent.split(/(?=\*\*Question [0-9.]+[:])/);

      const questions: QAItem[] = [];
      let preamble = "";

      questionChunks.forEach((qChunk) => {
        if (qChunk.startsWith("**Question ")) {
          const titleEnd = qChunk.indexOf("**", 2);
          if (titleEnd !== -1) {
            const title = qChunk.substring(2, titleEnd).trim();
            const body = qChunk.substring(titleEnd + 2).trim();
            questions.push({ title, body });
          } else {
            preamble += qChunk;
          }
        } else {
          preamble += qChunk;
        }
      });

      if (sectionTitle || questions.length > 0 || preamble.trim()) {
        sections.push({ title: sectionTitle, preamble: preamble.trim(), questions });
      }
    });

    return sections;
  }, [content]);

  // State to track expanded questions. Keyed by `${sectionIndex}-${questionIndex}`
  const [expandedQs, setExpandedQs] = useState<Record<string, boolean>>({});

  const toggleQuestion = (sectionIdx: number, qIdx: number) => {
    const key = `${sectionIdx}-${qIdx}`;
    setExpandedQs((prev) => ({
      ...prev,
      [key]: !prev[key],
    }));
  };

  const expandAll = () => {
    const allExpanded: Record<string, boolean> = {};
    parsedSections.forEach((s, sIdx) => {
      s.questions.forEach((_, qIdx) => {
        allExpanded[`${sIdx}-${qIdx}`] = true;
      });
    });
    setExpandedQs(allExpanded);
  };

  const collapseAll = () => {
    setExpandedQs({});
  };

  if (!content) {
    return (
      <div className="flex flex-col items-center justify-center py-16 text-center bg-card rounded-2xl border border-border shadow-sm">
        <HelpCircle className="w-12 h-12 text-muted-foreground/30 mb-4" />
        <h3 className="text-xl font-bold text-foreground mb-2">No Q&A Available</h3>
        <p className="text-muted-foreground">There are no questions and answers generated for this topic yet.</p>
      </div>
    );
  }

  return (
    <div className="w-full space-y-10">
      <div className="flex justify-end gap-3 mb-2">
        <button 
          onClick={expandAll}
          className="text-xs font-medium text-muted-foreground hover:text-primary transition-colors px-3 py-1.5 rounded-md hover:bg-muted"
        >
          Expand All
        </button>
        <button 
          onClick={collapseAll}
          className="text-xs font-medium text-muted-foreground hover:text-primary transition-colors px-3 py-1.5 rounded-md hover:bg-muted"
        >
          Collapse All
        </button>
      </div>

      {parsedSections.map((section, sIdx) => (
        <div key={sIdx} className="space-y-6">
          {/* Section Header */}
          {section.title && (
            <div className="flex items-center gap-3 pb-2 border-b border-border/60">
              <div className="p-2 bg-primary/10 rounded-lg text-primary">
                <HelpCircle className="w-5 h-5" />
              </div>
              <h2 className="text-2xl font-bold text-foreground tracking-tight">{section.title}</h2>
            </div>
          )}

          {/* Section Preamble (if any) */}
          {section.preamble && (
            <div className="prose prose-emerald dark:prose-invert max-w-none text-muted-foreground">
              <ReactMarkdown remarkPlugins={[remarkGfm, remarkMath]} rehypePlugins={[rehypeKatex]}>
                {section.preamble.replace(/^## Q&A/i, '')}
              </ReactMarkdown>
            </div>
          )}

          {/* Questions List */}
          {section.questions.length > 0 && (
            <div className="space-y-4">
              {section.questions.map((q, qIdx) => {
                const isExpanded = expandedQs[`${sIdx}-${qIdx}`];
                
                return (
                  <div 
                    key={qIdx} 
                    className={`group rounded-xl border transition-all duration-300 overflow-hidden ${
                      isExpanded 
                        ? 'border-primary/30 bg-card shadow-md ring-1 ring-primary/10' 
                        : 'border-border/60 bg-card hover:border-primary/40 hover:shadow-sm'
                    }`}
                  >
                    <button
                      onClick={() => toggleQuestion(sIdx, qIdx)}
                      className="w-full flex items-start text-left px-5 py-5 sm:px-6 gap-4 outline-none focus-visible:ring-2 focus-visible:ring-primary/50"
                    >
                      <div className={`mt-0.5 transition-transform duration-300 ${isExpanded ? 'text-primary' : 'text-muted-foreground group-hover:text-primary'}`}>
                        {isExpanded ? <ChevronDown className="w-5 h-5" /> : <ChevronRight className="w-5 h-5" />}
                      </div>
                      <div className="flex-1">
                        <h3 className={`text-lg sm:text-xl font-semibold leading-tight transition-colors ${
                          isExpanded ? 'text-foreground' : 'text-foreground/90 group-hover:text-foreground'
                        }`}>
                          {q.title}
                        </h3>
                      </div>
                    </button>

                    <div 
                      className={`grid transition-all duration-300 ease-in-out ${
                        isExpanded ? 'grid-rows-[1fr] opacity-100' : 'grid-rows-[0fr] opacity-0'
                      }`}
                    >
                      <div className="overflow-hidden">
                        <div className="px-5 pb-6 sm:px-6 sm:pb-8 pt-2">
                          <div className="prose prose-emerald dark:prose-invert max-w-none prose-p:leading-relaxed prose-pre:bg-muted/50 prose-pre:border prose-pre:border-border prose-headings:text-foreground/90 prose-strong:text-foreground">
                            <ReactMarkdown remarkPlugins={[remarkGfm, remarkMath]} rehypePlugins={[rehypeKatex]}>
                              {q.body}
                            </ReactMarkdown>
                          </div>
                        </div>
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      ))}
    </div>
  );
}
