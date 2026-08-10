"use client";

import React, { useState, useMemo } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";
import rehypeSlug from "rehype-slug";
import GithubSlugger from "github-slugger";
import { BookOpen, HelpCircle, List, Code2 } from "lucide-react";
import QAAccordionViewer from "./QAAccordionViewer";
import ReadAloudButton from "./ReadAloudButton";


interface TopicViewerProps {
  mainContent: string | null;
  qaContent: string | null;
  codeContent?: string | null;
  header: React.ReactNode;
  footer: React.ReactNode;
}

export default function TopicViewer({ mainContent, qaContent, codeContent, header, footer }: TopicViewerProps) {
  const [activeTab, setActiveTab] = useState<"content" | "code" | "qa">("content");

  const currentContent = activeTab === "content" ? mainContent : activeTab === "code" ? codeContent : qaContent;

  const headings = useMemo(() => {
    if (activeTab !== "content" || !mainContent) return [];
    
    // Remove fenced code blocks so comments starting with # aren't treated as headings
    const contentWithoutCodeBlocks = mainContent.replace(/```[\s\S]*?```/g, '');
    
    const slugger = new GithubSlugger();
    const headingRegex = /^(#{1,3})\s+(.+)$/gm;
    let match;
    const items = [];
    while ((match = headingRegex.exec(contentWithoutCodeBlocks)) !== null) {
      const depth = match[1].length;
      let text = match[2].trim();
      text = text.replace(/[*_~`]/g, '');
      const slug = slugger.slug(text);
      items.push({ depth, text, slug });
    }
    return items;
  }, [currentContent]);

  return (
    <div className="max-w-[1400px] mx-auto w-full flex flex-col xl:flex-row gap-10 items-start px-4 sm:px-6 lg:px-8">
      <div className="flex-1 w-full max-w-[900px] mx-auto xl:mx-0">
        {header}
        
        {(!mainContent && !qaContent) ? (
          <div className="pb-16 space-y-8">
            <div className="rounded-2xl border border-border bg-card shadow-sm p-10 min-h-[400px] flex flex-col items-center justify-center text-center">
               <div className="w-20 h-20 rounded-full bg-muted flex items-center justify-center mb-6">
                 <BookOpen className="w-10 h-10 text-muted-foreground/50" />
               </div>
               <h3 className="text-2xl font-bold text-foreground mb-3">Content Coming Soon</h3>
               <p className="text-muted-foreground max-w-lg mx-auto text-lg leading-relaxed">
                 This is where the detailed theory, formulas, code snippets, and specific examples for the topic will be displayed.
               </p>
            </div>
          </div>
        ) : (
          <>
            <div className="mb-6 flex flex-wrap gap-4 items-center justify-between w-full">
              <div className="flex items-center gap-2 sm:gap-4 bg-muted/50 p-1.5 rounded-xl border border-border w-max overflow-x-auto">
                <button
                  onClick={() => setActiveTab("content")}
                  className={`flex items-center gap-2 px-4 sm:px-6 py-2 sm:py-2.5 rounded-lg font-medium transition-all ${
                    activeTab === "content" 
                      ? "bg-background text-foreground shadow-sm ring-1 ring-border" 
                      : "text-muted-foreground hover:text-foreground hover:bg-muted"
                  }`}
                >
                  <BookOpen className="w-4 h-4" />
                  Content
                </button>
                {codeContent && (
                  <button
                    onClick={() => setActiveTab("code")}
                    className={`flex items-center gap-2 px-4 sm:px-6 py-2 sm:py-2.5 rounded-lg font-medium transition-all ${
                      activeTab === "code" 
                        ? "bg-background text-foreground shadow-sm ring-1 ring-border" 
                        : "text-muted-foreground hover:text-foreground hover:bg-muted"
                    }`}
                  >
                    <Code2 className="w-4 h-4" />
                    Code
                  </button>
                )}
                <button
                  onClick={() => setActiveTab("qa")}
                  className={`flex items-center gap-2 px-4 sm:px-6 py-2 sm:py-2.5 rounded-lg font-medium transition-all ${
                    activeTab === "qa" 
                      ? "bg-background text-foreground shadow-sm ring-1 ring-border" 
                      : "text-muted-foreground hover:text-foreground hover:bg-muted"
                  }`}
                >
                  <HelpCircle className="w-4 h-4" />
                  Q&A
                </button>
              </div>
              
              <ReadAloudButton text={currentContent || ""} />
            </div>

            <div className="pb-16 space-y-8">
              {activeTab === "qa" ? (
                <QAAccordionViewer content={qaContent || ""} />
              ) : (
                <div className="rounded-2xl border border-border bg-card shadow-sm p-8 prose prose-emerald dark:prose-invert max-w-none prose-headings:scroll-mt-24">
                  {(activeTab === "content" ? mainContent : codeContent) ? (
                    <ReactMarkdown
                      remarkPlugins={[remarkGfm, remarkMath]}
                      rehypePlugins={[rehypeKatex, rehypeSlug]}
                    >
                      {activeTab === "content" ? mainContent : codeContent}
                    </ReactMarkdown>
                  ) : (
                    <div className="flex flex-col items-center justify-center py-12 text-center">
                      {activeTab === "code" ? (
                        <>
                          <Code2 className="w-12 h-12 text-muted-foreground/30 mb-4" />
                          <h3 className="text-xl font-bold text-foreground mb-2">No Code Available</h3>
                          <p className="text-muted-foreground">There are no code examples available for this topic yet.</p>
                        </>
                      ) : (
                        <>
                          <BookOpen className="w-12 h-12 text-muted-foreground/30 mb-4" />
                          <h3 className="text-xl font-bold text-foreground mb-2">No Content Available</h3>
                          <p className="text-muted-foreground">There is no content available for this topic yet.</p>
                        </>
                      )}
                    </div>
                  )}
                </div>
              )}
            </div>
          </>
        )}

        {footer}
      </div>

      {headings.length > 0 && (
        <div className="hidden xl:block w-[400px] flex-shrink-0 pt-2 pb-10 sticky top-8">
          <div className="flex items-center gap-2 mb-6">
            <List className="w-4 h-4 text-muted-foreground" />
            <h3 className="text-sm font-bold uppercase tracking-wider text-muted-foreground">On this page</h3>
          </div>
          <ul className="space-y-1.5 text-sm border-l-2 border-border/40 relative">
            {headings.map((h, i) => (
              <li key={i} style={{ paddingLeft: `${(h.depth - 1) * 1}rem` }}>
                <a 
                  href={`#${h.slug}`} 
                  className="block py-1 pl-4 -ml-[2px] border-l-2 border-transparent hover:border-primary text-muted-foreground hover:text-foreground transition-colors leading-snug"
                >
                  {h.text}
                </a>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}
