import React from "react";
import PageContainer from "@/components/PageContainer";
import Breadcrumb from "@/components/Breadcrumb";
import Link from "next/link";
import { ArrowLeft, ArrowRight, BookOpen } from "lucide-react";
import Button from "@/components/Button";
import checklistData from "@/data/checklist-basic.json";
import fs from "fs/promises";
import path from "path";
import TopicViewer from "@/components/TopicViewer";

const { items: checklistItems } = checklistData;

export default async function ItemDetailPage({ params }: { params: Promise<{ slug: string, itemId: string }> }) {
  const { slug, itemId } = await params;
  
  const topicTitle = slug === "computer-vision" ? "Computer Vision" : slug;
  const index = parseInt(itemId, 10);
  const itemText = checklistItems[index] || "Unknown Topic";
  
  const hasNext = index < checklistItems.length - 1;

  let markdownContent = null;
  try {
    const foldersMapPath = path.join(process.cwd(), "src", "content", "computer-vision-basic", "folders.json");
    const foldersList = JSON.parse(await fs.readFile(foldersMapPath, "utf-8"));
    
    if (index >= 0 && index < foldersList.length) {
      const folderName = foldersList[index];
      const filePath = path.join(process.cwd(), "src", "content", "computer-vision-basic", folderName, "docs", "en.md");
      markdownContent = await fs.readFile(filePath, "utf-8");
    }
  } catch (e) {
    console.error("Failed to load markdown from new structure", e);
  }

  let mainContent = markdownContent;
  let qaContent = null;

  if (markdownContent) {
    const qaRegex = /(?:^|\n)(##\s+(?:\d+\.\s+)?(?:Interview Preparation|Q&A|Questions and Answers|FAQ))([\s\S]*?)(?=\n##\s+|$)/gi;
    let match;
    const qaChunks = [];
    while ((match = qaRegex.exec(markdownContent)) !== null) {
      qaChunks.push(match[1] + match[2]);
      if (mainContent) {
        mainContent = mainContent.replace(match[0], '');
      }
    }
    if (qaChunks.length > 0) {
      qaContent = qaChunks.join('\n\n');
    }
  }

  const header = (
    <div className="w-full">
      <Breadcrumb
        key="breadcrumb"
        items={[
          { label: "Domains", href: "/topics" },
          { label: topicTitle, href: `/topics/${slug}` },
          { label: "Checklist - Basic", href: `/topics/${slug}/checklist-basic` },
          { label: `Item ${index + 1}`, href: `/topics/${slug}/checklist-basic/${itemId}` },
        ]}
      />

      <div key="header-content" className="mb-10 pb-8 border-b border-border">
        <div key="header-row" className="flex items-center gap-4 mb-6">
          <div key="header-icon" className="w-12 h-12 rounded-xl bg-primary/10 flex items-center justify-center text-primary flex-shrink-0">
            <BookOpen key="book-icon" className="w-6 h-6" />
          </div>
          <h1 key="header-title" className="text-2xl md:text-3xl font-extrabold tracking-tight leading-tight">{itemText}</h1>
        </div>
        <p key="header-desc" className="text-lg text-muted-foreground">
          Theory, code snippets, mathematical foundations, and detailed notes for this specific topic.
        </p>
      </div>
    </div>
  );

  const footer = (
    <div className="border-t border-border pt-10 pb-20 flex flex-col sm:flex-row justify-between items-center gap-6">
      <Link key="back-link" href={`/topics/${slug}/checklist-basic`} className="w-full sm:w-auto">
        <Button key="back-btn" variant="secondary" className="rounded-full w-full sm:w-auto">
          <ArrowLeft key="left-arrow" className="w-4 h-4 mr-2" />
          Back to Checklist
        </Button>
      </Link>
      
      <React.Fragment key="next-link-container">
        {hasNext && (
          <Link key="next-link" href={`/topics/${slug}/checklist-basic/${index + 1}`} className="w-full sm:w-auto">
            <Button key="next-btn" className="rounded-full w-full sm:w-auto shadow-lg shadow-primary/20">
              Next Topic
              <ArrowRight key="right-arrow" className="w-4 h-4 ml-2" />
            </Button>
          </Link>
        )}
      </React.Fragment>
    </div>
  );

  return (
    <PageContainer>
      <TopicViewer 
        mainContent={mainContent} 
        qaContent={qaContent} 
        header={header} 
        footer={footer} 
      />
    </PageContainer>
  );
}
