import PageContainer from "@/components/PageContainer";
import Breadcrumb from "@/components/Breadcrumb";
import Link from "next/link";
import { ArrowLeft, ArrowRight, BookOpen } from "lucide-react";
import Button from "@/components/Button";
import transformerChecklist from "@/data/transformer-checklist.json";
import fs from "fs/promises";
import path from "path";
import TopicViewer from "@/components/TopicViewer";

export default async function ChecklistItemPage({ params }: { params: Promise<{ slug: string, itemId: string }> }) {
  const { slug, itemId } = await params;
  const index = parseInt(itemId, 10);
  
  if (isNaN(index) || index < 0 || index >= transformerChecklist.items.length) {
    return (
      <PageContainer>
        <div className="max-w-[800px] mx-auto w-full text-center py-20">
          <h1 className="text-2xl font-bold mb-4">Item not found</h1>
          <Link href={`/topics/${slug}/checklist`}>
            <Button variant="outline">Back to Checklist</Button>
          </Link>
        </div>
      </PageContainer>
    );
  }

  const topicTitle = "Transformers";
  const itemText = transformerChecklist.items[index] || "Unknown Topic";
  const hasNext = index < transformerChecklist.items.length - 1;
  const hasPrev = index > 0;

  let mainContent = null;
  try {
    const mdPath = path.join(process.cwd(), "src", "content", "transformers", "checklist", `${index}.md`);
    mainContent = await fs.readFile(mdPath, "utf-8");
  } catch (err) {
    // File not found
  }

  const headerContent = (
    <div key="header-root" className="max-w-[800px] mx-auto w-full pt-8">
      <Breadcrumb
        key="breadcrumb"
        items={[
          { label: "Domains", href: "/topics" },
          { label: topicTitle, href: `/topics/${slug}` },
          { label: "Checklist", href: `/topics/${slug}/checklist` },
          { label: `Item ${index + 1}`, href: `/topics/${slug}/checklist/${itemId}` },
        ]}
      />

      <div key="title-section" className="mb-12 mt-6">
        <div key="badge" className="inline-flex items-center rounded-full bg-primary/10 px-3 py-1 text-sm font-medium text-primary mb-6">
          <BookOpen key="icon" className="w-4 h-4 mr-2" />
          <span key="text">Item {index + 1} of {transformerChecklist.items.length}</span>
        </div>
        <h1 key="heading" className="text-3xl md:text-5xl font-extrabold tracking-tight leading-tight mb-6">
          {itemText}
        </h1>
      </div>
    </div>
  );

  const footerContent = (
    <div key="footer-root" className="max-w-[800px] mx-auto w-full">
      <div key="footer-flex" className="flex flex-col sm:flex-row items-center justify-between gap-4 border-t border-border pt-8 pb-20">
        <Link key="back" href={`/topics/${slug}/checklist`} className="w-full sm:w-auto">
          <Button key="back-btn" variant="secondary" className="w-full rounded-full">
            <ArrowLeft key="icon" className="w-4 h-4 mr-2" />
            <span key="text">Back to Checklist</span>
          </Button>
        </Link>
        
        <div key="nav" className="flex gap-4 w-full sm:w-auto">
          {hasPrev && (
            <Link key="prev" href={`/topics/${slug}/checklist/${index - 1}`} className="flex-1 sm:flex-none">
              <Button key="prev-btn" variant="outline" className="w-full rounded-full">
                Previous
              </Button>
            </Link>
          )}
          
          {hasNext && (
            <Link key="next" href={`/topics/${slug}/checklist/${index + 1}`} className="flex-1 sm:flex-none">
              <Button key="next-btn" className="w-full rounded-full shadow-md shadow-primary/20">
                <span key="text">Next Topic</span>
                <ArrowRight key="icon" className="w-4 h-4 ml-2" />
              </Button>
            </Link>
          )}
        </div>
      </div>
    </div>
  );

  if (mainContent) {
    return (
      <TopicViewer 
        mainContent={mainContent} 
        qaContent={null} 
        codeContent={null}
        header={headerContent}
        footer={footerContent}
      />
    );
  }

  return (
    <PageContainer>
      {headerContent}
      <div className="max-w-[800px] mx-auto w-full">
        <div className="prose prose-zinc dark:prose-invert max-w-none mb-16">
          <div className="p-8 rounded-2xl bg-muted/30 border border-border flex items-center justify-center text-muted-foreground text-lg min-h-[300px]">
            Content for this topic is currently being drafted. Please check back later.
          </div>
        </div>
      </div>
      {footerContent}
    </PageContainer>
  );
}
