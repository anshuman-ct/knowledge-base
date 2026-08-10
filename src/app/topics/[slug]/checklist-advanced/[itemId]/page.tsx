import PageContainer from "@/components/PageContainer";
import Breadcrumb from "@/components/Breadcrumb";
import Link from "next/link";
import { ArrowLeft, ArrowRight, BookOpen } from "lucide-react";
import Button from "@/components/Button";
import checklistItems from "@/data/checklist.json";

export default async function ItemDetailPage({ params }: { params: Promise<{ slug: string, itemId: string }> }) {
  const { slug, itemId } = await params;
  
  const topicTitle = slug === "computer-vision" ? "Computer Vision" : slug;
  const index = parseInt(itemId, 10);
  const itemText = checklistItems[index] || "Unknown Topic";
  
  const hasNext = index < checklistItems.length - 1;

  return (
    <PageContainer>
      <div className="max-w-[900px] mx-auto w-full">
        <Breadcrumb
          items={[
            { label: "Domains", href: "/topics" },
            { label: topicTitle, href: `/topics/${slug}` },
            { label: "Checklist - Advanced", href: `/topics/${slug}/checklist-advanced` },
            { label: `Item ${index + 1}`, href: `/topics/${slug}/checklist-advanced/${itemId}` },
          ]}
        />

        <div className="mb-10 pb-8 border-b border-border">
          <div className="flex items-center gap-4 mb-6">
            <div className="w-12 h-12 rounded-xl bg-primary/10 flex items-center justify-center text-primary flex-shrink-0">
              <BookOpen className="w-6 h-6" />
            </div>
            <h1 className="text-2xl md:text-3xl font-extrabold tracking-tight leading-tight">{itemText}</h1>
          </div>
          <p className="text-lg text-muted-foreground">
            Theory, code snippets, mathematical foundations, and detailed notes for this specific topic.
          </p>
        </div>

        <div className="pb-16 space-y-8">
          {/* Placeholder for actual content */}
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

        {/* Bottom Navigation */}
        <div className="border-t border-border pt-10 pb-20 flex flex-col sm:flex-row justify-between items-center gap-6">
          <Link href={`/topics/${slug}/checklist-advanced`} className="w-full sm:w-auto">
            <Button variant="secondary" className="rounded-full w-full sm:w-auto">
              <ArrowLeft className="w-4 h-4 mr-2" />
              Back to Checklist
            </Button>
          </Link>
          
          {hasNext && (
            <Link href={`/topics/${slug}/checklist-advanced/${index + 1}`} className="w-full sm:w-auto">
              <Button className="rounded-full w-full sm:w-auto shadow-lg shadow-primary/20">
                Next Topic
                <ArrowRight className="w-4 h-4 ml-2" />
              </Button>
            </Link>
          )}
        </div>
      </div>
    </PageContainer>
  );
}
