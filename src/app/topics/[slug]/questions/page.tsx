import PageContainer from "@/components/PageContainer";
import Breadcrumb from "@/components/Breadcrumb";
import Link from "next/link";
import { ArrowLeft, HelpCircle } from "lucide-react";
import Button from "@/components/Button";

export default async function QuestionsPage({ params }: { params: Promise<{ slug: string }> }) {
  const { slug } = await params;
  
  // Hardcoded for demo, normally fetched from db
  const topicTitle = slug === "computer-vision" ? "Computer Vision" : slug;

  return (
    <PageContainer>
      <div className="max-w-[1000px] mx-auto w-full">
        <Breadcrumb
          items={[
            { label: "Domains", href: "/topics" },
            { label: topicTitle, href: `/topics/${slug}` },
            { label: "Practice Questions", href: `/topics/${slug}/questions` },
          ]}
        />

        <div className="mb-10 pb-8 border-b border-border">
          <div className="flex items-center gap-4 mb-4">
            <div className="w-12 h-12 rounded-xl bg-primary/10 flex items-center justify-center text-primary">
              <HelpCircle className="w-6 h-6" />
            </div>
            <h1 className="text-4xl font-extrabold tracking-tight">Practice Questions</h1>
          </div>
          <p className="text-lg text-muted-foreground">
            Test your knowledge and prepare for interviews on {topicTitle}.
          </p>
        </div>

        <div className="pb-16">
          <div className="rounded-2xl border border-border bg-card shadow-sm overflow-hidden flex flex-col items-center justify-center min-h-[400px] text-center p-8">
            <div className="w-20 h-20 rounded-full bg-muted flex items-center justify-center mb-6">
              <HelpCircle className="w-10 h-10 text-muted-foreground/50" />
            </div>
            <h3 className="text-2xl font-bold text-foreground mb-3">Questions Coming Soon</h3>
            <p className="text-muted-foreground max-w-md">
              We're currently curating the best interview and practice questions for this topic. Check back later!
            </p>
          </div>
        </div>

        <div className="border-t border-border pt-10 pb-20 text-center">
          <Link href={`/topics/${slug}`}>
            <Button variant="secondary" className="rounded-full">
              <ArrowLeft className="w-4 h-4 mr-2" />
              Back to {topicTitle}
            </Button>
          </Link>
        </div>
      </div>
    </PageContainer>
  );
}
