import PageContainer from "@/components/PageContainer";
import Breadcrumb from "@/components/Breadcrumb";
import Link from "next/link";
import { ArrowLeft, CheckCircle2 } from "lucide-react";
import Button from "@/components/Button";
import checklistData from "@/data/checklist-agentic-ai.json";
import ChecklistAccordion from "@/components/ChecklistAccordion";

export default async function AgenticAICurriculumPage({ params }: { params: Promise<{ slug: string }> }) {
  const { slug } = await params;
  
  const { modules, items: checklistItems } = checklistData;
  const topicTitle = "Agentic AI";

  return (
    <PageContainer>
      <div className="max-w-[1000px] mx-auto w-full">
        <Breadcrumb
          items={[
            { label: "Domains", href: "/topics" },
            { label: topicTitle, href: `/topics/${slug}` },
            { label: "Curriculum", href: `/topics/${slug}/curriculum` },
          ]}
        />

        <div className="mb-10 pb-8 border-b border-border">
          <div className="flex items-center gap-4 mb-4">
            <div className="w-12 h-12 rounded-xl bg-primary/10 flex items-center justify-center text-primary">
              <CheckCircle2 className="w-6 h-6" />
            </div>
            <h1 className="text-4xl font-extrabold tracking-tight">Agentic AI Curriculum</h1>
          </div>
          <p className="text-lg text-muted-foreground">
            Complete {checklistItems.length}-item deep dive spanning LLMs from Scratch up to Autonomous Systems and Multi-Agent Swarms.
          </p>
        </div>

        <div className="pb-16">
          <ChecklistAccordion 
            baseUrl={`/topics/${slug}/curriculum`} 
            modules={modules} 
            items={checklistItems} 
            itemsWithContent={Array.from({length: checklistItems.length}, (_, i) => i)}
          />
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
