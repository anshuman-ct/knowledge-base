import PageContainer from "@/components/PageContainer";
import Breadcrumb from "@/components/Breadcrumb";
import Link from "next/link";
import { ArrowLeft, CheckCircle2 } from "lucide-react";
import Button from "@/components/Button";
import checklistData from "@/data/checklist-phase9.json";
import ChecklistAccordion from "@/components/ChecklistAccordion";

export default async function ReinforcementLearningPage({ params }: { params: Promise<{ slug: string }> }) {
  const { slug } = await params;
  
  const { modules, items: checklistItems } = checklistData;
  const topicTitle = "Reinforcement Learning";

  return (
    <PageContainer>
      <div className="max-w-[1000px] mx-auto w-full">
        <Breadcrumb
          items={[
            { label: "Domains", href: "/topics" },
            { label: topicTitle, href: `/topics/${slug}` },
            { label: "Reinforcement Learning", href: `/topics/${slug}/reinforcement-learning` },
          ]}
        />

        <div className="mb-10 pb-8 border-b border-border">
          <div className="flex items-center gap-4 mb-4">
            <div className="w-12 h-12 rounded-xl bg-primary/10 flex items-center justify-center text-primary">
              <CheckCircle2 className="w-6 h-6" />
            </div>
            <h1 className="text-4xl font-extrabold tracking-tight">Reinforcement Learning</h1>
          </div>
          <p className="text-lg text-muted-foreground">
            Complete {checklistItems.length}-item deep dive into Reinforcement Learning (Phase 9).
          </p>
        </div>

        <div className="pb-16">
          <ChecklistAccordion 
            baseUrl={`/topics/${slug}/reinforcement-learning`} 
            modules={modules} 
            items={checklistItems} 
            itemsWithContent={Array.from({length: 12}, (_, i) => i)}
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
