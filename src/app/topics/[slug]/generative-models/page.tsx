import PageContainer from "@/components/PageContainer";
import Breadcrumb from "@/components/Breadcrumb";
import Link from "next/link";
import { ArrowLeft, CheckCircle2 } from "lucide-react";
import Button from "@/components/Button";
import checklistData from "@/data/checklist-phase8.json";
import ChecklistAccordion from "@/components/ChecklistAccordion";

export default async function GenerativeModelsPage({ params }: { params: Promise<{ slug: string }> }) {
  const { slug } = await params;
  
  const { modules, items: checklistItems } = checklistData;
  const topicTitle = "Generative AI";

  return (
    <PageContainer>
      <div className="max-w-[1000px] mx-auto w-full">
        <Breadcrumb
          items={[
            { label: "Domains", href: "/topics" },
            { label: topicTitle, href: `/topics/${slug}` },
            { label: "Generative Models", href: `/topics/${slug}/generative-models` },
          ]}
        />

        <div className="mb-10 pb-8 border-b border-border">
          <div className="flex items-center gap-4 mb-4">
            <div className="w-12 h-12 rounded-xl bg-primary/10 flex items-center justify-center text-primary">
              <CheckCircle2 className="w-6 h-6" />
            </div>
            <h1 className="text-4xl font-extrabold tracking-tight">Generative Models</h1>
          </div>
          <p className="text-lg text-muted-foreground">
            Complete {checklistItems.length}-item deep dive into Generative Models (Phase 8).
          </p>
        </div>

        <div className="pb-16">
          <ChecklistAccordion 
            baseUrl={`/topics/${slug}/generative-models`} 
            modules={modules} 
            items={checklistItems} 
            itemsWithContent={[0,1,2,3,4,5,6,7,8,9,10,11,12,13,18]}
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
