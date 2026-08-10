import PageContainer from "@/components/PageContainer";
import Breadcrumb from "@/components/Breadcrumb";
import Link from "next/link";
import { ArrowLeft, CheckCircle2 } from "lucide-react";
import Button from "@/components/Button";
import transformerChecklist from "@/data/transformer-checklist.json";
import ChecklistAccordion from "@/components/ChecklistAccordion";

export default async function ChecklistPage({ params }: { params: Promise<{ slug: string }> }) {
  const { slug } = await params;
  
  const topicTitle = "Transformers";

  return (
    <PageContainer>
      <div className="max-w-[1000px] mx-auto w-full">
        <Breadcrumb
          items={[
            { label: "Domains", href: "/topics" },
            { label: topicTitle, href: `/topics/${slug}` },
            { label: "Checklist", href: `/topics/${slug}/checklist` },
          ]}
        />

        <div className="mb-10 pb-8 border-b border-border">
          <div className="flex items-center gap-4 mb-4">
            <div className="w-12 h-12 rounded-xl bg-primary/10 flex items-center justify-center text-primary">
              <CheckCircle2 className="w-6 h-6" />
            </div>
            <h1 className="text-4xl font-extrabold tracking-tight">Transformer Master Checklist</h1>
          </div>
          <p className="text-lg text-muted-foreground">
            Complete {transformerChecklist.items.length}-item advanced engineering curriculum for {topicTitle}.
          </p>
        </div>

        <div className="pb-16">
          <ChecklistAccordion 
            baseUrl={`/topics/${slug}/checklist`} 
            modules={transformerChecklist.modules} 
            items={transformerChecklist.items} 
            itemsWithContent={[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48]}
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
