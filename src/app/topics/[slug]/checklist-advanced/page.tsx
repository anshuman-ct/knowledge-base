import PageContainer from "@/components/PageContainer";
import Breadcrumb from "@/components/Breadcrumb";
import Link from "next/link";
import { ArrowLeft, CheckCircle2 } from "lucide-react";
import Button from "@/components/Button";
import checklistItems from "@/data/checklist.json";
import ChecklistAccordion from "@/components/ChecklistAccordion";

const modules = [
  { name: "Module 1: Mathematical Foundations, Geometry & Optimization", start: 0, end: 150 },
  { name: "Module 2: Deep Learning Backbones, Attention & Spatial Analytics", start: 150, end: 350 },
  { name: "Module 3: 3D Spatial Computing, SLAM & Gaussian Splatting", start: 350, end: 550 },
  { name: "Module 4: Multimodal VLMs & Generative Diffusion", start: 550, end: 725 },
  { name: "Module 5: Edge Deployment, Quantization & CUDA Kernels", start: 725, end: 875 },
  { name: "Module 6: Enterprise CV Systems, MLOps & Agentic Infrastructure", start: 875, end: 1000 },
];

export default async function ChecklistPage({ params }: { params: Promise<{ slug: string }> }) {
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
            { label: "Checklist - Advanced", href: `/topics/${slug}/checklist-advanced` },
          ]}
        />

        <div className="mb-10 pb-8 border-b border-border">
          <div className="flex items-center gap-4 mb-4">
            <div className="w-12 h-12 rounded-xl bg-primary/10 flex items-center justify-center text-primary">
              <CheckCircle2 className="w-6 h-6" />
            </div>
            <h1 className="text-4xl font-extrabold tracking-tight">Checklist - Advanced</h1>
          </div>
          <p className="text-lg text-muted-foreground">
            Complete {checklistItems.length}-item advanced engineering curriculum for {topicTitle}.
          </p>
        </div>

        <div className="pb-16">
          <ChecklistAccordion baseUrl={`/topics/${slug}/checklist-advanced`} modules={modules} items={checklistItems} />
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
