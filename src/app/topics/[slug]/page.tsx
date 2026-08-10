import Image from "next/image";
import PageContainer from "@/components/PageContainer";
import Breadcrumb from "@/components/Breadcrumb";
import Tag from "@/components/Tag";
import Button from "@/components/Button";
import Link from "next/link";
import { ArrowLeft, Calendar, User, Clock, CheckCircle2, HelpCircle, ArrowRight } from "lucide-react";
import { Topic } from "@/types";
import ChecklistAccordion from "@/components/ChecklistAccordion";
import agenticAIData from "@/data/checklist-agentic-ai.json";

const topics: Record<string, Topic> = {
  "computer-vision": {
    id: "1",
    slug: "computer-vision",
    title: "Computer Vision",
    description: "A comprehensive guide to Computer Vision, covering everything from basic image processing in OpenCV to advanced deep learning architectures and object detection.",
    difficulty: "Beginner",
    readingTime: "10+ Hours",
    tags: ["Computer Vision", "Machine Learning", "AI"],
    author: "Alex Developer",
    lastUpdated: "2026-07-24",
  },
  "generative-ai": {
    id: "3",
    slug: "generative-ai",
    title: "Generative AI",
    description: "Explore the fascinating world of Generative AI, focusing on Large Language Models, Diffusion Models, and deep generative architectures.",
    difficulty: "Intermediate",
    readingTime: "15+ Hours",
    tags: ["GenAI", "LLM", "Deep Learning"],
    author: "Alex Developer",
    lastUpdated: new Date().toISOString().split("T")[0],
  },
  "reinforcement-learning": {
    id: "5",
    slug: "reinforcement-learning",
    title: "Reinforcement Learning",
    description: "Master Reinforcement Learning from foundational MDPs and Q-Learning up to advanced Actor-Critic, PPO, and RLHF architectures.",
    difficulty: "Advanced",
    readingTime: "15+ Hours",
    tags: ["RL", "Deep Learning", "AI"],
    author: "Alex Developer",
    lastUpdated: new Date().toISOString().split("T")[0],
  },
  "agentic-ai": {
    id: "4",
    slug: "agentic-ai",
    title: "Agentic AI",
    description: "Dive into autonomous AI agents, tool use, reasoning loops, and multi-agent frameworks powering the next generation of AI systems.",
    difficulty: "Advanced",
    readingTime: "20+ Hours",
    tags: ["Agents", "Automation", "AI"],
    author: "Alex Developer",
    lastUpdated: new Date().toISOString().split("T")[0],
  },
  "transformers": {
    id: "6",
    slug: "transformers",
    title: "Transformers",
    description: "Dive deep into the architecture that powers modern Generative AI, from self-attention to mixture of experts.",
    difficulty: "Advanced",
    readingTime: "12+ Hours",
    tags: ["Transformers", "Deep Learning", "LLMs"],
    author: "Alex Developer",
    lastUpdated: new Date().toISOString().split("T")[0],
  }
};

export default async function TopicPage({ params }: { params: Promise<{ slug: string }> }) {
  const { slug } = await params; // For this demo, we assume the slug matches.
  const topicData = topics[slug] || topics["computer-vision"];

  return (
    <PageContainer>
      <div className="max-w-[1000px] mx-auto w-full">
        <Breadcrumb
          items={[
            { label: "Domains", href: "/topics" },
            { label: topicData.title, href: `/topics/${slug}` },
          ]}
        />

        <div className="flex flex-col gap-10">
          {/* Main Content Area */}
          <div className="flex-1 w-full">
            <header className="mb-10 pb-8 border-b border-border">
              <div className="flex flex-wrap gap-2 mb-4">
                {topicData.tags.map((tag) => (
                  <Tag key={tag}>{tag}</Tag>
                ))}
              </div>
              <h1 className="text-4xl md:text-5xl font-extrabold tracking-tight mb-6 leading-tight">
                {topicData.title}
              </h1>
              
              <div className="flex flex-wrap items-center gap-x-6 gap-y-3 text-sm text-muted-foreground font-medium">
                <div className="flex items-center gap-2">
                  <div className="w-8 h-8 rounded-full bg-primary/20 flex items-center justify-center text-primary">
                    <User className="w-4 h-4" />
                  </div>
                  <span>{topicData.author}</span>
                </div>
                <div className="flex items-center gap-2">
                  <Calendar className="w-4 h-4" />
                  <span>Last updated on {topicData.lastUpdated}</span>
                </div>
                <div className="flex items-center gap-2">
                  <Clock className="w-4 h-4" />
                  <span>{topicData.readingTime} read</span>
                </div>
              </div>
            </header>

            {/* Hero Image */}
            <div className="aspect-[21/9] w-full rounded-2xl bg-muted border border-border mb-12 flex items-center justify-center relative overflow-hidden group">
              {topicData.coverImage ? (
                <Image 
                  src={topicData.coverImage} 
                  alt={topicData.title} 
                  fill 
                  className="object-cover" 
                  priority
                />
              ) : (
                <>
                  <div className="absolute inset-0 bg-gradient-to-r from-blue-500/10 to-purple-500/10" />
                  <span className="text-muted-foreground font-semibold relative z-10">Featured Image Placeholder</span>
                </>
              )}
            </div>

            {slug === "generative-ai" ? (
              <div className="grid grid-cols-1 md:grid-cols-3 gap-6 pb-16">
                <Link href={`/topics/${slug}/transformers`} className="group block h-full">
                  <div className="flex flex-col h-full rounded-2xl border border-border bg-card overflow-hidden shadow-sm transition-all duration-300 hover:shadow-xl hover:-translate-y-1 hover:border-primary/50 p-8">
                    <div className="w-14 h-14 rounded-xl bg-primary/10 flex items-center justify-center text-primary mb-6 group-hover:scale-110 transition-transform">
                      <CheckCircle2 className="w-7 h-7" />
                    </div>
                    <h3 className="text-2xl font-bold mb-3 text-foreground group-hover:text-primary transition-colors">
                      Transformers
                    </h3>
                    <p className="text-muted-foreground text-base flex-1">
                      Dive deep into the architecture that powers modern Generative AI, from self-attention to mixture of experts.
                    </p>
                    <div className="mt-8 flex items-center text-sm font-semibold text-primary group-hover:underline underline-offset-4">
                      View Transformers <ArrowRight className="w-4 h-4 ml-1.5" />
                    </div>
                  </div>
                </Link>

                <Link href={`/topics/${slug}/generative-models`} className="group block h-full">
                  <div className="flex flex-col h-full rounded-2xl border border-border bg-card overflow-hidden shadow-sm transition-all duration-300 hover:shadow-xl hover:-translate-y-1 hover:border-primary/50 p-8">
                    <div className="w-14 h-14 rounded-xl bg-primary/10 flex items-center justify-center text-primary mb-6 group-hover:scale-110 transition-transform">
                      <CheckCircle2 className="w-7 h-7" />
                    </div>
                    <h3 className="text-2xl font-bold mb-3 text-foreground group-hover:text-primary transition-colors">
                      Generative Models
                    </h3>
                    <p className="text-muted-foreground text-base flex-1">
                      Master the core primitives of image, video, and 3D generation spanning DDPMs, Stable Diffusion, and GANs.
                    </p>
                    <div className="mt-8 flex items-center text-sm font-semibold text-primary group-hover:underline underline-offset-4">
                      View Models <ArrowRight className="w-4 h-4 ml-1.5" />
                    </div>
                  </div>
                </Link>
              </div>
            ) : slug === "reinforcement-learning" ? (
              <div className="grid grid-cols-1 md:grid-cols-3 gap-6 pb-16">
                <Link href={`/topics/${slug}/reinforcement-learning`} className="group block h-full">
                  <div className="flex flex-col h-full rounded-2xl border border-border bg-card overflow-hidden shadow-sm transition-all duration-300 hover:shadow-xl hover:-translate-y-1 hover:border-primary/50 p-8">
                    <div className="w-14 h-14 rounded-xl bg-primary/10 flex items-center justify-center text-primary mb-6 group-hover:scale-110 transition-transform">
                      <CheckCircle2 className="w-7 h-7" />
                    </div>
                    <h3 className="text-2xl font-bold mb-3 text-foreground group-hover:text-primary transition-colors">
                      Reinforcement Learning
                    </h3>
                    <p className="text-muted-foreground text-base flex-1">
                      Explore RL concepts ranging from basic Q-learning and MDPs up to advanced PPO and RLHF.
                    </p>
                    <div className="mt-8 flex items-center text-sm font-semibold text-primary group-hover:underline underline-offset-4">
                      View RL <ArrowRight className="w-4 h-4 ml-1.5" />
                    </div>
                  </div>
                </Link>
              </div>
            ) : slug === "agentic-ai" ? (
              <div className="pb-16">
                <ChecklistAccordion 
                  baseUrl={`/topics/${slug}/curriculum`} 
                  modules={agenticAIData.modules} 
                  items={agenticAIData.items} 
                  itemsWithContent={Array.from({length: agenticAIData.items.length}, (_, i) => i)}
                />
              </div>
            ) : slug === "transformers" ? (
              <div className="grid grid-cols-1 md:grid-cols-3 gap-6 pb-16">
                <Link href={`/topics/${slug}/checklist`} className="group block h-full">
                  <div className="flex flex-col h-full rounded-2xl border border-border bg-card overflow-hidden shadow-sm transition-all duration-300 hover:shadow-xl hover:-translate-y-1 hover:border-primary/50 p-8">
                    <div className="w-14 h-14 rounded-xl bg-primary/10 flex items-center justify-center text-primary mb-6 group-hover:scale-110 transition-transform">
                      <CheckCircle2 className="w-7 h-7" />
                    </div>
                    <h3 className="text-2xl font-bold mb-3 text-foreground group-hover:text-primary transition-colors">
                      Checklist
                    </h3>
                    <p className="text-muted-foreground text-base flex-1">
                      Track your progress through the exhaustive Transformer Master Checklist curriculum.
                    </p>
                    <div className="mt-8 flex items-center text-sm font-semibold text-primary group-hover:underline underline-offset-4">
                      View Checklist <ArrowRight className="w-4 h-4 ml-1.5" />
                    </div>
                  </div>
                </Link>
              </div>
            ) : (
              <div className="grid grid-cols-1 md:grid-cols-3 gap-6 pb-16">
                <Link href={`/topics/${slug}/checklist-basic`} className="group block h-full">
                  <div className="flex flex-col h-full rounded-2xl border border-border bg-card overflow-hidden shadow-sm transition-all duration-300 hover:shadow-xl hover:-translate-y-1 hover:border-primary/50 p-8">
                    <div className="w-14 h-14 rounded-xl bg-primary/10 flex items-center justify-center text-primary mb-6 group-hover:scale-110 transition-transform">
                      <CheckCircle2 className="w-7 h-7" />
                    </div>
                    <h3 className="text-2xl font-bold mb-3 text-foreground group-hover:text-primary transition-colors">
                      Checklist - Basic
                    </h3>
                    <p className="text-muted-foreground text-base flex-1">
                      Master the foundational engineering curriculum spanning math, deep learning, 3D, and C++.
                    </p>
                    <div className="mt-8 flex items-center text-sm font-semibold text-primary group-hover:underline underline-offset-4">
                      View Basic <ArrowRight className="w-4 h-4 ml-1.5" />
                    </div>
                  </div>
                </Link>

                <Link href={`/topics/${slug}/checklist-advanced`} className="group block h-full">
                  <div className="flex flex-col h-full rounded-2xl border border-border bg-card overflow-hidden shadow-sm transition-all duration-300 hover:shadow-xl hover:-translate-y-1 hover:border-primary/50 p-8">
                    <div className="w-14 h-14 rounded-xl bg-primary/10 flex items-center justify-center text-primary mb-6 group-hover:scale-110 transition-transform">
                      <CheckCircle2 className="w-7 h-7" />
                    </div>
                    <h3 className="text-2xl font-bold mb-3 text-foreground group-hover:text-primary transition-colors">
                      Checklist - Advanced
                    </h3>
                    <p className="text-muted-foreground text-base flex-1">
                      Track your progress through an exhaustive 1,000-item advanced engineering curriculum.
                    </p>
                    <div className="mt-8 flex items-center text-sm font-semibold text-primary group-hover:underline underline-offset-4">
                      View Advanced <ArrowRight className="w-4 h-4 ml-1.5" />
                    </div>
                  </div>
                </Link>

                <Link href={`/topics/${slug}/questions`} className="group block h-full">
                  <div className="flex flex-col h-full rounded-2xl border border-border bg-card overflow-hidden shadow-sm transition-all duration-300 hover:shadow-xl hover:-translate-y-1 hover:border-primary/50 p-8">
                    <div className="w-14 h-14 rounded-xl bg-primary/10 flex items-center justify-center text-primary mb-6 group-hover:scale-110 transition-transform">
                      <HelpCircle className="w-7 h-7" />
                    </div>
                    <h3 className="text-2xl font-bold mb-3 text-foreground group-hover:text-primary transition-colors">
                      Practice Questions
                    </h3>
                    <p className="text-muted-foreground text-base flex-1">
                      Test your knowledge and prepare for interviews with carefully curated topic-wise questions.
                    </p>
                    <div className="mt-8 flex items-center text-sm font-semibold text-primary group-hover:underline underline-offset-4">
                      View Questions <ArrowRight className="w-4 h-4 ml-1.5" />
                    </div>
                  </div>
                </Link>
              </div>
            )}

            <div className="border-t border-border pt-10 pb-20 text-center">
              <Link href="/topics">
                <Button variant="secondary" className="rounded-full">
                  <ArrowLeft className="w-4 h-4 mr-2" />
                  Back to Domains
                </Button>
              </Link>
            </div>
          </div>
        </div>
      </div>
    </PageContainer>
  );
}
