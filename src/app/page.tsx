import PageContainer from "@/components/PageContainer";
import Card from "@/components/Card";
import Button from "@/components/Button";
import { ArrowRight, BookOpen } from "lucide-react";
import { Topic } from "@/types";

const mockTopic: Topic = {
  id: "1",
  slug: "computer-vision",
  title: "Computer Vision",
  description: "A comprehensive guide to Computer Vision, covering everything from basic image processing in OpenCV to advanced deep learning architectures and object detection.",
  difficulty: "Beginner",
  readingTime: "10+ Hours",
  tags: ["Computer Vision", "Machine Learning", "AI"],
  author: "Alex Developer",
  coverImage: "/cv-card-bg.png",
  lastUpdated: new Date().toISOString().split("T")[0],
};

const booksTopic: Topic = {
  id: "2",
  slug: "books",
  title: "Books",
  description: "A curated collection of essential readings spanning software engineering, system design, artificial intelligence, and deep learning.",
  difficulty: "Beginner",
  readingTime: "Ongoing",
  tags: ["Books", "Reading", "Knowledge"],
  author: "Alex Developer",
  coverImage: "", 
  lastUpdated: new Date().toISOString().split("T")[0],
};

const genAITopic: Topic = {
  id: "3",
  slug: "generative-ai",
  title: "Generative AI",
  description: "Explore the fascinating world of Generative AI, focusing on Large Language Models, Diffusion Models, and deep generative architectures.",
  difficulty: "Intermediate",
  readingTime: "15+ Hours",
  tags: ["GenAI", "LLM", "Deep Learning"],
  author: "Alex Developer",
  coverImage: "", 
  lastUpdated: new Date().toISOString().split("T")[0],
};

const agenticAITopic: Topic = {
  id: "4",
  slug: "agentic-ai",
  title: "Agentic AI",
  description: "Dive into autonomous AI agents, tool use, reasoning loops, and multi-agent frameworks powering the next generation of AI systems.",
  difficulty: "Advanced",
  readingTime: "20+ Hours",
  tags: ["Agents", "Automation", "AI"],
  author: "Alex Developer",
  coverImage: "", 
  lastUpdated: new Date().toISOString().split("T")[0],
};

const rlTopic: Topic = {
  id: "5",
  slug: "reinforcement-learning",
  title: "Reinforcement Learning",
  description: "Master Reinforcement Learning from foundational MDPs and Q-Learning up to advanced Actor-Critic, PPO, and RLHF architectures.",
  difficulty: "Advanced",
  readingTime: "15+ Hours",
  tags: ["RL", "Deep Learning", "AI"],
  author: "Alex Developer",
  coverImage: "", 
  lastUpdated: new Date().toISOString().split("T")[0],
};

const transformersTopic: Topic = {
  id: "6",
  slug: "transformers",
  title: "Transformers",
  description: "Dive deep into the architecture that powers modern Generative AI, from self-attention to mixture of experts.",
  difficulty: "Advanced",
  readingTime: "12+ Hours",
  tags: ["Transformers", "Deep Learning", "LLMs"],
  author: "Alex Developer",
  coverImage: "", 
  lastUpdated: new Date().toISOString().split("T")[0],
};

export default function Home() {
  return (
    <PageContainer className="flex-1 flex flex-col justify-center gap-16 py-12 md:py-24">
      {/* Hero Section */}
      <section className="flex flex-col items-center text-center space-y-6 max-w-3xl mx-auto mt-8">
        <div className="inline-flex items-center rounded-full bg-primary/10 px-3 py-1 text-sm font-medium text-primary mb-4">
          <BookOpen className="w-4 h-4 mr-2" />
          The Ultimate Knowledge Base
        </div>
        <h1 className="text-4xl md:text-6xl font-extrabold tracking-tight text-foreground leading-tight">
          Explore My Personal <br className="hidden md:block" />
          <span className="text-transparent bg-clip-text bg-gradient-to-r from-primary to-blue-400">
            Learning Repository
          </span>
        </h1>
        <p className="text-lg md:text-xl text-muted-foreground mt-4 max-w-2xl">
          A scalable, in-depth repository of topics ranging from Machine Learning to Software Engineering and System Design.
        </p>
        <div className="flex items-center gap-4 mt-8">
          <Button size="lg" className="rounded-full shadow-lg shadow-primary/25">
            Start Learning
            <ArrowRight className="w-5 h-5 ml-2" />
          </Button>
          <Button variant="outline" size="lg" className="rounded-full">
            Browse All Topics
          </Button>
        </div>
      </section>

      {/* Topics Section */}
      <section className="w-full mt-12 md:mt-20">
        <div className="flex items-center justify-between mb-8">
          <h2 className="text-2xl md:text-3xl font-bold tracking-tight">Featured Domains</h2>
          <Button variant="ghost" className="text-primary hidden sm:flex">
            View All <ArrowRight className="w-4 h-4 ml-1" />
          </Button>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
          <Card topic={mockTopic} priority={true} />
          <Card topic={genAITopic} />
          <Card topic={transformersTopic} />
          <Card topic={agenticAITopic} />
          <Card topic={rlTopic} />
          <Card topic={booksTopic} />
        </div>
        <Button variant="ghost" className="text-primary w-full mt-6 sm:hidden flex justify-center">
          View All <ArrowRight className="w-4 h-4 ml-1" />
        </Button>
      </section>
    </PageContainer>
  );
}
