import React from "react";
import PageContainer from "@/components/PageContainer";
import Breadcrumb from "@/components/Breadcrumb";
import Link from "next/link";
import { ArrowLeft, ArrowRight, BookOpen } from "lucide-react";
import Button from "@/components/Button";
import checklistData from "@/data/checklist-phase8.json";
import fs from "fs/promises";
import path from "path";
import TopicViewer from "@/components/TopicViewer";

const { items: checklistItems } = checklistData;

const phaseFolders = [
  "01-generative-models-taxonomy-history",
  "02-autoencoders-vae",
  "03-gans-generator-discriminator",
  "04-conditional-gans-pix2pix",
  "05-stylegan",
  "06-diffusion-ddpm-from-scratch",
  "07-latent-diffusion-stable-diffusion",
  "08-controlnet-lora-conditioning",
  "09-inpainting-outpainting-editing",
  "10-video-generation",
  "11-audio-generation",
  "12-3d-generation",
  "13-flow-matching-rectified-flows",
  "14-evaluation-fid-clip-score",
  "", // 15
  "", // 16
  "", // 17
  "", // 18
  "19-visual-autoregressive-var"
];

export default async function ItemDetailPage({ params }: { params: Promise<{ slug: string, itemId: string }> }) {
  const { slug, itemId } = await params;
  
  const topicTitle = "Generative AI";
  const index = parseInt(itemId, 10);
  const itemText = checklistItems[index] || "Unknown Topic";
  
  const hasNext = index < checklistItems.length - 1;

  let markdownContent = null;
  let mainContent = "";
  let qaContent = null;
  let codeContent = null;

  try {
    if (index >= 0 && index < phaseFolders.length) {
      const folder = phaseFolders[index];
      const repoPath = path.join(process.cwd(), "src", "content", "phases", "08-generative-ai");
      const filePath = path.join(repoPath, folder, "docs", "en.md");
      markdownContent = await fs.readFile(filePath, "utf-8");
      
      // Fix relative image paths to point to the Next.js public directory
      markdownContent = markdownContent.replace(/\.\.\/assets\//g, `/generative-models/${folder}/assets/`);
      
      mainContent = markdownContent;

      // Try to load code
      try {
        const codeDirPath = path.join(repoPath, folder, "code");
        const files = await fs.readdir(codeDirPath);
        let combinedCode = "";
        for (const file of files) {
          if (file.endsWith(".py") || file.endsWith(".ts") || file.endsWith(".js") || file.endsWith(".cpp")) {
            const fileContent = await fs.readFile(path.join(codeDirPath, file), "utf-8");
            const lang = file.endsWith(".py") ? "python" : file.endsWith(".ts") ? "typescript" : file.endsWith(".js") ? "javascript" : "cpp";
            combinedCode += `### \`${file}\`\n\n\`\`\`${lang}\n${fileContent}\n\`\`\`\n\n`;
          }
        }
        if (combinedCode) {
          codeContent = combinedCode;
        }
      } catch (codeErr) {
        // Ignored
      }
    }
  } catch (e) {
    console.error("Failed to load markdown for generative models", e);
  }

  const header = (
    <div className="w-full">
      <Breadcrumb
        key="breadcrumb"
        items={[
          { label: "Domains", href: "/topics" },
          { label: topicTitle, href: `/topics/${slug}` },
          { label: "Generative Models", href: `/topics/${slug}/generative-models` },
          { label: `Item ${index + 1}`, href: `/topics/${slug}/generative-models/${itemId}` },
        ]}
      />

      <div key="header-content" className="mb-10 pb-8 border-b border-border">
        <div key="header-row" className="flex items-center gap-4 mb-6">
          <div key="header-icon" className="w-12 h-12 rounded-xl bg-primary/10 flex items-center justify-center text-primary flex-shrink-0">
            <BookOpen key="book-icon" className="w-6 h-6" />
          </div>
          <h1 key="header-title" className="text-2xl md:text-3xl font-extrabold tracking-tight leading-tight">{itemText}</h1>
        </div>
        <p key="header-desc" className="text-lg text-muted-foreground">
          Theory, code snippets, mathematical foundations, and detailed notes for this specific topic.
        </p>
      </div>
    </div>
  );

  const footer = (
    <div className="border-t border-border pt-10 pb-20 flex flex-col sm:flex-row justify-between items-center gap-6">
      <Link key="back-link" href={`/topics/${slug}/generative-models`} className="w-full sm:w-auto">
        <Button key="back-btn" variant="secondary" className="rounded-full w-full sm:w-auto">
          <ArrowLeft key="left-arrow" className="w-4 h-4 mr-2" />
          Back to Generative Models
        </Button>
      </Link>
      
      <React.Fragment key="next-link-container">
        {hasNext && (
          <Link key="next-link" href={`/topics/${slug}/generative-models/${index + 1}`} className="w-full sm:w-auto">
            <Button key="next-btn" className="rounded-full w-full sm:w-auto shadow-lg shadow-primary/20">
              Next Topic
              <ArrowRight key="right-arrow" className="w-4 h-4 ml-2" />
            </Button>
          </Link>
        )}
      </React.Fragment>
    </div>
  );

  return (
    <PageContainer>
      <TopicViewer 
        mainContent={mainContent} 
        qaContent={qaContent} 
        codeContent={codeContent}
        header={header} 
        footer={footer} 
      />
    </PageContainer>
  );
}
