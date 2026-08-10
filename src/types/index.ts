export interface Topic {
  id: string;
  slug: string;
  title: string;
  description: string;
  difficulty: "Beginner" | "Intermediate" | "Advanced";
  readingTime: string; // e.g., "15 min"
  tags: string[];
  coverImage?: string;
  author: string;
  lastUpdated: string;
}
