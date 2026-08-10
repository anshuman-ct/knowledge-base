import Link from "next/link";
import { Topic } from "@/types";
import Tag from "./Tag";
import { Clock, BarChart } from "lucide-react";

import Image from "next/image";

interface CardProps {
  topic: Topic;
  priority?: boolean;
}

export default function Card({ topic, priority = false }: CardProps) {
  return (
    <Link href={`/topics/${topic.slug}`} className="group block h-full">
      <div className="flex flex-col h-full rounded-2xl border border-border bg-card overflow-hidden shadow-sm transition-all duration-300 hover:shadow-xl hover:-translate-y-1 hover:border-primary/50">
        <div className="relative aspect-video w-full overflow-hidden bg-muted">
          {topic.coverImage ? (
            <Image 
              src={topic.coverImage} 
              alt={topic.title} 
              fill 
              sizes="(max-width: 768px) 100vw, (max-width: 1200px) 50vw, 33vw"
              priority={priority}
              className="object-cover group-hover:scale-105 transition-transform duration-500" 
            />
          ) : (
            <div className="absolute inset-0 flex items-center justify-center bg-gradient-to-br from-primary/20 to-muted group-hover:scale-105 transition-transform duration-500">
              <span className="text-muted-foreground font-medium">Cover Image</span>
            </div>
          )}
        </div>
        
        <div className="flex flex-col flex-1 p-6">
          <div className="flex items-center gap-3 mb-3 text-xs text-muted-foreground">
            <span className="flex items-center gap-1">
              <BarChart className="w-3.5 h-3.5" />
              {topic.difficulty}
            </span>
            <span className="flex items-center gap-1">
              <Clock className="w-3.5 h-3.5" />
              {topic.readingTime}
            </span>
          </div>
          
          <h3 className="text-xl font-bold mb-2 text-foreground group-hover:text-primary transition-colors line-clamp-2">
            {topic.title}
          </h3>
          
          <p className="text-muted-foreground text-sm mb-6 line-clamp-3 flex-1">
            {topic.description}
          </p>
          
          <div className="flex items-center justify-between mt-auto pt-4 border-t border-border/50">
            <div className="flex flex-wrap gap-2">
              {topic.tags.slice(0, 2).map((tag) => (
                <Tag key={tag}>{tag}</Tag>
              ))}
              {topic.tags.length > 2 && (
                <Tag className="bg-muted text-muted-foreground hover:bg-muted">
                  +{topic.tags.length - 2}
                </Tag>
              )}
            </div>
            
            <span className="text-sm font-medium text-primary group-hover:underline underline-offset-4">
              Read More
            </span>
          </div>
        </div>
      </div>
    </Link>
  );
}
