"use client";

import { useEffect, useState } from "react";
import { cn } from "@/utils/cn";

interface TOCItem {
  id: string;
  title: string;
  level: number;
}

interface TableOfContentsProps {
  items: TOCItem[];
}

export default function TableOfContents({ items }: TableOfContentsProps) {
  const [activeId, setActiveId] = useState<string>("");

  useEffect(() => {
    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            setActiveId(entry.target.id);
          }
        });
      },
      { rootMargin: "0% 0% -80% 0%" }
    );

    items.forEach((item) => {
      const element = document.getElementById(item.id);
      if (element) observer.observe(element);
    });

    return () => observer.disconnect();
  }, [items]);

  return (
    <div className="sticky top-24 rounded-xl border border-border bg-card p-6 shadow-sm">
      <h3 className="font-semibold text-lg mb-4">Table of Contents</h3>
      <nav className="flex flex-col gap-2 text-sm">
        {items.map((item) => (
          <a
            key={item.id}
            href={`#${item.id}`}
            className={cn(
              "transition-colors hover:text-foreground",
              item.level === 2 ? "pl-0" : "pl-4",
              activeId === item.id
                ? "text-primary font-medium"
                : "text-muted-foreground"
            )}
          >
            {item.title}
          </a>
        ))}
      </nav>
    </div>
  );
}
