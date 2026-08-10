import React from "react";
import Link from "next/link";
import { ChevronRight, Home } from "lucide-react";

interface BreadcrumbProps {
  items: {
    label: string;
    href: string;
  }[];
}

export default function Breadcrumb({ items }: BreadcrumbProps) {
  return (
    <nav aria-label="Breadcrumb" className="mb-6">
      <ol className="flex items-center space-x-2 text-sm text-muted-foreground">
        <li key="home">
          <Link href="/" className="hover:text-foreground transition-colors flex items-center gap-1">
            <Home key="icon" className="w-4 h-4" />
            <span key="text" className="sr-only">Home</span>
          </Link>
        </li>
        <React.Fragment key="items-map">
          {items.map((item, index) => (
            <li key={item.href} className="flex items-center space-x-2">
              <ChevronRight key="icon" className="w-4 h-4 text-muted-foreground/50" />
              {index === items.length - 1 ? (
                <span key="text" className="font-medium text-foreground" aria-current="page">
                  {item.label}
                </span>
              ) : (
                <Link key="link" href={item.href} className="hover:text-foreground transition-colors">
                  {item.label}
                </Link>
              )}
            </li>
          ))}
        </React.Fragment>
      </ol>
    </nav>
  );
}
