import Link from "next/link";
import { BookOpen } from "lucide-react";
import { ThemeToggle } from "./ThemeToggle";

export default function Navbar() {
  return (
    <header className="sticky top-0 z-50 w-full border-b border-border/40 bg-background/95 backdrop-blur supports-[backdrop-filter]:bg-background/60">
      <div className="container mx-auto px-4 md:px-8 h-16 flex items-center justify-between">
        <Link href="/" className="flex items-center space-x-2 transition-opacity hover:opacity-80">
          <BookOpen className="h-6 w-6 text-primary" />
          <span className="font-bold sm:inline-block text-lg">Knowledge Base</span>
        </Link>
        <nav className="flex items-center space-x-4 md:space-x-6 text-sm font-medium">
          <Link href="/" className="transition-colors hover:text-primary text-foreground/80 hidden sm:inline-block">
            Home
          </Link>
          <Link href="/topics" className="transition-colors hover:text-primary text-foreground/80">
            Topics
          </Link>
          <Link href="/about" className="transition-colors hover:text-primary text-foreground/80 hidden sm:inline-block">
            About
          </Link>
          <div className="pl-2 border-l border-border/50">
            <ThemeToggle />
          </div>
        </nav>
      </div>
    </header>
  );
}
