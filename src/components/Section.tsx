import { cn } from "@/utils/cn";
import { HTMLAttributes, forwardRef } from "react";

interface SectionProps extends HTMLAttributes<HTMLElement> {
  title?: string;
  id?: string;
}

const Section = forwardRef<HTMLElement, SectionProps>(
  ({ title, id, children, className, ...props }, ref) => {
    return (
      <section
        ref={ref}
        id={id}
        className={cn("scroll-m-24 py-6 md:py-8", className)}
        {...props}
      >
        {title && (
          <h2 className="text-2xl md:text-3xl font-bold mb-6 tracking-tight text-foreground">
            {title}
          </h2>
        )}
        <div className="prose prose-slate dark:prose-invert max-w-none prose-headings:font-bold prose-a:text-primary hover:prose-a:text-primary/80 prose-img:rounded-xl">
          {children}
        </div>
      </section>
    );
  }
);
Section.displayName = "Section";

export default Section;
