import { cn } from "@/utils/cn";

interface PageContainerProps extends React.HTMLAttributes<HTMLDivElement> {
  children: React.ReactNode;
}

export default function PageContainer({ children, className, ...props }: PageContainerProps) {
  return (
    <div className={cn("container mx-auto px-4 md:px-8 py-8 md:py-12", className)} {...props}>
      {children}
    </div>
  );
}
