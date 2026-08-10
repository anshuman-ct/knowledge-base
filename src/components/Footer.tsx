import Link from "next/link";

export default function Footer() {
  return (
    <footer className="w-full border-t border-border bg-muted/40 py-8 mt-auto">
      <div className="container mx-auto px-4 md:px-8 flex flex-col md:flex-row justify-between items-center gap-4">
        <div className="flex flex-col gap-1">
          <p className="text-sm font-semibold">My Knowledge Base</p>
          <p className="text-xs text-muted-foreground">
            © {new Date().getFullYear()} Knowledge Base. All rights reserved.
          </p>
        </div>
        <div className="flex gap-4 text-sm text-muted-foreground">
          <Link href="/privacy" className="hover:text-foreground transition-colors">Privacy Policy</Link>
          <Link href="/terms" className="hover:text-foreground transition-colors">Terms of Service</Link>
        </div>
      </div>
    </footer>
  );
}
