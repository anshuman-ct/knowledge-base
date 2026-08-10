# Computer Vision Knowledge Base

A modern, scalable knowledge base built with Next.js (App Router), TypeScript, and Tailwind CSS. Designed to scale from 1 to 500+ articles with high maintainability.

## Project Architecture

This project is built focusing on clean architecture, DRY, and SOLID principles:

### Folder Structure
- \`src/app/\`: Follows Next.js App Router conventions. Contains the main pages and layouts.
- \`src/components/\`: Reusable UI components. Abstracted just enough to be useful without over-engineering.
- \`src/utils/\`: Utility functions (e.g., \`cn\` for Tailwind class merging).
- \`src/types/\`: TypeScript interfaces and types for strong typing across the app.
- \`src/assets/\` & \`public/\`: Static assets like images and fonts.

### Key Decisions
1. **App Router**: Used for its superior performance, nested layouts, and server-centric routing.
2. **Tailwind CSS**: Preferred over CSS Modules for Next.js as it allows rapid UI development, co-location of styles, and easy implementation of responsive/dark-mode designs. It ensures consistency across 500+ potential articles.
3. **Typography Plugin**: `@tailwindcss/typography` is used in the \`Section\` component to elegantly format markdown-like content blocks with ease.
4. **Component Segregation**: UI elements (Navbar, Footer, Buttons, Cards) are strictly decoupled from business logic or page layouts, making it trivial to update the site's look globally.

## Getting Started

First, install the dependencies:
\`\`\`bash
npm install
\`\`\`

Run the development server:
\`\`\`bash
npm run dev
\`\`\`

Open [http://localhost:3000](http://localhost:3000) with your browser to see the result.

## Extending the Knowledge Base

### Adding a New Topic
1. Create a new folder under \`src/app/topics/\` with your desired URL slug (e.g., \`src/app/topics/advanced-neural-nets\`).
2. Inside that folder, create a \`page.tsx\` file.
3. Copy the structure from the existing \`introduction-to-opencv/page.tsx\` or build upon the \`PageContainer\` and \`Section\` components.

### Adding a New Card (Homepage)
1. Open \`src/app/page.tsx\`.
2. Define or fetch the new \`Topic\` object.
3. Pass it to the \`<Card topic={yourTopic} />\` component inside the grid.

## Future Enhancements for Scale
- **MDX Integration**: For 500+ articles, transition from hardcoded TSX pages to \`next-mdx-remote\` or \`contentlayer\` to write articles in pure Markdown/MDX.
- **Search Functionality**: Integrate Algolia or a local search solution for rapid topic discovery.
- **CMS Integration**: Connect to Sanity or Contentful if non-developers need to write articles.
- **Dark Mode**: The design tokens are already set up to easily support a toggleable dark mode in the future using \`next-themes\`.
# knowledge-base
