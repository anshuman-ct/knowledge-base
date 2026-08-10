const fs = require('fs');
const GithubSlugger = require('github-slugger');
const slugger = new GithubSlugger();

const content = fs.readFileSync('Image_Bit_Depth_Report_Refined.md', 'utf-8');

const headingRegex = /^(#{1,3})\s+(.+)$/gm;
let match;
while ((match = headingRegex.exec(content)) !== null) {
  let text = match[2].trim();
  text = text.replace(/[*_~`]/g, '');
  const slug = slugger.slug(text);
  console.log(`Heading: "${text}" -> Slug: "${slug}"`);
}
