const fs = require('fs');

const path = 'Color_Spaces_Report.md';
let content = fs.readFileSync(path, 'utf8');

// Find the start of the Q&A section
const qaIndex = content.indexOf('## Q&A');
if (qaIndex === -1) {
  console.log("No Q&A section found");
  process.exit(1);
}

let beforeQA = content.substring(0, qaIndex + 6);
let qaContent = content.substring(qaIndex + 6);

// 1. Replace "### Module X:" with "### Section X:"
qaContent = qaContent.replace(/### Module (\d+):/g, '### Section $1:');

// 2. Remove "#### Concept X.Y: ..." lines
qaContent = qaContent.replace(/#### Concept \d+\.\d+:.*(\r?\n)/g, '');

// 3. Change "**Question X.Y.Z: ..." to "**Question X.Y: ..."
// e.g. **Question 1.1.1: What is metamerism in computer vision?** -> **Question 1.1: What is metamerism in computer vision?**
qaContent = qaContent.replace(/\*\*Question (\d+)\.(\d+)\.\d+:/g, '**Question $1.$2:');

// 4. Also fix follow-up questions
// e.g. **Follow-up 1.1.1a:** -> **Follow-up 1.1a:**
qaContent = qaContent.replace(/\*\*Follow-up (\d+)\.(\d+)\.\d+([a-z]):\*\*/g, '**Follow-up $1.$2$3:**');

// Write back
fs.writeFileSync(path, beforeQA + qaContent);
console.log('Reformatted Q&A in Color_Spaces_Report.md');
