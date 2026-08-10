const fs = require('fs');
const content = fs.readFileSync('CLAHE_Report.md', 'utf-8');
const qaRegex = /(?:^|\n)(##\s+(?:\d+\.\s+)?(?:Interview Preparation|Q&A|Questions and Answers|FAQ))([\s\S]*?)(?=\n##\s+|$)/i;
const match = content.match(qaRegex);
if (match) {
  console.log("MATCH FOUND!");
  console.log("Extracted Q&A length:", match[0].length);
  const remaining = content.replace(match[0], '');
  console.log("Remaining content length:", remaining.length);
} else {
  console.log("NO MATCH");
}
