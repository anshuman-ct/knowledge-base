const fs = require('fs');

const text = fs.readFileSync('Image_Bit_Depth_Report_Refined.md', 'utf-8');
const qaIndex = text.indexOf('## Q&A');
const qaContent = text.substring(qaIndex);

const parseQA = (text) => {
  const sections = [];
  
  // Split by "### " for sections
  const sectionChunks = text.split(/(?=### )/);
  
  sectionChunks.forEach(chunk => {
    if (!chunk.trim()) return;
    
    let sectionTitle = "";
    let content = chunk;
    
    if (chunk.startsWith("### ")) {
      const newlineIdx = chunk.indexOf("\n");
      sectionTitle = chunk.substring(4, newlineIdx).trim();
      content = chunk.substring(newlineIdx);
    }
    
    // Split content by "**Question "
    const questionChunks = content.split(/(?=\*\*Question \d+\.\d+:)/);
    
    const questions = [];
    let preamble = "";
    
    questionChunks.forEach(qChunk => {
      if (qChunk.startsWith("**Question ")) {
        const titleEnd = qChunk.indexOf("**", 2);
        const title = qChunk.substring(2, titleEnd).trim(); // Keep "Question X.Y: Title"
        const body = qChunk.substring(titleEnd + 2).trim();
        questions.push({ title, body });
      } else {
        preamble += qChunk;
      }
    });
    
    if (sectionTitle || questions.length > 0) {
      sections.push({ title: sectionTitle, preamble: preamble.trim(), questions });
    }
  });
  
  return sections;
};

const parsed = parseQA(qaContent);
console.log(JSON.stringify(parsed, null, 2).substring(0, 1500));
