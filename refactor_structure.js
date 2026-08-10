const fs = require('fs');
const path = require('path');

const data = JSON.parse(fs.readFileSync('src/data/checklist-basic.json', 'utf8'));
const items = data.items;

const baseDir = path.join('src', 'content', 'computer-vision-basic');
if (!fs.existsSync(baseDir)) {
  fs.mkdirSync(baseDir, { recursive: true });
}

const existingMapping = {
  0: "Vector_Spaces_Report.md",
  1: "Subspaces_Span_Dimension_Report.md",
  2: "Inner_Products_Geometric_Projection_Report.md",
  3: "Cross_Products_Skew_Symmetric_Wedge_Report.md",
  114: "Image_Bit_Depth_Report_Refined.md",
  115: "Color_Spaces_Report.md",
  116: "Color_Space_Conversions_Report.md",
  117: "Intensity_Histograms_PMF_Report.md",
  118: "Contrast_Stretching_Gamma_Correction_Report.md",
  119: "Histogram_Equalization_Report.md",
  120: "CLAHE_Report.md"
};

const foldersList = [];

items.forEach((item, index) => {
  // create slug from item text
  let slug = item.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/(^-|-$)/g, '').substring(0, 50);
  let folderName = `${String(index).padStart(3, '0')}-${slug}`;
  foldersList.push(folderName);
  
  const folderPath = path.join(baseDir, folderName, 'docs');
  if (!fs.existsSync(folderPath)) {
    fs.mkdirSync(folderPath, { recursive: true });
  }

  const enMdPath = path.join(folderPath, 'en.md');
  
  // if existing file maps to this index, move its content
  if (existingMapping[index] && fs.existsSync(existingMapping[index])) {
    const content = fs.readFileSync(existingMapping[index], 'utf8');
    fs.writeFileSync(enMdPath, content);
    fs.unlinkSync(existingMapping[index]);
    console.log(`Moved ${existingMapping[index]} to ${enMdPath}`);
  } else if (!fs.existsSync(enMdPath)) {
    // create placeholder
    fs.writeFileSync(enMdPath, `# ${item}\n\nContent coming soon.\n`);
  }
});

// Write the folder names array to a JSON file so Next.js can easily use it
fs.writeFileSync(path.join(baseDir, 'folders.json'), JSON.stringify(foldersList, null, 2));

console.log("Structure created successfully.");
