import json
import re

def process_qa(text):
    # Remove the prefix
    prefix = "Add this to Q&A for module 2 topic 4:\n"
    if text.startswith(prefix):
        text = text[len(prefix):]
        
    text = re.sub(r'(Statistical Foundations and Information.*?)(?=Difficulty|Interview Round|Interview Question|Complete Ideal Answer)', r'\n### \1\n\n', text, count=1)
    
    # We don't have "Section X:" or "Concept X:" explicitly labeled as in the previous example.
    # The provided text starts with:
    # "Statistical Foundations and Information Entropy of Intensity PMFsDiscrete Image Geometry and Empirical Probability Mass FunctionsDifficultyIntermediate"
    # Actually, let's just do a generic replacement for the headers if they are not explicitly "Section" or "Concept".
    # Looking at the text:
    # "Statistical Foundations and Information Entropy of Intensity PMFsDiscrete Image Geometry and Empirical Probability Mass Functions"
    # We can just manually fix the first few headers or use a generalized regex.
    # Let's inspect the structure from the script's output and do a manual fix if needed.
    
    text = re.sub(r'(Difficulty)(.*?)(Interview Round)(.*?)(Interview Question)', r'**Difficulty:** \2 | **Interview Round:** \4\n\n**Interview Question:** ', text)
    
    # Use placeholder to avoid collisions
    text = text.replace("Interviewer's Intent", "\n\n**Interviewer's Intent:** ")
    text = text.replace("Complete Ideal Answer", "\n\n__COMPLETE_IDEAL_ANSWER__\n")
    text = text.replace("Common Mistakes", "\n\n**Common Mistakes:** ")
    
    text = re.sub(r'Follow-up QuestionsFollow-up Question (\d+)', r'\n\n**Follow-up Question \1:** ', text)
    text = re.sub(r'Answer to Follow-up Question (\d+)', r'\n\n**Answer:** ', text)
    
    text = text.replace("__COMPLETE_IDEAL_ANSWER__", "**Complete Ideal Answer:**")

    # The python code block formatting
    text = text.replace("Pythonimport", "```python\nimport")
    text = text.replace("astype(np.uint8)\nComplexity Analysis", "astype(np.uint8)\n```\n\n**Complexity Analysis**")
    text = text.replace("astype(np.uint8)\nNon-Differentiable", "astype(np.uint8)\n```\n\n### Non-Differentiable")

    # We need to add ### before headers that don't have "Difficulty" right after them, but it's easier to just use standard replacements for known titles.
    titles = [
        "Statistical Foundations and Information Entropy of Intensity PMFsDiscrete Image Geometry and Empirical Probability Mass Functions",
        "Linear Point Transformations, Outlier Fragility, and TruncationMathematical Mechanics and Outlier Vulnerability of Linear Contrast Stretching",
        "Non-Linear Power-Law Mapping and Curvature PropertiesMathematical Formulation and Derivative Dynamics of Gamma Correction",
        "Global Histogram Equalization and Continuous Probability TransformationsInverse Transform Sampling Proof for Dynamic Range Transformations",
        "Contrast Limited Adaptive Histogram Equalization MechanicsTile Grid Partitioning, Clip-Limit Redistribution, and Spatial Bilinear Blending",
        "Non-Differentiability of Discrete Histograms and Soft Kernel FormulationsStep Function Gradient Breakdown and Continuous Soft-Binning Approximations",
        "Optimal Transport Loss and 2D Joint Histogram Mutual InformationStructural Preservation and Statistical Alignment in Generative Deep Learning",
        "Vectorized Software Engineering and PyTorch Deep Learning ImplementationsBatched GPU-Accelerated Differentiable Soft Histogram Layer",
        "High-Throughput Edge Pipeline Architecture, TensorRT Quantization, and Dynamic Memory OptimizationReal-Time Video Processing and Mixed-Precision Optimization"
    ]
    for i, t in enumerate(titles):
        text = text.replace(t, f"\n\n### Concept {i+1}: {t}\n\n")

    return text

def main():
    log_path = "/home/anshumanct/.gemini/antigravity-cli/brain/e0cdfe24-5a5d-4183-9b60-65de999bfba4/.system_generated/logs/transcript_full.jsonl"
    target_path = "/home/anshumanct/personal-kb/Intensity_Histograms_PMF_Report.md"
    
    user_content = ""
    with open(log_path, 'r') as f:
        # read lines in reverse or just find the latest one
        lines = f.readlines()
        for line in reversed(lines):
            data = json.loads(line)
            if data.get("type") == "USER_INPUT":
                content = data.get("content", "")
                if "Add this to Q&A for module 2 topic 4:" in content:
                    m = re.search(r'<USER_REQUEST>(.*?)</USER_REQUEST>', content, re.DOTALL)
                    if m:
                        user_content = m.group(1).strip()
                        break
                        
    if not user_content:
        print("Could not find user content.")
        return
        
    formatted_qa = process_qa(user_content)
    
    with open("debug_qa2.txt", "w") as f:
        f.write(formatted_qa)
        
    with open(target_path, "a") as f:
        f.write('\n\n## Q&A\n\n')
        f.write(formatted_qa)
        f.write('\n')
        
    print("QA Content extracted and appended to Intensity_Histograms_PMF_Report.md")

if __name__ == "__main__":
    main()
