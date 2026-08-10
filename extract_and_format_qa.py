import json
import re

def process_qa(text):
    # Remove the prefix
    prefix = "Add this to checklist basic, module 2 topic 2 q&a\n"
    if text.startswith(prefix):
        text = text[len(prefix):]
        
    text = re.sub(r'(Section \d+: .*?)(?=Concept \d+:|Section \d+:|$)', r'\n### \1\n\n', text)
    text = re.sub(r'(Concept \d+: .*?)(?=Difficulty)', r'\n#### \1\n\n', text)
    text = re.sub(r'(Difficulty)(.*?)(Interview Round)(.*?)(Interview Question)', r'**Difficulty:** \2 | **Interview Round:** \4\n\n**Interview Question:** ', text)
    
    # Use placeholder to avoid collisions
    text = text.replace("Interviewer's Intent", "\n\n**Interviewer's Intent:** ")
    text = text.replace("Complete Ideal Answer", "\n\n__COMPLETE_IDEAL_ANSWER__\n")
    text = text.replace("Common Mistakes", "\n\n**Common Mistakes:** ")
    
    text = re.sub(r'Follow-up QuestionsFollow-up Question (\d+)', r'\n\n**Follow-up Question \1:** ', text)
    text = text.replace("?Answer", "?\n\n**Answer:** ")
    
    text = text.replace("__COMPLETE_IDEAL_ANSWER__", "**Complete Ideal Answer:**")

    # The python code block formatting
    # "Pythonimport torch\nimport torch.nn as nn\n\nclass DifferentiableRGBToLAB"
    text = text.replace("Pythonimport", "```python\nimport")
    text = text.replace("return lab.permute(0, 3, 1, 2)\nIn the gradient", "return lab.permute(0, 3, 1, 2)\n```\n\nIn the gradient")
    text = text.replace("Pythonimport numpy as np", "```python\nimport numpy as np")
    text = text.replace("axis=-1)Common", "axis=-1)\n```\n\n**Common")
    text = text.replace("Code snippet// Fused", "```cpp\n// Fused")
    text = text.replace("sub-millisecond levels per frame.Optimization", "sub-millisecond levels per frame.\n```\n\nOptimization")
    text = text.replace("System API Specification:\n\nPOST", "System API Specification:\n```http\nPOST")
    text = text.replace("}\nSystem Monitoring", "}\n```\n\nSystem Monitoring")

    return text

def main():
    log_path = "/home/anshumanct/.gemini/antigravity-cli/brain/e0cdfe24-5a5d-4183-9b60-65de999bfba4/.system_generated/logs/transcript_full.jsonl"
    target_path = "/home/anshumanct/personal-kb/Color_Spaces_Report.md"
    
    user_content = ""
    with open(log_path, 'r') as f:
        for line in f:
            data = json.loads(line)
            if data.get("type") == "USER_INPUT":
                content = data.get("content", "")
                if "Add this to checklist basic, module 2 topic 2 q&a" in content:
                    m = re.search(r'<USER_REQUEST>(.*?)</USER_REQUEST>', content, re.DOTALL)
                    if m:
                        user_content = m.group(1).strip()
                        break
                        
    if not user_content:
        print("Could not find user content.")
        return
        
    formatted_qa = process_qa(user_content)
    
    with open(target_path, "a") as f:
        f.write('\n\n## Q&A\n\n')
        f.write(formatted_qa)
        f.write('\n')
        
    print("QA Content extracted and appended to Color_Spaces_Report.md")

if __name__ == "__main__":
    main()
