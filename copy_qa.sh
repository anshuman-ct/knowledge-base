#!/bin/bash
awk '/^## Q&A/{flag=1} flag' Color_Spaces_Report.md >> Color_Space_Conversions_Report.md

# Remove Q&A from Color_Spaces_Report.md
sed -i '/^## Q&A/,$d' Color_Spaces_Report.md
