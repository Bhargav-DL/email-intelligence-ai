# Enterprise Email Intelligence AI

AI-powered inbox triage & smart reply assistant  
Automatically classifies customer emails, detects urgency, suggests next actions, and drafts professional replies in your chosen tone.

## Features

- Email Classification  
  → Complaint · Inquiry · Sales · Support · Cancellation · Feedback  
  (with confidence score)

- Priority Detection  
  → High / Medium / Low + short reasoning  
  (combines LLM judgment + keyword signals)

- Suggested Actions  
  → Clear, actionable recommendations per category & priority

- Smart Reply Generation  
  → Tone control: Professional / Friendly / Apologetic  
  → Concise, empathetic, action-oriented replies (~150–200 words)

- User-friendly Gradio Interface
  → Paste any email  
  → Clickable example emails  
  → Copy-ready reply output

Powered by Qwen/Qwen2.5-7B-Instruct (4-bit quantized for efficiency)

## Quick Start (Local)

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/enterprise-email-intelligence-ai.git
cd enterprise-email-intelligence-ai

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the application
python app.py