import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, pipeline
import gradio as gr

# ────────────────────────────────────────────────
#  Model Loading (4-bit quantized)
# ────────────────────────────────────────────────
MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto",
    torch_dtype=torch.bfloat16,
    trust_remote_code=True
)

print("Model loaded successfully!")

CLASSIFY_SYSTEM_PROMPT = """You are an expert email classifier.
Classify the customer email into EXACTLY ONE of these categories:
- Complaint
- Inquiry
- Sales
- Support
- Cancellation
- Feedback

Also provide a confidence score (0.0 to 1.0).

Output ONLY valid JSON, nothing else:
{
  "category": "one of the categories above",
  "confidence": 0.85
}
"""

def classify_email(email_text: str) -> dict:
    try:
        messages = [
            {"role": "system", "content": CLASSIFY_SYSTEM_PROMPT},
            {"role": "user", "content": f"Email:\n{email_text}"}
        ]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        
        pipe = pipeline("text-generation", model=model, tokenizer=tokenizer,
                        max_new_tokens=128, temperature=0.1, top_p=0.9, do_sample=True)
        
        output = pipe(text)[0]["generated_text"].strip()
        start = output.find("{")
        end = output.rfind("}") + 1
        json_str = output[start:end] if start != -1 and end != -1 else "{}"
        
        result = json.loads(json_str)
        return result
    except Exception as e:
        return {"category": "Unknown", "confidence": 0.0, "error": str(e)}

# ────────────────────────────────────────────────
#  Priority Detection
# ────────────────────────────────────────────────
PRIORITY_SYSTEM_PROMPT = """You are an email urgency detector.
Estimate priority:
- High: urgent language, complaints about money/loss/time, deadlines, strong negative emotion
- Medium: normal business inquiry/complaint without urgency
- Low: general feedback, casual, positive/neutral

Output ONLY JSON:
{
  "priority": "High|Medium|Low",
  "reason": "short explanation"
}
"""

def detect_priority(email_text: str, category: str) -> dict:
    urgent_keywords = ["urgent", "asap", "immediately", "today", "now", "deadline", "refund", "cancel", "lost", "broken", "fail"]
    has_urgent = any(kw in email_text.lower() for kw in urgent_keywords)
    
    base_priority = "High" if has_urgent or category in ["Complaint", "Cancellation"] else "Medium"
    
    try:
        messages = [
            {"role": "system", "content": PRIORITY_SYSTEM_PROMPT},
            {"role": "user", "content": f"Category: {category}\nEmail:\n{email_text[:1000]}"}
        ]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        pipe = pipeline("text-generation", model=model, tokenizer=tokenizer,
                        max_new_tokens=80, temperature=0.2)
        output = pipe(text)[0]["generated_text"].strip()
        
        start = output.find("{")
        end = output.rfind("}") + 1
        json_str = output[start:end]
        result = json.loads(json_str)
        
        if has_urgent and result.get("priority") != "High":
            result["priority"] = "High"
            result["reason"] = (result.get("reason", "") + " (urgent keyword detected)").strip()
        
        return result
    except:
        return {"priority": base_priority, "reason": "rule-based fallback"}

# ────────────────────────────────────────────────
#  Suggested Action
# ────────────────────────────────────────────────
ACTION_MAP = {
    "Complaint": "Escalate to support/customer success team. Respond within 4–8 hours with empathy and resolution plan.",
    "Inquiry": "Provide detailed information or direct to relevant resource. Respond within 24 hours.",
    "Sales": "Qualify lead → Forward to sales team or schedule discovery call.",
    "Support": "Assign to technical support. Include ticket number if applicable.",
    "Cancellation": "Process cancellation request, confirm details, offer win-back if appropriate.",
    "Feedback": "Thank the customer, log feedback internally, consider for product roadmap.",
    "Unknown": "Review manually and respond politely."
}

def suggest_action(category: str, priority: str) -> str:
    action = ACTION_MAP.get(category, ACTION_MAP["Unknown"])
    if priority == "High":
        action = f"**HIGH PRIORITY** – {action} Act immediately."
    return action

# ────────────────────────────────────────────────
#  Reply Generation
# ────────────────────────────────────────────────
REPLY_SYSTEM_PROMPT = """You are a professional, courteous customer success / sales representative.
Write a polite, concise, action-oriented email reply.

Rules:
- Match the requested tone exactly
- Acknowledge the customer's point
- Be empathetic when needed
- Provide clear next steps / answers
- Keep under 200 words
- End positively, invite further contact

Output ONLY the email body (no subject, no JSON).
"""

def generate_reply(email_text: str, category: str, tone: str, priority: str) -> str:
    tone_desc = {
        "Professional": "formal, business-like, clear and concise",
        "Friendly": "warm, approachable, conversational but still professional",
        "Apologetic": "very empathetic, sorry for inconvenience, solution-focused"
    }.get(tone, "professional")
    
    priority_note = "Respond urgently and empathetically." if priority == "High" else ""
    
    prompt = f"""Category: {category}
Tone: {tone_desc}
{priority_note}

Customer email:
{email_text}

Write the reply:"""
    
    try:
        messages = [
            {"role": "system", "content": REPLY_SYSTEM_PROMPT},
            {"role": "user", "content": prompt}
        ]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        pipe = pipeline("text-generation", model=model, tokenizer=tokenizer,
                        max_new_tokens=350, temperature=0.7, top_p=0.95)
        reply = pipe(text)[0]["generated_text"].strip()
        return reply
    except Exception as e:
        return f"Error generating reply: {str(e)}\n\nPlease try again or shorten the input email."

# ────────────────────────────────────────────────
#  Gradio UI
# ────────────────────────────────────────────────
custom_css = """
#title {text-align: center; font-size: 2.2rem; font-weight: bold; color: #1e40af; margin-bottom: 0.5rem;}
#subtitle {text-align: center; color: #4b5563; margin-bottom: 1.5rem;}
.gradio-container {max-width: 1100px !important; margin: auto;}
.examples-header {font-weight: bold; margin-bottom: 0.5rem; color: #374151;}
"""

examples = [
    ["Bharagav,\n\nI will keep this brief: Marquee Equity is passionate about streamlining the fundraising process for promising startups like yourself.\n\nAre you currently considering raising capital? If so, I'd love to share how we've helped companies in your space secure funding efficiently and with the right partners.\n\nLet me know when we can connect?"],
    ["Hi team, my subscription payment failed again and I'm very frustrated. This is the third time! Please fix this urgently or I'll cancel."],
    ["Great product! Just wanted to say the new feature saved me hours every week. Keep up the good work!"]
]

with gr.Blocks(css=custom_css, theme=gr.themes.Soft()) as demo:
    gr.HTML('<div id="title">Enterprise Email Intelligence AI</div>')
    gr.HTML('<div id="subtitle">Classifies • Detects urgency • Suggests actions • Drafts replies</div>')

    with gr.Row():
        with gr.Column(scale=2):
            email_input = gr.Textbox(
                label="Customer Email",
                lines=10,
                placeholder="Paste or type the full customer email here...\n\n(You can also click any example below to load it)",
                value=""
            )
            tone_dropdown = gr.Dropdown(
                ["Professional", "Friendly", "Apologetic"],
                value="Professional",
                label="Reply Tone"
            )
            analyze_btn = gr.Button("Analyze & Generate Reply", variant="primary")

        with gr.Column(scale=1):
            gr.Markdown('<div class="examples-header">Quick Test Examples (click to load)</div>')
            gr.Examples(
                examples=examples,
                inputs=email_input,
                label="",
                examples_per_page=3,
                run_on_click=False
            )

    with gr.Row(equal_height=True):
        category_out = gr.Textbox(label="Category", interactive=False)
        sentiment_out = gr.Textbox(label="Sentiment / Priority", interactive=False)
        priority_out = gr.Textbox(label="Priority Level", interactive=False)

    action_out = gr.Textbox(label="Suggested Action", lines=3, interactive=False)

    reply_out = gr.Textbox(
        label="AI-Generated Reply (copy button below)",
        lines=8,
        interactive=False,
        show_copy_button=True
    )

    status_out = gr.Textbox(label="Status", visible=False)

    def analyze_fn(email, tone):
        if not email.strip():
            return "", "", "", "", "Please enter an email.", ""

        yield "", "", "", "", "Classifying...", ""

        cls = classify_email(email)
        cat = cls.get("category", "Unknown")
        conf = cls.get("confidence", 0.0)

        yield f"{cat} (conf: {conf:.2f})", "", "", "", "Detecting priority...", ""

        prio = detect_priority(email, cat)
        priority = prio.get("priority", "Medium")
        reason = prio.get("reason", "")

        sent_str = f"Priority: {priority}\nReason: {reason}"

        yield f"{cat} (conf: {conf:.2f})", sent_str, priority, "", "Generating action & reply...", ""

        action = suggest_action(cat, priority)

        yield f"{cat} (conf: {conf:.2f})", sent_str, priority, action, "Drafting reply...", ""

        reply_text = generate_reply(email, cat, tone, priority)

        yield f"{cat} (conf: {conf:.2f})", sent_str, priority, action, "Done!", reply_text

    analyze_btn.click(
        analyze_fn,
        inputs=[email_input, tone_dropdown],
        outputs=[category_out, sentiment_out, priority_out, action_out, status_out, reply_out]
    )

if __name__ == "__main__":
    import os
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("PORT", 7860)),
        share=os.getenv("SHARE", "false").lower() == "true",
        debug=True
    )