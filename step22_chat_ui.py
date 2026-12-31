import json
import os
import subprocess
import sys
import gradio as gr
import tiktoken
import torch
from step15_gpt_model import GPTModel
from step20_instruction_data import format_input

GPT_CONFIG_124M = {
    "vocab_size": 50257,
    "context_length": 1024,
    "emb_dim": 768,
    "n_heads": 12,
    "n_layers": 12,
    "drop_rate": 0.0,
    "qkv_bias": True
}

tokenizer = tiktoken.get_encoding("gpt2")
model = GPTModel(GPT_CONFIG_124M)

def load_my_model():
    if os.path.exists("gpt2_assistant.pth"):
        model.load_state_dict(torch.load("gpt2_assistant.pth", map_location="cpu"))
    model.eval()

load_my_model()

def generate_fast(idx, max_new_tokens=40, temperature=0.3, top_k=20):
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -1024:]
        with torch.no_grad():
            logits = model(idx_cond)[:, -1, :]
        top_logits, _ = torch.topk(logits, top_k)
        logits = torch.where(logits < top_logits[:, -1], torch.tensor(float("-inf")), logits)
        probs = torch.softmax(logits / temperature, dim=-1)
        idx_next = torch.multinomial(probs, num_samples=1)
        idx = torch.cat((idx, idx_next), dim=1)
    return idx

# Tab 1: Chat with Assistant
def ask_my_llm(question, optional_input=""):
    prompt = format_input({"instruction": question, "input": optional_input}) + "\n\n### Response:\n"
    encoded = torch.tensor(tokenizer.encode(prompt)).unsqueeze(0)
    out = generate_fast(encoded)
    full_text = tokenizer.decode(out.squeeze(0).tolist())
    return full_text[len(prompt):].split("<|endoftext|>")[0].strip()

# Tab 2: Teach new Q&A directly from Browser (No JSON editing needed!)
def teach_new_qa(new_question, new_answer):
    if not new_question.strip() or not new_answer.strip():
        return "Please enter both Question and Answer!"
    
    data = []
    if os.path.exists("my_data.json"):
        with open("my_data.json", "r", encoding="utf-8") as f:
            data = json.load(f)
            
    data.append({"instruction": new_question.strip(), "input": "", "output": new_answer.strip()})
    with open("my_data.json", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)
        
    subprocess.run([sys.executable, "step21_finetune_assistant.py"], check=True)
    load_my_model()
    return f"Learned! Total Q&A pairs in memory: {len(data)}"

chat_tab = gr.Interface(
    fn=ask_my_llm,
    inputs=[gr.Textbox(lines=2, label="Your Question"), gr.Textbox(lines=1, label="Optional Input")],
    outputs=gr.Textbox(lines=4, label="Assistant Response"),
    title="Chat with Your LLM"
)

teach_tab = gr.Interface(
    fn=teach_new_qa,
    inputs=[gr.Textbox(lines=2, label="New Question to Teach"), gr.Textbox(lines=3, label="Correct Answer")],
    outputs=gr.Textbox(lines=2, label="Training Status"),
    title="Teach New Knowledge (Auto-Saves to JSON & Trains)"
)

demo = gr.TabbedInterface([chat_tab, teach_tab], ["Chat", "Teach Assistant"])

if __name__ == "__main__":
    demo.launch()
