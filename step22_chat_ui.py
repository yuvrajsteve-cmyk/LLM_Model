import os
import gradio as gr
import tiktoken
import torch
from duckduckgo_search import DDGS
from step15_gpt_model import GPTModel
from step20_instruction_data import format_input
from memory_engine import memorize_file, recall_memory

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

# Fast model loading using meta device + mmap
with torch.device("meta"):
    model = GPTModel(GPT_CONFIG_124M)

if os.path.exists("gpt2_assistant.pth"):
    state_dict = torch.load("gpt2_assistant.pth", map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(state_dict, assign=True)
model.eval()

def generate_fast(idx, max_new_tokens=35, temperature=0.3, top_k=20):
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

# Live Internet Search Function
def search_internet(query):
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, region="in-en", max_results=2))
            if results:
                return "\n\n".join([f"• {r['title']}: {r['body']}" for r in results])
    except Exception as e:
        return f"Internet search error: {e}"
    return "No results found."


# Main Chat Function (Checks Memory + Live Internet + GPT-2)
def ask_my_llm(question, use_internet=True):
    context = recall_memory(question, model, tokenizer)
    web_info = ""

    if use_internet:
        web_info = search_internet(question)
        context = f"{web_info}\n{context}".strip()

    prompt = format_input({"instruction": question, "input": context[:350]}) + "\n\n### Response:\n"
    encoded = torch.tensor(tokenizer.encode(prompt)).unsqueeze(0)
    out = generate_fast(encoded)
    full_text = tokenizer.decode(out.squeeze(0).tolist())
    gpt_answer = full_text[len(prompt):].split("<|endoftext|>")[0].strip()

    if use_internet and web_info:
        return f"🤖 GPT-2 Summary:\n{gpt_answer}\n\n🌐 Live Web Fact:\n{web_info}"
    return gpt_answer

def upload_book(file_obj):
    if file_obj is None:
        return "Please upload a .pdf or .txt file first!"
    new_chunks, total_chunks = memorize_file(file_obj.name, model, tokenizer)
    return f"Memorized {new_chunks} sections! Total blocks stored: {total_chunks}"

chat_tab = gr.Interface(
    fn=ask_my_llm,
    inputs=[
        gr.Textbox(lines=2, placeholder="Ask anything (e.g., What is alter ego?)", label="Ask Anything"),
        gr.Checkbox(value=True, label="Use Live Internet Search (JARVIS Mode)")
    ],
    outputs=gr.Textbox(lines=7, label="Your AI Assistant Response"),
    title="My Custom GPT-2 AI Assistant (Internet + Memory Enabled)"
)

book_tab = gr.Interface(
    fn=upload_book,
    inputs=gr.File(file_types=[".pdf", ".txt"], label="Upload Any Book (.pdf / .txt)"),
    outputs=gr.Textbox(lines=2, label="Memory Status"),
    title="Feed a Book / File"
)

demo = gr.TabbedInterface([chat_tab, book_tab], ["Chat (Live Web)", "Upload Book"])

if __name__ == "__main__":
    demo.launch()
