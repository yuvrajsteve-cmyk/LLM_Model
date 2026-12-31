import gradio as gr
import tiktoken
import torch
from step15_gpt_model import GPTModel
from step18_load_gpt2 import GPT_CONFIG_124M
from step19_smart_generate import generate
from step20_instruction_data import format_input

# 1. Load our fine-tuned assistant weights from disk
print("Loading your trained AI Assistant...")
tokenizer = tiktoken.get_encoding("gpt2")
model = GPTModel(GPT_CONFIG_124M)
model.load_state_dict(torch.load("gpt2_assistant.pth", map_location="cpu"))
model.eval()

# 2. Function to generate answer for the Web UI
def ask_my_llm(question, optional_input=""):
    entry = {"instruction": question, "input": optional_input}
    prompt = format_input(entry) + "\n\n### Response:\n"
    encoded = torch.tensor(tokenizer.encode(prompt)).unsqueeze(0)

    out = generate(
        model=model,
        idx=encoded,
        max_new_tokens=40,
        context_size=1024,
        temperature=0.3,
        top_k=20
    )

    full_text = tokenizer.decode(out.squeeze(0).tolist())
    answer = full_text[len(prompt):].split("<|endoftext|>")[0].strip()
    return answer

# 3. Launch Browser Chat Interface
demo = gr.Interface(
    fn=ask_my_llm,
    inputs=[
        gr.Textbox(lines=2, placeholder="Ask a question (e.g., What is Python?)", label="Your Question"),
        gr.Textbox(lines=1, placeholder="Optional context or text...", label="Optional Input")
    ],
    outputs=gr.Textbox(lines=4, label="Your Custom LLM Response"),
    title="My Custom GPT-2 AI Assistant",
    description="Built from scratch in PyTorch on Linux Mint!"
)

if __name__ == "__main__":
    demo.launch()
