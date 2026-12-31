import tiktoken
import torch
from transformers import GPT2LMHeadModel
from step15_gpt_model import GPTModel
from step18_load_gpt2 import GPT_CONFIG_124M, load_weights_into_gpt

# 1. Smart Text Generation Function (with Temperature and Top-k Sampling)
def generate(model, idx, max_new_tokens, context_size, temperature=0.8, top_k=25):
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]
        with torch.no_grad():
            logits = model(idx_cond)
        logits = logits[:, -1, :]

        # Filter logits with Top-k sampling
        if top_k is not None:
            top_logits, _ = torch.topk(logits, top_k)
            min_val = top_logits[:, -1]
            logits = torch.where(
                logits < min_val,
                torch.tensor(float("-inf")).to(logits.device),
                logits
            )

        # Apply Temperature scaling
        if temperature > 0.0:
            logits = logits / temperature
            probs = torch.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
        else:
            idx_next = torch.argmax(logits, dim=-1, keepdim=True)

        idx = torch.cat((idx, idx_next), dim=1)

    return idx

# 2. Load our cached GPT-2 model and test creative generation
if __name__ == "__main__":
    hf_gpt2 = GPT2LMHeadModel.from_pretrained("gpt2")
    my_gpt = GPTModel(GPT_CONFIG_124M)
    load_weights_into_gpt(my_gpt, hf_gpt2)
    my_gpt.eval()

    tokenizer = tiktoken.get_encoding("gpt2")
    prompt = "In the future, artificial intelligence will"
    encoded = torch.tensor(tokenizer.encode(prompt)).unsqueeze(0)

    torch.manual_seed(42)
    out = generate(
        model=my_gpt,
        idx=encoded,
        max_new_tokens=30,
        context_size=1024,
        temperature=0.8,
        top_k=25
    )

    print("Prompt:", prompt)
    print("\nCreative GPT-2 Output:\n", tokenizer.decode(out.squeeze(0).tolist()))
