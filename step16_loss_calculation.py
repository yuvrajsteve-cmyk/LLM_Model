import tiktoken
import torch
from step15_gpt_model import GPTModel, generate_text_simple

# 1. Helper functions to convert between text and token IDs
def text_to_token_ids(text, tokenizer):
    encoded = tokenizer.encode(text, allowed_special={'<|endoftext|>'})
    return torch.tensor(encoded).unsqueeze(0)

def token_ids_to_text(token_ids, tokenizer):
    flat = token_ids.squeeze(0)
    return tokenizer.decode(flat.tolist())

# 2. Initialize a smaller context GPT model for fast CPU training
GPT_CONFIG_124M = {
    "vocab_size": 50257,
    "context_length": 256,   # Shorter context length for fast CPU execution
    "emb_dim": 768,
    "n_heads": 12,
    "n_layers": 12,
    "drop_rate": 0.1,
    "qkv_bias": False
}

torch.manual_seed(123)
model = GPTModel(GPT_CONFIG_124M)
model.eval()
tokenizer = tiktoken.get_encoding("gpt2")

# 3. Create 2 sample input-target pairs
inputs = torch.tensor([   # "every effort moves"
    [40,    1107, 588]     # "I really like"
])

targets = torch.tensor([     # " effort moves you"
    [1107,  588, 11311]    # " really like chocolate"
])

# 4. Calculate Cross-Entropy Loss
with torch.no_grad():
    logits = model(inputs)

# Flatten logits from (2, 3, 50257) -> (6, 50257) and targets from (2, 3) -> (6)
loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), targets.flatten())
perplexity = torch.exp(loss)

print(f"Initial Untrained Loss: {loss.item():.4f}")
print(f"Perplexity (Uncertainty): {perplexity.item():.2f} words")
