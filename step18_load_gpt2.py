import tiktoken
import torch
from transformers import GPT2LMHeadModel
from step15_gpt_model import GPTModel, generate_text_simple

# 1. Exact OpenAI GPT-2 (124M) Configuration
GPT_CONFIG_124M = {
    "vocab_size": 50257,
    "context_length": 1024,
    "emb_dim": 768,
    "n_heads": 12,
    "n_layers": 12,
    "drop_rate": 0.0,
    "qkv_bias": True   # OpenAI GPT-2 uses bias in Q, K, V layers
}

# 2. Function to transfer OpenAI weights into our custom GPTModel
def load_weights_into_gpt(gpt, hf_model):
    sd = hf_model.state_dict()
    gpt.pos_emb.weight = torch.nn.Parameter(sd["transformer.wpe.weight"])
    gpt.tok_emb.weight = torch.nn.Parameter(sd["transformer.wte.weight"])

    for b in range(len(gpt.trf_blocks)):
        # Split combined QKV weights into separate Q, K, V
        q_w, k_w, v_w = sd[f"transformer.h.{b}.attn.c_attn.weight"].chunk(3, dim=-1)
        gpt.trf_blocks[b].att.W_query.weight = torch.nn.Parameter(q_w.T)
        gpt.trf_blocks[b].att.W_key.weight   = torch.nn.Parameter(k_w.T)
        gpt.trf_blocks[b].att.W_value.weight = torch.nn.Parameter(v_w.T)

        q_b, k_b, v_b = sd[f"transformer.h.{b}.attn.c_attn.bias"].chunk(3, dim=-1)
        gpt.trf_blocks[b].att.W_query.bias = torch.nn.Parameter(q_b)
        gpt.trf_blocks[b].att.W_key.bias   = torch.nn.Parameter(k_b)
        gpt.trf_blocks[b].att.W_value.bias = torch.nn.Parameter(v_b)

        gpt.trf_blocks[b].att.out_proj.weight = torch.nn.Parameter(sd[f"transformer.h.{b}.attn.c_proj.weight"].T)
        gpt.trf_blocks[b].att.out_proj.bias   = torch.nn.Parameter(sd[f"transformer.h.{b}.attn.c_proj.bias"])

        gpt.trf_blocks[b].ff.layers[0].weight = torch.nn.Parameter(sd[f"transformer.h.{b}.mlp.c_fc.weight"].T)
        gpt.trf_blocks[b].ff.layers[0].bias   = torch.nn.Parameter(sd[f"transformer.h.{b}.mlp.c_fc.bias"])
        gpt.trf_blocks[b].ff.layers[2].weight = torch.nn.Parameter(sd[f"transformer.h.{b}.mlp.c_proj.weight"].T)
        gpt.trf_blocks[b].ff.layers[2].bias   = torch.nn.Parameter(sd[f"transformer.h.{b}.mlp.c_proj.bias"])

        gpt.trf_blocks[b].norm1.scale = torch.nn.Parameter(sd[f"transformer.h.{b}.ln_1.weight"])
        gpt.trf_blocks[b].norm1.shift = torch.nn.Parameter(sd[f"transformer.h.{b}.ln_1.bias"])
        gpt.trf_blocks[b].norm2.scale = torch.nn.Parameter(sd[f"transformer.h.{b}.ln_2.weight"])
        gpt.trf_blocks[b].norm2.shift = torch.nn.Parameter(sd[f"transformer.h.{b}.ln_2.bias"])

    gpt.final_norm.scale = torch.nn.Parameter(sd["transformer.ln_f.weight"])
    gpt.final_norm.shift = torch.nn.Parameter(sd["transformer.ln_f.bias"])
    gpt.out_head.weight  = torch.nn.Parameter(sd["transformer.wte.weight"])

# 3. Load OpenAI GPT-2 weights and test real text generation!
if __name__ == "__main__":
    print("Downloading OpenAI GPT-2 (124M) pretrained weights...")
    hf_gpt2 = GPT2LMHeadModel.from_pretrained("gpt2")

    my_gpt = GPTModel(GPT_CONFIG_124M)
    load_weights_into_gpt(my_gpt, hf_gpt2)
    my_gpt.eval()

    tokenizer = tiktoken.get_encoding("gpt2")
    prompt = "Every effort moves you"
    encoded = torch.tensor(tokenizer.encode(prompt)).unsqueeze(0)

    out = generate_text_simple(my_gpt, encoded, max_new_tokens=20, context_size=1024)
    print("\nPrompt:", prompt)
    print("GPT-2 Output:\n", tokenizer.decode(out.squeeze(0).tolist()))
