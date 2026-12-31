import torch
import torch.nn as nn

# 1. Layer Normalization (Keeps numbers stable with mean=0 and variance=1)
class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift

# 2. GELU Activation Function (Smooth activation used in GPT-2)
class GELU(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(
            torch.sqrt(torch.tensor(2.0 / torch.pi)) *
            (x + 0.044715 * torch.pow(x, 3))
        ))

# 3. FeedForward Network (Expands dimension by 4x and contracts back)
class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]),
            GELU(),
            nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"]),
        )

    def forward(self, x):
        return self.layers(x)

# 4. Test all components together
if __name__ == "__main__":
    torch.manual_seed(123)
    GPT_CONFIG_124M = {"emb_dim": 768}

    x = torch.rand(2, 4, 768)  # 2 sentences, 4 tokens, 768 embedding size
    ln = LayerNorm(emb_dim=768)
    ffn = FeedForward(GPT_CONFIG_124M)

    out_ln = ln(x)
    out_ffn = ffn(out_ln)

    print("Input Shape:      ", x.shape)
    print("LayerNorm Mean:   ", out_ln.mean(dim=-1)[0])
    print("FeedForward Shape:", out_ffn.shape)
