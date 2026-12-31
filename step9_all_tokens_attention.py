import torch

inputs = torch.tensor(
    [[0.43, 0.12, 0.89],
    [0.55, 0.87, 0.66],
    [0.57, 0.85, .64],
    [0.22, 0.58, 0.33],
    [0.77, 0.25, 0.10],
    [0.05, 0.80, 0.55]]
)

attn_scores = inputs @ inputs.T
print("1. Attention Scores (6x6 Matrix):\n", attn_scores)

attn_weights = torch.softmax(attn_scores, dim=-1)
print("\n2. Attention Weights (Softmax):\n", attn_weights)
print("Row Sums:", attn_weights.sum(dim=-1))

all_context_vecs = attn_weights @ inputs
print("\n3. All Context Vectors (6x3):\n", all_context_vecs)