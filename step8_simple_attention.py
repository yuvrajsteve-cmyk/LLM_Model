import torch

inputs = torch.tensor(
    [[0.43, 0.15, 0.89],
    [0.55, 0.87, 0.66],
    [0.57, 0.85, 0.64],
    [0.22, 0.58, 0.33],
    [0.77, 0.25, 0.10],
    [0.05, 0.80, 0.55]]
)

query = inputs[1]
attn_scores_2 = torch.empty(inputs.shape[0])

for i, x_i in enumerate(inputs):
    attn_scores_2[i] = torch.dot(x_i, query)

print("1. Attention Scores ('journey s' relation to others):\n", attn_scores_2)

attn_weights_2 = torch.softmax(attn_scores_2, dim=0)
print("\n2. Attention Weights (Softmax - total sum 1):\n", attn_scores_2)
print("Weights total sum: ", attn_weights_2.sum())

context_vec_2 = torch.zeros(query.shape)
for i, x_i in enumerate(inputs):
    context_vec_2 += attn_weights_2[i] * x_i

print("\n3. 'journey' new Context Vector:\n", context_vec_2)    