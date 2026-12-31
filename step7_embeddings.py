import torch
from step6_dataloader import create_dataloader_v1

with open("my_text.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()

max_length = 4
dataloader = create_dataloader_v1(raw_text, batch_size=2, max_length=max_length, stride=2)
inputs, targets = next(iter(dataloader))

print ("Token IDs (2x4):\n", inputs)

vocab_size = 50257
output_dim = 3

torch.manual_seed(123)
token_embedding_layer = torch.nn.Embedding(vocab_size, output_dim)
pos_embedding_layer = torch.nn.Embedding(max_length, output_dim)

token_embeddings = token_embedding_layer(torch.arange(max_length))
print("\nToken Embeddings Shape: ", token_embeddings.shape)

pos_embeddings = pos_embedding_layer(torch.arange(max_length))
print("Positional Embeddings Shape: ", pos_embeddings.shape)

inputs_embeddngs = token_embeddings + pos_embeddings
print("\nFinal Input Embeddings (Shape): ", inputs_embeddngs.shape)
print("\nFirst Four Sentence's Vectors:\n", inputs_embeddngs[0])