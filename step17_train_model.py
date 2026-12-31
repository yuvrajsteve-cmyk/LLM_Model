import tiktoken
import torch
from step6_dataloader import create_dataloader_v1
from step15_gpt_model import GPTModel, generate_text_simple

# 1. Training text sample (From Edith Wharton's "The Verdict")
text_data = (
    "I HAD always thought Jack Gisburn rather a cheap genius--though a good fellow enough--"
    "so it was no great surprise to me to hear that, in the height of his glory, he had "
    "dropped his painting, married a rich widow, and established himself in a villa on the "
    "Riviera. (Though I rather thought it would have been Rome or Florence.) "
    "The height of his glory--that was what the women called it. I can hear Mrs. Gideon "
    "Thwing--his last Chicago sitter--deploring his unaccountable abdication. "
    "Of course it's going to send the value of my picture way up; but I don't think of "
    "that, Mr. Rickham--the loss to Arrt is all I think of."
)

# 2. Small GPT Config so it trains in ~15 seconds on your CPU
GPT_CONFIG_SMALL = {
    "vocab_size": 50257,
    "context_length": 64,
    "emb_dim": 256,
    "n_heads": 4,
    "n_layers": 4,
    "drop_rate": 0.1,
    "qkv_bias": False
}

torch.manual_seed(123)
device = torch.device("cpu")
model = GPTModel(GPT_CONFIG_SMALL).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.0004, weight_decay=0.1)
tokenizer = tiktoken.get_encoding("gpt2")

# 3. Create DataLoader
train_loader = create_dataloader_v1(
    text_data,
    batch_size=2,
    max_length=GPT_CONFIG_SMALL["context_length"],
    stride=GPT_CONFIG_SMALL["context_length"]
)

# 4. Training Loop (15 Epochs)
num_epochs = 15
for epoch in range(num_epochs):
    model.train()
    total_loss = 0
    for input_batch, target_batch in train_loader:
        optimizer.zero_grad()
        logits = model(input_batch)
        loss = torch.nn.functional.cross_entropy(
            logits.flatten(0, 1), target_batch.flatten()
        )
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    if (epoch + 1) % 3 == 0:
        print(f"Epoch {epoch+1:02d}/{num_epochs} | Loss: {total_loss/len(train_loader):.4f}")

# 5. Test text generation after training
model.eval()
start_text = "I had always thought Jack"
encoded = torch.tensor(tokenizer.encode(start_text)).unsqueeze(0)
out = generate_text_simple(model, encoded, max_new_tokens=15, context_size=64)
print("\nGenerated Text After Training:\n", tokenizer.decode(out.squeeze(0).tolist()))

# 6. Save trained model weights
torch.save(model.state_dict(), "my_trained_gpt.pth")
print("\nModel saved to my_trained_gpt.pth")
