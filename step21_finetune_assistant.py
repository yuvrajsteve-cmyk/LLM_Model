import tiktoken
import torch
from torch.utils.data import DataLoader
from transformers import GPT2LMHeadModel
from step15_gpt_model import GPTModel
from step18_load_gpt2 import GPT_CONFIG_124M, load_weights_into_gpt
from step19_smart_generate import generate
from step20_instruction_data import instruction_data, format_input, InstructionDataset

# 1. Custom Collate Function (Pads batches and masks prompt tokens with -100)
def custom_collate_fn(batch, pad_token_id=50256, ignore_index=-100, device="cpu"):
    batch_max_length = max(len(item) + 1 for item in batch)
    inputs_lst, targets_lst = [], []

    for item in batch:
        new_item = item.copy()
        new_item += [pad_token_id]
        padded = new_item + [pad_token_id] * (batch_max_length - len(new_item))

        inputs = torch.tensor(padded[:-1])
        targets = torch.tensor(padded[1:])

        # Mask padding tokens after the first endoftext token
        mask = targets == pad_token_id
        indices = torch.nonzero(mask).squeeze()
        if indices.numel() > 1:
            targets[indices[1:]] = ignore_index

        inputs_lst.append(inputs)
        targets_lst.append(targets)

    return torch.stack(inputs_lst).to(device), torch.stack(targets_lst).to(device)

# 2. Load Pretrained GPT-2 (124M)
print("Loading GPT-2 (124M) for Instruction Fine-Tuning...")
tokenizer = tiktoken.get_encoding("gpt2")
hf_gpt2 = GPT2LMHeadModel.from_pretrained("gpt2")
model = GPTModel(GPT_CONFIG_124M)
load_weights_into_gpt(model, hf_gpt2)

# 3. Prepare DataLoader and Optimizer
train_dataset = InstructionDataset(instruction_data, tokenizer)
train_loader = DataLoader(
    train_dataset,
    batch_size=2,
    collate_fn=custom_collate_fn,
    shuffle=True
)

optimizer = torch.optim.AdamW(model.parameters(), lr=0.00005, weight_decay=0.1)

# 4. Fine-Tune for 5 Epochs
num_epochs = 5
for epoch in range(num_epochs):
    model.train()
    total_loss = 0
    for inputs, targets in train_loader:
        optimizer.zero_grad()
        logits = model(inputs)
        loss = torch.nn.functional.cross_entropy(
            logits.flatten(0, 1), targets.flatten(), ignore_index=-100
        )
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    print(f"Epoch {epoch+1}/{num_epochs} | Fine-Tuning Loss: {total_loss/len(train_loader):.4f}")

# 5. Test our Fine-Tuned Assistant!
model.eval()
test_question = {"instruction": "What is the capital of India?", "input": ""}
prompt = format_input(test_question) + "\n\n### Response:\n"
encoded = torch.tensor(tokenizer.encode(prompt)).unsqueeze(0)

out = generate(model, encoded, max_new_tokens=15, context_size=1024, temperature=0.1, top_k=10)
full_response = tokenizer.decode(out.squeeze(0).tolist())
answer_only = full_response[len(prompt):].split("<|endoftext|>")[0].strip()

print("\nQuestion:", test_question["instruction"])
print("Assistant Answer:", answer_only)

# 6. Save Fine-Tuned Assistant Weights
torch.save(model.state_dict(), "gpt2_assistant.pth")
print("\nFine-tuned assistant saved to gpt2_assistant.pth")
