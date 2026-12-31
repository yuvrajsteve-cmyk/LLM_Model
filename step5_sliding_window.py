import tiktoken

tokenizer = tiktoken.get_encoding("gpt2")

with open("my_text.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()

enc_text = tokenizer.encode(raw_text)
context_size = 4

x = enc_text[:context_size]
y = enc_text[1:context_size + 1]

print ("Input IDs (x): ", x)
print("Target IDs (y): ", y)

print("\n--- How Model Learns (Step-by-Step) ---")
for i in range(1, context_size + 1):
    context = enc_text[:i]
    desired = enc_text[i]
    print(f"{tokenizer.decode(context)!r}  ----> {tokenizer.decode([desired])!r}")