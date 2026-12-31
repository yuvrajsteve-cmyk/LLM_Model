import tiktoken

tokenizer = tiktoken.get_encoding("gpt2")

with open("my_text.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()

token_ids = tokenizer.encode(raw_text)

print("GPT-2 Total Tokens: ", len(token_ids))
print("Token IDs List", token_ids)

decoded_text = tokenizer.decode(token_ids)
print("Remake Text: \n", decoded_text)

test_word = "Sat Sri Akal, Yuvraj!"
test_ids = tokenizer.encode(test_word)
print(f"\n`{test_word}` Token IDs:", test_ids)
print("Single Pecies: ", [tokenizer.decode([i]) for i in test_ids])