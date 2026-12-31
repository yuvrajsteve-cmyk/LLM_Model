import re

with open("my_text.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()

tokens = re.split(r'([,.:;?_!"()\']|--|\s)', raw_text)
tokens = [item.strip() for item in tokens if item.strip()]

unique_tokens = sorted(set(tokens))
print("Total diffrent tokens: ", len(unique_tokens))

vocab = {token: idx for idx, token in enumerate(unique_tokens)}

print("\n My Vocabulary:")
for word, number in vocab.items():
    print(f"`{word}`  ----> {number}") 

encoded_ids = [vocab[t] for t in tokens]
print("\nToken IDs:\n", encoded_ids)