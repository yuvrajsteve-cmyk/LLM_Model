import re 

with open ("my_text.txt", "r", encoding="utf-8") as f:
        raw_text = f.read()

tokens = re.split(r'([,.:;?_!"()\']|--|\s)', raw_text)
tokens = [item.strip() for item in tokens if item.strip()]

print("Total Tokens: ", len(tokens))
print("List of Tokens: \n", tokens)