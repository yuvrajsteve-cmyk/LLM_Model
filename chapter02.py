with open("my_text.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()

print("Total Characters: ", len(raw_text))
print ("My text:\n", raw_text)