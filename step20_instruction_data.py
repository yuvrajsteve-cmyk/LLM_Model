import tiktoken
import torch
from torch.utils.data import Dataset, DataLoader

# 1. Sample Instruction-Response Dataset (Alpaca Style)
instruction_data = [
    {
        "instruction": "What is the capital of India?",
        "input": "",
        "output": "The capital of India is New Delhi."
    },
    {
        "instruction": "Translate 'Good morning' into Punjabi.",
        "input": "",
        "output": "'Good morning' in Punjabi is 'Sat Sri Akal' or 'Shubh Saver'."
    },
    {
        "instruction": "Give a synonym for the word 'fast'.",
        "input": "",
        "output": "A synonym for 'fast' is 'quick' or 'rapid'."
    },
    {
        "instruction": "Convert the given sentence to uppercase.",
        "input": "hello world",
        "output": "HELLO WORLD"
    },
    {
        "instruction": "What is Python?",
        "input": "",
        "output": "Python is a popular, easy-to-learn programming language used for AI and web development."
    }
]

# 2. Function to format each entry into Alpaca Prompt Style
def format_input(entry):
    instruction_text = (
        f"Below is an instruction that describes a task. "
        f"Write a response that appropriately completes the request."
        f"\n\n### Instruction:\n{entry['instruction']}"
    )
    input_text = f"\n\n### Input:\n{entry['input']}" if entry["input"] else ""
    return instruction_text + input_text

# 3. Custom Dataset Class for Instruction Fine-Tuning
class InstructionDataset(Dataset):
    def __init__(self, data, tokenizer):
        self.data = data
        self.encoded_texts = []
        for entry in data:
            instruction_plus_input = format_input(entry)
            response_text = f"\n\n### Response:\n{entry['output']}"
            full_text = instruction_plus_input + response_text
            self.encoded_texts.append(tokenizer.encode(full_text))

    def __getitem__(self, index):
        return self.encoded_texts[index]

    def __len__(self):
        return len(self.data)

# 4. Test formatting and tokenization
if __name__ == "__main__":
    tokenizer = tiktoken.get_encoding("gpt2")
    dataset = InstructionDataset(instruction_data, tokenizer)

    print("Formatted Sample Prompt:\n")
    print(format_input(instruction_data[0]) + f"\n\n### Response:\n{instruction_data[0]['output']}")
    print("\nTotal Instruction Samples:", len(dataset))
    print("Tokenized Length of Sample 1:", len(dataset[0]))
