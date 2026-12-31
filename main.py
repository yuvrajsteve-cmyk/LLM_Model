import os
import subprocess
import sys

def train_model():
    print("\n--- Training Model on my_data.json ---")
    subprocess.run([sys.executable, "step21_finetune_assistant.py"], check=True)
    print("\nTraining Complete! Model updated.")

def start_chat():
    print("\n--- Starting My Custom GPT-2 AI Assistant ---")
    subprocess.run([sys.executable, "step22_chat_ui.py"], check=True)

if __name__ == "__main__":
    print("========================================")
    print("   MY CUSTOM GPT-2 AI ASSISTANT (MAIN)  ")
    print("========================================")
    print("1. Start Chat UI (Open in Browser)")
    print("2. Train on new data (my_data.json) & Start Chat")
    print("========================================")

    choice = input("Enter your choice (1 or 2): ").strip()

    if choice == "2":
        train_model()
        start_chat()
    elif choice == "1":
        if not os.path.exists("gpt2_assistant.pth"):
            print("Trained model not found! Training first...")
            train_model()
        start_chat()
    else:
        print("Invalid choice. Please run again and enter 1 or 2.")
