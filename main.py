import subprocess
import sys

if __name__ == "__main__":
    print("========================================")
    print("      STARTING JARVIS AI ASSISTANT      ")
    print("========================================")
    subprocess.run([sys.executable, "step22_chat_ui.py"], check=True)
