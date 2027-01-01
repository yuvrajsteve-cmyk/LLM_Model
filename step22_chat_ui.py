import asyncio
import datetime
import os
import subprocess
import edge_tts
import gradio as gr
import speech_recognition as sr
import torch
import wikipedia
from ddgs import DDGS
from transformers import AutoModelForCausalLM, AutoTokenizer
from memory_engine import memorize_file, recall_memory

# 1. Load Smart Reasoning Brain (Qwen2.5-0.5B-Instruct)
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
print(f"Loading JARVIS Reasoning Engine ({MODEL_ID})...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32)
model.eval()

# 2. System Actions (PC Control & Live System Info)
def check_pc_actions(question):
    q = question.lower()
    if "time" in q or "date" in q:
        now = datetime.datetime.now().strftime("%Y-%m-%d %I:%M %p")
        return f"Sir, the current date and time is {now}."
    if "open chrome" in q or "open browser" in q:
        subprocess.Popen(["google-chrome"], stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
        return "Right away, Sir. Opening Google Chrome on your Linux Mint system."
    if "system status" in q or "ram" in q or "cpu" in q:
        mem = os.popen("free -h | grep Mem").read().strip()
        return f"Sir, your Linux system memory status is: {mem}"
    return None

# 3. Safe Live Internet Search
def search_web(query):
    info = []
    try:
        clean_q = query.lower().replace("who is", "").replace("what is", "").replace("?", "").strip()
        wiki_hits = wikipedia.search(clean_q)
        if wiki_hits:
            info.append("Wikipedia: " + wikipedia.summary(wiki_hits[0], sentences=2))
    except Exception:
        pass

    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, region="in-en", safesearch="on", max_results=2))
            for r in results:
                info.append(f"Web ({r['title']}): {r['body']}")
    except Exception:
        pass

    return "\n".join(info)[:900]

# 4. Convert Text Response into British JARVIS Voice (en-GB-RyanNeural)
async def make_jarvis_voice(text, output_file="jarvis_reply.mp3"):
    clean_text = text.replace("⚡", "").replace("✅", "").replace("*", "")
    communicate = edge_tts.Communicate(clean_text, voice="en-GB-RyanNeural", rate="+5%")
    await communicate.save(output_file)
    return output_file

# 5. Convert User Voice (Mic Audio) to Text
def listen_to_user(audio_path):
    if not audio_path:
        return ""
    recognizer = sr.Recognizer()
    try:
        with sr.AudioFile(audio_path) as source:
            audio_data = recognizer.record(source)
            return recognizer.recognize_google(audio_data)
    except Exception as e:
        return f"(Could not hear clearly: {e})"

# 6. Main JARVIS Brain Function (Supports Both Text & Voice!)
def jarvis_think(text_question, voice_audio, use_internet=True):
    question = text_question.strip() if text_question else ""
    if voice_audio:
        spoken_text = listen_to_user(voice_audio)
        if spoken_text and not spoken_text.startswith("(Could not"):
            question = spoken_text

    if not question:
        return "Please type a question or speak into the microphone, Sir.", None

    action_result = check_pc_actions(question)
    if action_result:
        audio_out = asyncio.run(make_jarvis_voice(action_result))
        return f"🎙️ You: {question}\n\n⚡ JARVIS:\n{action_result}", audio_out

    book_memory = recall_memory(question, top_k=2)
    web_memory = search_web(question) if use_internet else ""

    context = ""
    if book_memory:
        context += f"From Uploaded Books:\n{book_memory}\n\n"
    if web_memory:
        context += f"From Live Internet:\n{web_memory}\n\n"

    messages = [
        {
            "role": "system",
            "content": (
                "You are JARVIS, a smart, loyal AI assistant built by Yuvraj on Linux Mint. "
                "Address the user respectfully as 'Sir' or 'Yuvraj', answer concisely, and give one helpful follow-up suggestion."
            )
        },
        {
            "role": "user",
            "content": f"Context:\n{context}\nQuestion: {question}" if context else question
        }
    ]

    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt")

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=120,
            temperature=0.4,
            do_sample=True
        )

    response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
    audio_out = asyncio.run(make_jarvis_voice(response))
    return f"🎙️ You: {question}\n\n🤖 JARVIS:\n{response}", audio_out

# 7. Upload Book / Document Tab
def upload_book(file_obj):
    if file_obj is None:
        return "Please upload a .pdf or .txt file first!"
    new_chunks, total_chunks = memorize_file(file_obj.name)
    return f"✅ Memorized {new_chunks} sections permanently! Total blocks in brain: {total_chunks}"

chat_tab = gr.Interface(
    fn=jarvis_think,
    inputs=[
        gr.Textbox(lines=2, placeholder="Type command or leave blank if speaking...", label="Text Command / Question"),
        gr.Audio(sources=["microphone"], type="filepath", label="Speak to JARVIS (Microphone)"),
        gr.Checkbox(value=True, label="Use Live Internet Search")
    ],
    outputs=[
        gr.Textbox(lines=7, label="JARVIS Text & Suggestion"),
        gr.Audio(label="JARVIS Voice Response", autoplay=True)
    ],
    title="J.A.R.V.I.S. — Voice + Memory + Web + PC Control"
)

book_tab = gr.Interface(
    fn=upload_book,
    inputs=gr.File(file_types=[".pdf", ".txt"], label="Feed Any Book or Notes (.pdf / .txt)"),
    outputs=gr.Textbox(lines=2, label="Memory Status"),
    title="Permanent Knowledge Bank (FAISS)"
)

demo = gr.TabbedInterface([chat_tab, book_tab], ["JARVIS Voice & Chat", "Feed Knowledge"])

if __name__ == "__main__":
    demo.launch()
