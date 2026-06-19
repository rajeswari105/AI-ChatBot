import streamlit as st
from PIL import Image
from google import genai
from gtts import gTTS
from audio_recorder_streamlit import audio_recorder
from pypdf import PdfReader
import speech_recognition as sr
import tempfile
import io
import time

# =========================
# PAGE CONFIG (must be first)
# =========================
st.set_page_config(
    page_title="AI Chatbot",
    page_icon="🤖",
    layout="wide"
)

# =========================
# CSS (Bottom Fixed Chat Bar)
# =========================
st.markdown(
    """
    <style>
    .main {
        padding-bottom: 140px;
    }

    .chat-footer {
        position: fixed;
        bottom: 0;
        left: 0;
        width: 100%;
        background: white;
        padding: 12px 15px;
        border-top: 1px solid #ddd;
        z-index: 9999;
    }

    .chat-input input {
        border-radius: 20px;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# =========================
# Gemini Client
# =========================
client = genai.Client(api_key=st.secrets["GOOGLE_API_KEY"])

# =========================
# Title
# =========================
st.title("🤖 AI Assistant")

# =========================
# Session State
# =========================
if "messages" not in st.session_state:
    st.session_state.messages = []

if "pdf_chunks" not in st.session_state:
    st.session_state.pdf_chunks = []

# =========================
# Helper: Chunk PDF
# =========================
def chunk_text(text, chunk_size=5000):
    return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]

# =========================
# SIDEBAR
# =========================
with st.sidebar:
    st.header("⚙️ Settings")

    speak_enabled = st.checkbox("🔊 Enable Text To Speech", value=True)

    st.divider()

    chat_export = ""
    for msg in st.session_state.messages:
        chat_export += f"{msg['role']}: {msg['content']}\n\n"

    st.download_button(
        "⬇ Download Chat",
        data=chat_export,
        file_name="chat_history.txt",
        mime="text/plain"
    )

    st.divider()

    if st.button("🗑 Clear Chat"):
        st.session_state.messages = []
        st.session_state.pdf_chunks = []
        st.rerun()

# =========================
# CHAT HISTORY
# =========================
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# =========================
# FOOTER UI (FIXED BOTTOM BAR)
# =========================
st.markdown('<div class="chat-footer">', unsafe_allow_html=True)

col1, col2, col3 = st.columns([1, 8, 1])

with col1:
    uploaded_file = st.file_uploader(
        "📎",
        type=["pdf", "png", "jpg", "jpeg"],
        label_visibility="collapsed"
    )

with col2:
    typed_input = st.text_input(
        "Type your message...",
        label_visibility="collapsed",
        placeholder="Type your message..."
    )

with col3:
    audio_bytes = audio_recorder(
        text="",
        icon_name="microphone",
        icon_size="2x"
    )

st.markdown('</div>', unsafe_allow_html=True)

# =========================
# HANDLE UPLOAD
# =========================
pdf_text = ""
image = None

if uploaded_file:
    try:
        if uploaded_file.type == "application/pdf":
            reader = PdfReader(uploaded_file)

            pdf_text = ""
            for page in reader.pages:
                text = page.extract_text()
                if text:
                    pdf_text += text + "\n"

            st.session_state.pdf_chunks = chunk_text(pdf_text)

            st.success(f"✅ PDF Uploaded ({len(st.session_state.pdf_chunks)} chunks)")

        elif uploaded_file.type.startswith("image"):
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", use_container_width=True)
            st.success("✅ Image Uploaded")

    except Exception as e:
        st.error(f"Upload Error: {e}")

# =========================
# VOICE INPUT
# =========================
voice_text = ""

if audio_bytes:
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp_audio:
            temp_audio.write(audio_bytes)
            audio_path = temp_audio.name

        recognizer = sr.Recognizer()

        with sr.AudioFile(audio_path) as source:
            audio_data = recognizer.record(source)

        voice_text = recognizer.recognize_google(audio_data)

    except Exception as e:
        st.warning(f"Voice Recognition Error: {e}")

# =========================
# FINAL INPUT PRIORITY
# =========================
user_input = typed_input

if voice_text:
    user_input = voice_text

# =========================
# CHAT PROCESSING
# =========================
if user_input:

    with st.chat_message("user"):
        st.markdown(user_input)

    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    conversation_history = ""
    for msg in st.session_state.messages:
        conversation_history += f"{msg['role']}: {msg['content']}\n"

    with st.chat_message("assistant"):

        with st.spinner("🤖 Thinking..."):

            try:
                response = None

                for attempt in range(3):
                    try:
                        if len(st.session_state.pdf_chunks) > 0:
                            relevant_text = "\n".join(st.session_state.pdf_chunks[:5])

                            prompt = f"""
Conversation History:
{conversation_history}

PDF Content:
{relevant_text}

User Question:
{user_input}
"""

                        else:
                            prompt = f"""
Conversation History:
{conversation_history}

User:
{user_input}
"""

                        response = client.models.generate_content(
                            model="gemini-2.5-flash-lite",
                            contents=prompt
                        )
                        break

                    except Exception as retry_error:
                        if "503" in str(retry_error) and attempt < 2:
                            time.sleep(5)
                        else:
                            raise

                bot_reply = response.text if response else "No response."

            except Exception as e:
                if "RESOURCE_EXHAUSTED" in str(e) or "429" in str(e):
                    bot_reply = "Daily limit reached, please try again later"
                else:
                    bot_reply = f"Error: {str(e)}"

        st.markdown(bot_reply)

        # TEXT TO SPEECH
        if speak_enabled:
            try:
                tts = gTTS(text=bot_reply, lang="en")
                audio_buffer = io.BytesIO()
                tts.write_to_fp(audio_buffer)

                st.audio(audio_buffer.getvalue(), format="audio/mp3")

            except Exception as e:
                st.warning(f"TTS Error: {e}")

    st.session_state.messages.append({
        "role": "assistant",
        "content": bot_reply
    })