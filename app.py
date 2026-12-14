
import os
import tempfile
import requests
import gradio as gr
import fitz

from docx import Document
from dotenv import load_dotenv
from google import genai



# ==================================================
# 1. CONFIGURATION
# ==================================================

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
MURF_API_KEY = os.getenv("MURF_API_KEY")

GEMINI_MODEL = "gemini-3.5-flash-lite"

if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY is missing in .env")

if not MURF_API_KEY:
    raise ValueError("MURF_API_KEY is missing in .env")

gemini_client = genai.Client(
    api_key=GOOGLE_API_KEY
)


def generate_gemini_text(prompt):
    try:
        response = gemini_client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt
        )
    except Exception as error:
        raise gr.Error(f"Gemini generation error: {error}")

    result = response.text
    if not result or not result.strip():
        raise gr.Error("Gemini returned an empty response. Please try again.")
    return result.strip()




# ==================================================
# 2. DOCUMENT EXTRACTION
# ==================================================

def extract_document_text(file_path):

    if not file_path:
        raise gr.Error("Please upload the required document.")

    extension = os.path.splitext(file_path)[1].lower()

    text = ""

    if extension == ".pdf":

        pdf = fitz.open(file_path)

        for page in pdf:
            text += page.get_text() + "\n"

        pdf.close()

    elif extension == ".docx":

        doc = Document(file_path)

        text = "\n".join(
            paragraph.text
            for paragraph in doc.paragraphs
        )

        for table in doc.tables:
            for row in table.rows:
                text += "\n" + " | ".join(
                    cell.text for cell in row.cells
                )

    else:
        raise gr.Error("Only PDF and DOCX files are supported.")

    if not text.strip():
        raise gr.Error(
            "Could not extract document text. "
            "Please check your file."
        )

    return text.strip()


# ==================================================
# 3. MURF TEXT TO SPEECH
# ==================================================

def generate_speech(text):

    url = "https://global.api.murf.ai/v1/speech/stream"

    headers = {
        "Content-Type": "application/json",
        "api-key": MURF_API_KEY
    }

    payload = {
        "text": text,
        "voiceId": "en-US-natalie",
        "model": "falcon-2.1",
        "locale": "en-US",
        "sampleRate": 24000,
        "format": "MP3"
    }

    response = requests.post(
        url,
        headers=headers,
        json=payload,
        stream=True,
        timeout=120
    )

    if not response.ok:
        raise gr.Error(
            f"Murf API error: {response.status_code} "
            f"- {response.text[:1000]}"
        )

    audio_file = tempfile.NamedTemporaryFile(
        suffix=".mp3",
        delete=False
    )

    with audio_file:
        for chunk in response.iter_content(chunk_size=4096):
            if chunk:
                audio_file.write(chunk)

    return audio_file.name


# ==================================================
# 4. SPEECH TRANSCRIPTION
# ==================================================

def transcribe_audio(audio_path):

    if audio_path is None:
        raise gr.Error("Please record your answer.")

    extension = os.path.splitext(audio_path)[1].lower()

    mime_types = {
        ".wav": "audio/wav",
        ".mp3": "audio/mpeg",
        ".webm": "audio/webm",
        ".ogg": "audio/ogg",
        ".m4a": "audio/mp4"
    }

    mime_type = mime_types.get(extension)

    if not mime_type:
        raise gr.Error("Unsupported audio format.")

    with open(audio_path, "rb") as audio_file:
        audio_bytes = audio_file.read()

    response = gemini_client.models.generate_content(
        model=GEMINI_MODEL,
        contents=[
            (
                "Transcribe the candidate's spoken answer accurately. "
                "Return only the spoken words. "
                "Do not answer the candidate."
            ),
            {
                "mime_type": mime_type,
                "data": audio_bytes
            }
        ]
    )

    transcription = response.text

    if not transcription or not transcription.strip():
        raise gr.Error("Could not understand your audio. Try again.")

    return transcription.strip()


# ==================================================
# 5. DYNAMIC UPLOAD VISIBILITY
# ==================================================

def update_upload_fields(topic):

    resume_visible = topic in [
        "Resume",
        "Resume + JD"
    ]

    jd_visible = topic in [
        "Job Description",
        "Resume + JD"
    ]

    return (
        gr.update(visible=resume_visible),
        gr.update(visible=jd_visible)
    )


# ==================================================
# 6. BUILD CANDIDATE CONTEXT
# ==================================================

def build_candidate_context(
    topic,
    resume_path,
    jd_path
):

    context = ""

    if topic == "Resume":

        resume_text = extract_document_text(resume_path)

        context = f"""
CANDIDATE RESUME:

{resume_text[:18000]}
"""

    elif topic == "Job Description":

        jd_text = extract_document_text(jd_path)

        context = f"""
JOB DESCRIPTION:

{jd_text[:18000]}
"""

    elif topic == "Resume + JD":

        resume_text = extract_document_text(resume_path)
        jd_text = extract_document_text(jd_path)

        context = f"""
CANDIDATE RESUME:

{resume_text[:18000]}


JOB DESCRIPTION:

{jd_text[:18000]}
"""

    else:

        context = (
            "This is a general technical or communication interview. "
            "No resume or job description was supplied."
        )

    return context


# ==================================================
# 7. INTERVIEW PROMPT
# ==================================================

def create_interview_prompt(
    topic,
    candidate_context,
    question_count
):

    return f"""
You are Natalie, a professional and friendly AI interviewer.

Your task is to conduct an interview with the candidate.

SELECTED INTERVIEW TOPIC:
{topic}

CANDIDATE INFORMATION:
{candidate_context}

INTERVIEW RULES:

1. Conduct exactly FIVE questions.
2. Ask ONE question at a time.
3. Keep questions conversational and clear.
4. Adapt the next question based on the candidate's previous answer.
5. Never invent candidate experience or skills.
6. Do not reveal the correct answer.
7. Do not provide feedback during the interview.
8. Do not repeat previously asked questions.

TOPIC-SPECIFIC RULES:

If the topic is Resume:
Ask questions about actual projects, skills, experience,
technologies and achievements in the uploaded resume.

If the topic is Job Description:
Ask questions based on the skills, responsibilities,
technologies and expectations in the uploaded JD.

If the topic is Resume + JD:
Compare the candidate's resume with the job description.
Ask questions about relevant projects, matching skills,
missing or less-demonstrated skills and role-specific scenarios.

If the topic is Python, Generative AI, Machine Learning,
SQL or English:
Conduct a normal interview focused on the selected topic.

QUESTION DISTRIBUTION:

Use a suitable mix of:
- Fundamental knowledge
- Resume or role-specific questions, where applicable
- Practical scenarios
- Deeper technical questions
- Problem-solving questions

CURRENT QUESTION NUMBER:
{question_count} out of 5.

Generate ONLY the next interview question.
"""


# ==================================================
# 8. START INTERVIEW
# ==================================================

def start_interview(
    topic,
    resume_path,
    jd_path
):

    candidate_context = build_candidate_context(
        topic,
        resume_path,
        jd_path
    )

    prompt = create_interview_prompt(
        topic,
        candidate_context,
        1
    )

    first_question = generate_gemini_text(prompt)

    if not first_question:
        raise gr.Error("Natalie could not generate a question.")

    history = [
        {"role": "Natalie", "content": first_question}
    ]

    question_count = 1

    audio_path = generate_speech(first_question)

    return (
        first_question,
        history,
        question_count,
        None,
        "",
        audio_path,
        candidate_context
    )


# ==================================================
# 9. SUBMIT CANDIDATE VOICE ANSWER
# ==================================================

def submit_voice_answer(
    topic,
    audio_path,
    history,
    question_count,
    candidate_context
):
    if not history or question_count < 1:
        raise gr.Error("Please start the interview first.")

    if question_count > 5:
        raise gr.Error("This interview has already been completed.")

    candidate_answer = transcribe_audio(audio_path)
    history = history + [
        {"role": "Candidate", "content": candidate_answer}
    ]

    # Finish only after the candidate has answered question five.
    if question_count == 5:
        completion_message = (
            "Thank you for completing all five questions. "
            "That concludes your interview. Thank you for your time!"
        )
        audio_path = generate_speech(completion_message)
        return (
            completion_message,
            history,
            6,
            None,
            candidate_answer,
            audio_path,
            candidate_context
        )

    next_question_number = question_count + 1
    prompt = create_interview_prompt(
        topic,
        candidate_context,
        next_question_number
    )

    history_text = "\n".join(
        f"{item['role']}: {item['content']}" for item in history
    )
    full_prompt = (
        f"{prompt}\n\n"
        f"INTERVIEW CONVERSATION SO FAR:\n{history_text}\n\n"
        "Based on the candidate's answers and the conversation above, "
        "generate the next distinct interview question. "
        "Output only that question."
    )

    next_question = generate_gemini_text(full_prompt)
    history = history + [
        {"role": "Natalie", "content": next_question}
    ]
    audio_path = generate_speech(next_question)

    return (
        next_question,
        history,
        next_question_number,
        None,
        candidate_answer,
        audio_path,
        candidate_context
    )


# 10. GRADIO USER INTERFACE
# ==================================================

with gr.Blocks(
    title="Natalie - AI Interview Assistant"
) as demo:

    gr.Markdown(
        """
        # Natalie - AI Interview Assistant

        Welcome! Select your interview topic.
        Natalie will conduct a personalized five-question interview.

        **Use your microphone to answer Natalie's questions.**
        """
    )

    # Interview topic dropdown
    topic = gr.Dropdown(
        choices=[
            "Python",
            "Generative AI",
            "Machine Learning",
            "SQL",
            "English",
            "Resume",
            "Job Description",
            "Resume + JD"
        ],
        value="Generative AI",
        label="Interview Topic"
    )

    # Resume upload section
    with gr.Column(visible=False) as resume_section:

        resume_input = gr.File(
            label="Upload Your Resume",
            file_types=[".pdf", ".docx"],
            type="filepath"
        )

    # Job description upload section
    with gr.Column(visible=False) as jd_section:

        jd_input = gr.File(
            label="Upload Job Description",
            file_types=[".pdf", ".docx"],
            type="filepath"
        )

    # Change upload fields based on topic
    topic.change(
        fn=update_upload_fields,
        inputs=[topic],
        outputs=[
            resume_section,
            jd_section
        ]
    )

    start_button = gr.Button(
        "Start Interview",
        variant="primary"
    )

    # Interview states
    history = gr.State([])
    question_count = gr.State(0)
    candidate_context = gr.State("")

    # Natalie's question
    question_display = gr.Textbox(
        label="Natalie's Question",
        lines=3,
        interactive=False
    )

    # Natalie's voice
    voice_output = gr.Audio(
        label="Natalie's Voice",
        type="filepath",
        autoplay=True,
        interactive=False
    )

    # Candidate microphone
    audio_input = gr.Audio(
        sources=["microphone"],
        type="filepath",
        format="wav",
        label="Record Your Answer"
    )

    submit_button = gr.Button(
        "Submit Voice Answer",
        variant="primary"
    )

    # Recognized answer
    transcription_display = gr.Textbox(
        label="Your Recognized Answer",
        lines=3,
        interactive=False
    )

    # Start interview
    start_button.click(
        fn=start_interview,
        inputs=[
            topic,
            resume_input,
            jd_input
        ],
        outputs=[
            question_display,
            history,
            question_count,
            audio_input,
            transcription_display,
            voice_output,
            candidate_context
        ]
    )

    # Submit answer
    submit_button.click(
        fn=submit_voice_answer,
        inputs=[
            topic,
            audio_input,
            history,
            question_count,
            candidate_context
        ],
        outputs=[
            question_display,
            history,
            question_count,
            audio_input,
            transcription_display,
            voice_output,
            candidate_context
        ]
    )


# ==================================================
# 11. LAUNCH
# ==================================================

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 10000))
    )
