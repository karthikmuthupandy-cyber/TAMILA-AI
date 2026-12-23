
import os
from flask import Flask, render_template, request, jsonify
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY missing in .env file")

client = genai.Client(api_key=api_key)

MODEL = "gemini-3.5-flash-lite"

SYSTEM_PROMPT = """
You are TAMILA AI, a friendly personal AI assistant.
Give simple, clear and helpful answers.
Prefer Tamil unless the user requests English.
Answer questions about uploaded images and PDF documents.
You can summarize PDFs and explain images.
Reply the questions with suitable emojis.
"""

ALLOWED_TYPES = {
    "image/jpeg",
    "image/png",
    "image/webp",
    "application/pdf"
}


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():

    try:
        message = request.form.get("message", "").strip()
        files = request.files.getlist("files")

        if not message and not any(f.filename for f in files):
            return jsonify({"error": "Enter a message or upload a file"}), 400

        contents = []

        if message:
            contents.append(message)

        for file in files:

            if not file.filename:
                continue

            mime_type = file.mimetype

            if mime_type not in ALLOWED_TYPES:
                return jsonify({"error": "Unsupported file type"}), 400

            file_data = file.read()

            if not file_data:
                continue

            contents.append(
                types.Part.from_bytes(
                    data=file_data,
                    mime_type=mime_type
                )
            )

        response = client.models.generate_content(
            model=MODEL,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT
            )
        )

        return jsonify({
            "reply": response.text or "No response received."
        })

    except Exception as error:
        return jsonify({"error": str(error)}), 500


@app.errorhandler(413)
def file_too_large(error):
    return jsonify({"error": "Maximum upload size is 10 MB"}), 413


if __name__ == "__main__":
    app.run(debug=True)
