import os
import tempfile

import anthropic
import pdfplumber
from dotenv import load_dotenv
from flask import Flask, render_template, request

load_dotenv()

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024  # 20 MB

client = anthropic.Anthropic()

ALLOWED_EXTENSIONS = {"pdf"}


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def extract_text(pdf_path: str) -> str:
    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages, 1):
            text = page.extract_text() or ""
            if text.strip():
                pages.append(f"--- PAGE {i} ---\n{text}")
    return "\n\n".join(pages)


def analyze_and_generate_appeal(document_text: str) -> dict:
    analysis_prompt = f"""You are an expert insurance appeals analyst. Analyze the following insurance document text and extract structured information.

DOCUMENT TEXT:
{document_text}

Respond in EXACTLY this format (use these exact headers):

## DOCUMENT TYPE
State whether this is a denial letter, policy document, EOB, or other. Be specific.

## DENIAL REASON
Extract the specific reason(s) for denial. Quote the exact language used. If no denial is present, state "No denial found - this appears to be a policy document only."

## RELEVANT POLICY LANGUAGE
Extract any language related to:
- Appeals process and procedures
- Deadlines for filing appeals (days/timeframes)
- Medical necessity definitions
- Coverage criteria
- Exclusions cited

Quote exact policy language where possible.

## KEY DEADLINES
List any deadlines mentioned (appeal filing deadlines, response timeframes, etc.) with exact dates or timeframes.

## MEDICAL NECESSITY DEFINITION
Extract the plan's own definition of medical necessity if present. Quote it exactly."""

    analysis = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=4096,
        messages=[{"role": "user", "content": analysis_prompt}],
    )
    analysis_text = analysis.content[0].text

    appeal_prompt = f"""You are an expert insurance appeals writer who helps patients fight wrongful denials. Based on the following document analysis, generate a strong appeal letter.

DOCUMENT ANALYSIS:
{analysis_text}

ORIGINAL DOCUMENT TEXT:
{document_text}

Write a formal appeal letter that:
1. Identifies the patient/member (use "[PATIENT NAME]" and "[MEMBER ID]" as placeholders)
2. References the specific denial and denial reason
3. Cites the insurer's OWN policy language back at them to argue why the denial is wrong
4. Uses the plan's own medical necessity definition to argue the service IS medically necessary
5. References any applicable state or federal law (ACA, ERISA, state prompt payment laws)
6. Notes the appeals deadline and that this appeal is timely filed
7. Requests a specific remedy (approve the service/claim)
8. Is assertive but professional

Use "[DATE]" for today's date, "[CLAIM NUMBER]" for claim references, and "[TREATING PHYSICIAN]" for doctor references.

Format the letter ready to send. Make it devastating."""

    appeal = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=4096,
        messages=[{"role": "user", "content": appeal_prompt}],
    )
    appeal_text = appeal.content[0].text

    return {
        "analysis": analysis_text,
        "appeal_letter": appeal_text,
        "page_count": document_text.count("--- PAGE"),
        "char_count": len(document_text),
    }


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    error = None

    if request.method == "POST":
        if "pdf" not in request.files:
            error = "No file uploaded."
        else:
            file = request.files["pdf"]
            if file.filename == "":
                error = "No file selected."
            elif not allowed_file(file.filename):
                error = "Only PDF files are allowed."
            else:
                try:
                    with tempfile.NamedTemporaryFile(
                        suffix=".pdf", delete=False
                    ) as tmp:
                        file.save(tmp.name)
                        tmp_path = tmp.name

                    document_text = extract_text(tmp_path)
                    os.unlink(tmp_path)

                    if not document_text.strip():
                        error = "Could not extract any text from this PDF. It may be scanned/image-based."
                    else:
                        result = analyze_and_generate_appeal(document_text)
                except anthropic.APIError as e:
                    error = f"Anthropic API error: {e.message}"
                except Exception as e:
                    error = f"Error processing PDF: {str(e)}"

    return render_template("index.html", result=result, error=error)


if __name__ == "__main__":
    app.run(debug=True, port=5001)
