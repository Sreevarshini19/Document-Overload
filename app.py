from flask import Flask, render_template, request
from ocr_utils import extract_text_from_file
import os

# Summarization imports
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

# ---------------- Flask Setup ----------------
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'

# ---------------- Load Summarization Model ----------------
model_name = "google/long-t5-tglobal-base"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)

# ---------------- Routes ----------------
@app.route('/', methods=['GET', 'POST'])
def index():
    result = None

    if request.method == 'POST':
        uploaded_file = request.files['document']
        if uploaded_file.filename != '':
            # Save uploaded file
            os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], uploaded_file.filename)
            uploaded_file.save(filepath)

            # 1️⃣ Extract text from PDF
            text = extract_text_from_file(filepath)

            # 2️⃣ Summarize extracted text
            inputs = tokenizer(
                text,
                return_tensors="pt",
                max_length=16384,
                truncation=True
            )
            input_ids = inputs["input_ids"].to(device)

            summary_ids = model.generate(
                input_ids,
                max_length=500,
                min_length=100,
                num_beams=4,
                length_penalty=2.0,
                early_stopping=True
            )
            summary_text = tokenizer.decode(summary_ids[0], skip_special_tokens=True)

            # 3️⃣ Send both text and summary to template
            result = {
                'filename': uploaded_file.filename,
                'text': text,
                'summary': summary_text
            }

    return render_template('index.html', result=result)

# ---------------- Main ----------------
if __name__ == '__main__':
    app.run(debug=True)



