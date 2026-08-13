# 📝 AI Text Summarizer

An AI-powered **Text Summarization Web Application** built with **FastAPI, Python, PyTorch, and Hugging Face Transformers**.

The application uses a **fine-tuned T5 (Text-to-Text Transfer Transformer) model** to generate concise summaries from longer text or dialogue. It provides a simple web interface where users can enter text and receive an AI-generated summary.

---

## 🚀 Features

* 🤖 **AI-powered text summarization** using a fine-tuned T5 model
* ✂️ Automatic text cleaning and preprocessing
* 🔤 Tokenization using T5 Tokenizer
* 🧠 Beam Search-based text generation
* ⚡ FastAPI REST API for summarization
* 🌐 Simple and responsive HTML interface
* 🔌 REST endpoint for integration with other applications
* 🐍 Python-based backend
* 📦 Model hosted on Hugging Face Hub
* 🖥️ CPU-compatible inference

---

## 🛠️ Tech Stack

### Backend

* **Python**
* **FastAPI**
* **Uvicorn**
* **Pydantic**

### AI / Machine Learning

* **PyTorch**
* **Hugging Face Transformers**
* **T5**
* **SentencePiece**

### Frontend

* **HTML5**
* **CSS3**
* **JavaScript**
* **Jinja2 Templates**

### Model Hosting

* **Hugging Face Hub**

---

## 🏗️ Project Architecture

```text
                    ┌─────────────────────┐
                    │      User Input     │
                    │   Text / Dialogue   │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │    HTML Frontend    │
                    │     JavaScript      │
                    └──────────┬──────────┘
                               │
                               │ POST /summarize/
                               ▼
                    ┌─────────────────────┐
                    │      FastAPI        │
                    │       Backend       │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │  Text Preprocessing │
                    │  Cleaning & Token.  │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │   Fine-Tuned T5     │
                    │   Transformer Model │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ Generated Summary   │
                    └─────────────────────┘
```

---

## 📂 Project Structure

```text
TextSummarizerApp/
│
├── app.py
├── requirements.txt
├── Dockerfile
├── README.md
├── .gitignore
│
├── templates/
│   └── index.html
│
└── saved_summary_model/
    ├── config.json
    ├── generation_config.json
    ├── model.safetensors
    ├── tokenizer_config.json
    └── tokenizer.json
```

> The application loads the trained model from the Hugging Face Hub:
>
> `akashdeshmukh75/text-summarizer-t5`

---

## 🧠 How It Works

The application follows a simple NLP pipeline:

### 1. User Input

The user enters a dialogue or text through the web interface.

### 2. Text Cleaning

The input is cleaned before being passed to the model:

* Removes line breaks
* Removes unnecessary whitespace
* Removes HTML tags
* Converts text to lowercase

### 3. Tokenization

The cleaned text is converted into tokens using the T5 tokenizer.

The input is:

* Padded
* Truncated when necessary
* Converted into PyTorch tensors

### 4. Model Inference

The fine-tuned T5 model generates a summary using beam search.

The current implementation uses:

```python
num_beams=2
```

and generates summaries with a maximum length of:

```python
max_length=150
```

### 5. Decoding

The generated token IDs are converted back into readable text using the tokenizer.

### 6. API Response

The FastAPI endpoint returns the generated summary as JSON.

Example:

```json
{
  "summary": "The meeting discussed the upcoming product launch and delivery plans."
}
```

---

## 🔌 API

### `POST /summarize/`

Generates a summary from the supplied dialogue.

#### Request

```json
{
  "dialogue": "Enter the text or dialogue you want to summarize here."
}
```

#### Response

```json
{
  "summary": "Generated summary of the provided text."
}
```

---

## 🏠 Web Interface

The application also provides a browser-based interface.

Open:

```text
http://127.0.0.1:8000
```

Users can enter their text and receive the generated summary without directly interacting with the API.

---

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/Akash-75-76/Text-Summarizer.git
cd Text-Summarizer
```

### 2. Create a virtual environment

Windows:

```bash
python -m venv venv
```

Activate it:

```bash
venv\Scripts\activate
```

Linux/macOS:

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Running Locally

Start the FastAPI server:

```bash
uvicorn app:app --reload
```

The application will be available at:

```text
http://127.0.0.1:8000
```

FastAPI's interactive API documentation is available at:

```text
http://127.0.0.1:8000/docs
```

---

## 🧪 Testing the API

You can test the API using Postman, Swagger UI, or any HTTP client.

### Endpoint

```text
POST /summarize/
```

### Example request

```json
{
  "dialogue": "The development team discussed the progress of the project. They completed the backend API and are currently working on the frontend. The team plans to complete testing next week."
}
```

### Example response

```json
{
  "summary": "The team discussed project progress, completed the backend API, and is working on the frontend and testing."
}
```

---

## 🤗 Model

The summarization model is hosted on Hugging Face:

**Model:** `akashdeshmukh75/text-summarizer-t5`

The application automatically downloads the model when it starts.

The model is based on the **T5 architecture** and has been fine-tuned for text/dialogue summarization.

---

## 🔒 Environment & Deployment

The application is designed to run as a FastAPI service and can be deployed using container-based platforms.

Example Docker start command:

```bash
uvicorn app:app --host 0.0.0.0 --port 7860
```

For deployment platforms that provide a dynamic `$PORT`, use:

```bash
uvicorn app:app --host 0.0.0.0 --port $PORT
```

---

## 📦 Requirements

Main dependencies include:

```text
fastapi
uvicorn
transformers
sentencepiece
jinja2
numpy
torch
```

---

## 🎯 Project Goals

This project demonstrates the practical implementation of:

* Natural Language Processing
* Transformer-based models
* Transfer learning
* Text preprocessing
* Model inference
* Hugging Face Transformers
* PyTorch
* REST API development
* FastAPI
* Frontend-backend integration
* AI model deployment

---

## 🔮 Future Improvements

Potential improvements include:

* 📄 PDF and DOCX summarization
* 📑 Multiple document upload
* 📊 Summary length controls
* 🌍 Multi-language summarization
* 🎙️ Speech-to-text summarization
* 📥 Download summaries as PDF/TXT
* 🔐 User authentication
* 📈 Summary quality evaluation using ROUGE scores
* ⚡ Faster inference using model quantization
* 🚀 Scalable cloud deployment
* 📱 Mobile-friendly UI

---

## 👨‍💻 Author

**Akash Deshmukh**

Information Technology Engineering Student
Pune, Maharashtra, India

### Connect

* GitHub: [Akash-75-76](https://github.com/Akash-75-76)
* Hugging Face: [akashdeshmukh75](https://huggingface.co/akashdeshmukh75)

---

## ⭐ Support

If you found this project useful, consider giving the repository a ⭐ on GitHub.
