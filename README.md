# PDF RAG Chatbot (simple Python project)

This project follows the six-part design:

1. **Frontend** — Streamlit upload screen, chat screen and chat history.
2. **Backend API** — FastAPI endpoints: `POST /upload`, `POST /ask`, `GET /history`.
3. **PDF extraction** — PyMuPDF extracts text page by page and stores page numbers.
4. **Chunking** — Splits text into 800-character chunks with 150-character overlap.
   Each chunk retains its PDF file name and page number.
5. **Embeddings + vector store** — Sentence Transformers converts chunks to vectors;
   FAISS retrieves the five most similar chunks.
6. **LLM answering** — Groq (default) or Ollama answers only from retrieved text and
   is instructed to cite the file and page. If the answer is absent, it should say
   `Not found in the uploaded PDFs.`

## 1. Install Python

Use Python 3.10 or newer.

## 2. Install dependencies

Open a terminal in this folder and run:

```bash
python -m venv .venv
```

Activate it:

**Windows**
```bash
.venv\Scripts\activate
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install packages:

```bash
pip install -r requirements.txt
```

## 3. Configure the language model

### Option A — Groq (default)

Set your Groq API key before starting the backend.

**Windows PowerShell**
```powershell
$env:GROQ_API_KEY="your_groq_api_key"
```

**macOS / Linux**
```bash
export GROQ_API_KEY="your_groq_api_key"
```

The default model is `llama-3.3-70b-versatile`. You can change it with `GROQ_MODEL`.

### Option B — Ollama (local model)

Install and start Ollama, then download a model, for example:

```bash
ollama pull llama3.2
```

Set the provider:

**Windows PowerShell**
```powershell
$env:LLM_PROVIDER="ollama"
```

**macOS / Linux**
```bash
export LLM_PROVIDER=ollama
```

The default Ollama model is `llama3.2`. Change it with `OLLAMA_MODEL` if needed.
No Groq API key is needed when using Ollama.

## 4. Start the backend

In terminal window 1:

```bash
uvicorn backend:app --reload
```

The API runs at `http://localhost:8000`. Interactive API documentation is at
`http://localhost:8000/docs`.

## 5. Start the frontend

In terminal window 2, from the same project folder:

```bash
streamlit run frontend.py
```

Streamlit opens the chatbot in your browser.

## 6. Use your two test PDFs

In the sidebar, upload:

- `Kuroshio_Test_Maintenance_Log_2026.pdf`
- `Kuroshio_Test_Energy_Report_Q3_2026.pdf`

Then ask questions such as:

- What caused Chiller 2 to run overnight?
- How much energy did the building consume in Q3 2026?
- Which system used the most energy?
- What was the peak demand and when was it recorded?
- Why was the server room meter replaced?
- What annual saving is estimated from the HVAC night setback?

## Notes and limitations

- The two supplied test PDFs are selectable-text PDFs. For scanned/image-only PDFs,
  add OCR (for example Tesseract) to the extraction stage.
- This starter project keeps chunks and chat history in server memory. Restarting
  the backend clears them. It is intended for local testing, not production.
- The embedding model is downloaded the first time it runs.
- The LLM receives only the retrieved top chunks, not the entire PDF. Retrieval can
  miss relevant text; for important use, evaluate retrieval quality and add tests.
- Never expose your API key in frontend code or commit it to a public repository.
