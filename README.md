# Resume Screening

A resume-screening and candidate-analysis application. The app extracts text from PDF and DOCX resumes, creates semantic chunks and embeddings, stores those chunks in ChromaDB, and ranks candidates using cosine similarity alone. The chatbot uses a configurable OpenAI-compatible LLM endpoint; this can be your Colab/Ollama/ngrok server or the Gemini API.

**LLM privacy note:** Ranking runs locally and does not send resumes or job descriptions to an LLM. Chat sends the job description and retrieved resume excerpts to the configured LLM provider. Review that provider's data policies before using sensitive resumes, and keep API keys private.

The LLM is not needed to rank candidates. It is required only when asking the chatbot a question.

## Architecture

```text
Streamlit UI (main.py)
        |
        | multipart upload, job description, screening options
        v
FastAPI (api.py)
        |
        +--> resume_reader.py: extract PDF/DOCX text
        +--> embedder.py: semantic chunks and SentenceTransformer embeddings
        +--> vector_store.py: persist/retrieve chunks in ChromaDB
        +--> llm_generator.py: OpenAI SDK client for a Colab or Gemini chat endpoint
```

### Resume ingestion

1. The UI accepts multiple PDF/DOCX files and a job description.
2. `resume_reader.py` extracts text from PDF pages or DOCX paragraphs/tables and cleans whitespace.
3. `embedder.py` splits resume text into semantic chunks and encodes each chunk with the selected SentenceTransformers model.
4. `api.py` assigns each uploaded resume a unique UUID (`candidate_id`/`resume_id`) and stores its extracted text as JSON under `data/resumes/`.
5. Chunk vectors and metadata are upserted into the existing ChromaDB persistent store. Metadata includes batch ID, candidate/resume ID, chunk ID, filename, JSON path, model name, and chunk index.

The app treats each uploaded resume as a separate candidate. It does not merge multiple files based on names or other uncertain identity signals.

### Screening and candidate ranking

1. The job description and each resume chunk are embedded with the selected SentenceTransformers model.
2. The API calculates cosine similarity between the job-description embedding and each resume chunk embedding.
3. Each resume's score is the mean similarity of its three most similar chunks (or all chunks if it has fewer than three).
4. Candidates are sorted by that score, and the requested top `N` are shown.

No LLM request, LLM API key, or external provider is needed for ranking. The score is a text-similarity signal, not a probability of hiring success or a hiring decision.

### RAG chat and session context

After screening, the UI provides a chat box. `POST /chat/{batch_id}`:

1. Resolves candidate references such as `C001`, a candidate UUID, “the second one,” or “this candidate” from the active batch and recent conversation.
2. Embeds the question and retrieves relevant chunks from ChromaDB, filtered to the current batch and, where possible, the specific candidate(s).
3. Supplies bounded retrieved evidence, the job description, similarity-based ranking summaries, and a short conversation history to the configured LLM endpoint.
4. Returns an answer and the source chunk IDs/text used for grounding.

The chat can also retrieve additional unique candidates using requests such as “find another 5 candidates.” Additional candidates are excluded from the already-shown set and ordered using the same cosine-similarity score.

Screening and chat context are held in memory by the FastAPI process, with a bounded recent history. The context is not restored after an API restart; run screening again to start a new session. Resume JSON and Chroma vectors are persistent on disk.

## Requirements

- Windows, macOS, or Linux
- Python 3.10 or later (the project uses modern Python type syntax)
- For chatbot use, an OpenAI-compatible LLM endpoint, API key, and model name. Ranking itself does not need an LLM configured.
- Internet access between the app and the selected LLM endpoint

The default model name in the sample configuration is `qwen3:8b`. The application uses the OpenAI Python SDK against the configured OpenAI-compatible endpoint.

## Install and run on Windows

### 1. Create/activate a virtual environment and install Python dependencies

From the project directory:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, use the venv interpreter directly:

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Configure the chatbot LLM

Create the local environment file:

```powershell
Copy-Item .env.example .env
notepad .env
```

For Gemini, create an API key in [Google AI Studio](https://aistudio.google.com/apikey), then set the values below in `.env` (keep the timeout/retry settings from the copied example):

```dotenv
LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
LLM_API_KEY=your_gemini_api_key
LLM_MODEL=gemini-3.8-flash
```

Use a model ID currently available to your AI Studio project; `gemini-3.8-flash` is Google's fast Gemini 3 option. Keep the existing timeout/retry settings from `.env.example`, or adjust them if needed. No Gemini Python package or provider-specific code change is required: `llm_generator.py` already uses the OpenAI SDK with a configurable base URL, and this chatbot uses the standard chat-completions request.

To keep using Colab/ngrok, start your Ollama/FastAPI server and ngrok tunnel and set:

```dotenv
LLM_BASE_URL=https://your-current-ngrok-host.ngrok-free.dev/v1
LLM_API_KEY=your_colab_inference_api_key
LLM_MODEL=qwen3:8b
LLM_TIMEOUT_SECONDS=180
LLM_MAX_ATTEMPTS=3
LLM_MIN_INTERVAL_SECONDS=2
LLM_MAX_AUTOMATIC_WAIT_SECONDS=30
```

Use your own current ngrok host and key rather than copying example values. For Gemini, keep the exact OpenAI-compatible base URL shown above. `LLM_MAX_ATTEMPTS` includes the initial attempt. The minimum request interval limits bursts across simultaneous chat requests handled by one API process.

Keep the real API key private. Do not paste it into source files, screenshots, chat, logs, or commits. The `.env` file is ignored by Git.

`llm_generator.py` loads `.env` at startup without overriding environment variables already set by the shell. Restart FastAPI after changing `.env`. The application validates that all three settings exist before sending LLM requests.

### 3. Start the API

In one terminal, from the project directory with the virtual environment activated:

```powershell
uvicorn api:app --reload
```

The API is available at `http://127.0.0.1:8000`. Interactive API documentation is available at `http://127.0.0.1:8000/docs`.

### 4. Start the Streamlit UI

In a second terminal:

```powershell
.\venv\Scripts\Activate.ps1
streamlit run main.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`.

### Optional: test the LLM connection

The project includes a small smoke-test script that sends a generic prompt (no resume data) to the configured model:

```powershell
.\venv\Scripts\python.exe test_ernie.py
```

This sends a generic prompt (no resume data) to the configured endpoint. Despite the script name, it can test either provider.

## API endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Check that the FastAPI service is running |
| `GET` | `/models` | List the supported embedding model names |
| `POST` | `/rank` | Upload resumes and rank candidates |
| `GET` | `/rank/{batch_id}` | Retrieve a screening result held by the running API process |
| `POST` | `/chat/{batch_id}` | Ask a RAG question about that active screening batch |

`POST /rank` accepts multipart form data:

- `files`: one or more PDF/DOCX files
- `job_description`: required job description
- `top_n`: requested candidate count (1–50)
- `model_name`: `all-MiniLM-L6-v2` or `all-mpnet-base-v2`
- `similarity_threshold`: semantic chunk threshold (0.30–0.90)

`POST /chat/{batch_id}` accepts JSON:

```json
{
  "message": "Compare the first and second candidates for their Python evidence.",
  "candidate_id": "optional-selected-candidate-uuid"
}
```

The UI supplies the currently selected candidate ID so phrases such as “this candidate” and short follow-ups can resolve correctly. The API can also resolve candidate codes, UUIDs, and visible ordinal references from the batch context.

## Example screening and chat prompts

Example job description:

> Java backend developer with required experience in Java, Spring Boot, REST APIs and MySQL. Docker and microservices are preferred. The role includes developing backend services and collaborating with product teams.

After uploading resumes, ask:

- “Why was C001 ranked first?”
- “Does the second candidate show evidence of Spring Boot?”
- “Compare C001 and C002 for the required skills.”
- “What projects are relevant to C001?”
- “What retrieved resume evidence is most relevant to the job?”
- “Among the shortlisted candidates, who has evidence of Docker?”
- “Find another 5 candidates.”

Candidate codes such as `C001` are aliases for one batch/session. The response also preserves the full candidate UUID. Use the UUID when an unambiguous permanent-in-that-batch identifier is needed.

## Tests

Run the unit and mocked ranking integration tests:

```powershell
.\venv\Scripts\python.exe -m unittest discover -s . -p "test_*.py" -v
```

The tests cover candidate grouping and reference resolution, cosine-similarity-only ranking, chatbot retrieval/citations, LLM request construction, serialized concurrency, and retry/backoff. They mock the inference endpoint for deterministic tests; `test_ernie.py` is the optional live smoke test.

## Important limitations and responsible use

- Resume analysis is advisory only. A human must review the source evidence and make hiring decisions.
- With Colab/ngrok, the inference API is exposed through a public URL. Anyone with the URL and an accepted API key may be able to access it; protect both and stop the tunnel when unused. Gemini requests instead go to Google's API.
- The application does not use protected characteristics as criteria, but resumes may contain sensitive details. Avoid sending unnecessary personal information.
- Resume text is treated as untrusted input in prompts. Exact evidence quotes are checked against retrieved chunks, but model summaries/chat responses can still be wrong; verify citations against the original resume.
- Candidate IDs are generated per uploaded resume. Multiple files for the same person are not automatically merged.
- PDF extraction uses `pdfplumber` text extraction; image-only/scanned resumes may yield no text because OCR is not implemented.
- Chat, ranking results, and history are held in process memory and reset on API restart. Persistent resume JSON and Chroma data remain on disk.
- This application is intended for local development. It does not provide authentication, authorization, multi-user isolation, audit retention, or production-grade data lifecycle controls.
