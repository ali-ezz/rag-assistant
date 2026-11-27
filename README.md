# Course RAG Assistant

A retrieval-augmented question-answering app that answers questions about 12 AI course lab documents and lists the sections it used.

[![tests](https://github.com/ali-ezz/course-rag-assistant/actions/workflows/tests.yml/badge.svg)](https://github.com/ali-ezz/course-rag-assistant/actions/workflows/tests.yml)
[![pipeline](https://github.com/ali-ezz/course-rag-assistant/actions/workflows/pipeline.yml/badge.svg)](https://github.com/ali-ezz/course-rag-assistant/actions/workflows/pipeline.yml)

![Chat page showing a question about Non-Max Suppression and the generated answer, followed by a collapsed list of four sources](docs/images/question-answer.png)

![The same answer with the source list open, showing four sections from the object detection lab with their chunk numbers](docs/images/answer-sources.png)

Both pictures come from the [recorded demo video](demo/demo-video.mp4) (silent, about 33 seconds). The app runs on your own machine; there is no hosted version.

## What it does

You ask a question in a Streamlit chat page. A FastAPI backend finds the four most similar chunks of course text in ChromaDB, sends them with the question to a small local model through Ollama, and returns the answer together with the list of retrieved sections.

This was my final project for the ITI Applied AI summer training. The app calls itself "AI-ITI Study Assistant".

## Features

- 12 course documents: OOP, advanced Python, computer vision, deep vision, object detection, YOLO, transfer learning, NLP preprocessing, sentiment/POS/NER, topic modeling, Arabic NLP and transformers
- Section-aware chunking: split on Markdown headings, then 320-word windows with 60-word overlap (264 chunks)
- Multilingual embeddings (`paraphrase-multilingual-MiniLM-L12-v2`) stored in ChromaDB with cosine distance
- Answers from `qwen2.5:1.5b` at temperature 0.1, with a prompt that tells the model to use only the retrieved text and to say so when it is not enough
- A source list (document, section, chunk number) with every answer
- `GET /health` and `POST /query` API with input validation
- Evaluation notebook with 12 test questions

## How it works

```mermaid
flowchart LR
    subgraph Indexing
        D[12 Markdown documents] --> C[Section-aware chunks] --> E[Embeddings] --> V[(ChromaDB)]
    end
    subgraph Answering
        Q[Question in Streamlit] --> A[FastAPI /query]
        A -->|top 4 similar chunks| P[Prompt with numbered sources]
        P --> O[Ollama qwen2.5:1.5b]
        O --> R[Answer and source list]
    end
    V --> A
```

If the model's answer contains no `[Source N]` marker, the backend adds a line `Retrieved evidence: [Source 1], ...` that names all retrieved chunks. That line shows what was retrieved, not which source supports which sentence.

## Run with Docker Compose

You need Docker with Compose, and an internet connection for the first build (Python packages, the embedding model and the language model are downloaded).

```bash
git clone https://github.com/ali-ezz/course-rag-assistant.git
cd course-rag-assistant
docker compose up --build -d
docker compose exec ollama ollama pull qwen2.5:1.5b
```

The vector index is built while the backend image is built. Then open:

- Chat page: http://localhost:8501
- API documentation: http://localhost:8000/docs
- Health check: http://localhost:8000/health (`degraded` until the model has been pulled)

Compose publishes ports 8501, 8000 and 11434, so stop any local Ollama first. Stop the app with `docker compose down`.

## Run without Docker

You need Python 3.12 and [Ollama](https://ollama.com).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env
python scripts/build_vector_store.py --reset
ollama pull qwen2.5:1.5b
```

With Ollama running, start the API and the chat page in two terminals:

```bash
make run-api
```

```bash
make run-ui
```

The repository also has a dev container for GitHub Codespaces; inside it, run `bash scripts/start_cloud.sh`.

## API

```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "How does Non-Max Suppression remove duplicate detections?"}'
```

The response has an `answer` string and a `sources` list. A missing or blank question, or one outside 3 to 1000 characters, returns `422`; an unavailable vector store or model returns `503`. Settings such as the model, the number of retrieved chunks and the Ollama address are in [`.env.example`](.env.example).

## Results

Sources: [`data/evaluation/questions.json`](data/evaluation/questions.json) (12 questions, one per document, each with the expected document) and [`data/evaluation/results.csv`](data/evaluation/results.csv) (written by the [evaluation notebook](notebooks/rag_pipeline.ipynb)).

| Measure | Result |
|---|---|
| Expected document ranked first (top-1) | 9 of 12 |
| Expected document among the four retrieved chunks (top-4) | 12 of 12 |
| Answer text contains `[Source` | 12 of 12 (see below) |

The three top-1 misses are the questions on Python generators, Canny edge detection and ResNet residual connections. In each case the expected document is still among the four chunks.

**The citation check says very little.** It only tests whether the string `[Source` appears in the answer. Because the backend adds that string when the model leaves it out, the check passes by construction. In the recorded results, every answer relies on this added line. The check does not show that any claim is supported by a source.

## Continuous integration

| Workflow | Runs | Does |
|---|---|---|
| [`tests`](.github/workflows/tests.yml) | every push and pull request | 3 API tests with fake retrieval and generation services (no model needed) |
| [`pipeline`](.github/workflows/pipeline.yml) | manual, or pushes to `main` that change the documents, notebook, scripts, backend or the workflow | builds the index, installs Ollama, runs the notebook, uploads the results and the index, and commits changed results |

## What was checked, and what is not verified

- Checked by CI: the API tests, the index build and a full notebook run with the real model.
- The retrieval numbers above were counted from the committed results file.
- The backend Docker image was built locally, including the index step (264 chunks).
- Not verified: whether the generated answers are factually correct or supported by their sources (no grading was done), a full run of the Docker Compose stack, and the Codespaces setup.

## Limitations

- The test set is small (12 questions) and each question names one expected document.
- The model is small and answers are capped at 220 tokens, so some answers are cut off.
- Citations are not checked sentence by sentence.
- Each question is answered on its own; earlier chat messages are not sent to the model.
- Rebuilding the documents with `scripts/prepare_corpus.py` needs the original lab notebooks, which are not in the repository.

## Project structure

```
backend/        FastAPI app, tests, Dockerfile
frontend/       Streamlit chat page, Dockerfile
data/
  source_documents/   12 course documents in Markdown
  evaluation/         test questions and results
notebooks/      pipeline and evaluation notebook
scripts/        corpus preparation, index build, Codespaces setup
demo/           demo video and course presentation slides
docs/images/    pictures used in this README
docker-compose.yml
```

## Credits and data

Individual project by Ali Alyan. The documents in `data/source_documents/` were prepared from the course lab notebooks; the course material belongs to its authors.

## License

[MIT](LICENSE)
