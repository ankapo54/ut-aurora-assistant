# FIX: input checks, JSON errors, evaluated defaults and a health check added; debug mode off.

# Import necessary libraries
import logging
import os
import time
import uuid
from pathlib import Path

import openai
from flask import Flask, g, jsonify, request
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from werkzeug.exceptions import HTTPException

# Import RAG utility functions
from rag_utils import MAX_K, retrieve, rag


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

EMBED_MODEL = "HarishMaths/Hotel-Policy-Embedding"
VECTORSTORE_PATH = str(Path(__file__).resolve().parent / "faiss_index")

# Defaults chosen in the notebook (tuned on development questions, then frozen)
DEFAULT_K = 5
DEFAULT_MODEL = "gpt-4.1"

# Limits. The API is public while it is deployed, so every request is bounded.
ALLOWED_MODELS = ("gpt-4.1", "gpt-4.1-mini", "gpt-4o", "gpt-4o-mini")
MAX_QUERY_CHARS = 1000
MAX_ANSWER_TOKENS = 2048

# "docker run -e OPENAI_API_BASE=..." passes an empty string when the secret is not set.
# Removing it lets the OpenAI client use its default address.
if not os.getenv("OPENAI_API_BASE", "").strip():
    os.environ.pop("OPENAI_API_BASE", None)

# The app's own log only, so that library messages do not hide it
log = logging.getLogger("aurora-api")
log.setLevel(logging.INFO)
log.propagate = False
if not log.handlers:
    log.addHandler(logging.StreamHandler())
    log.handlers[0].setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))


# ---------------------------------------------------------
# Initialize the Flask application
# ---------------------------------------------------------

rag_api = Flask("Aurora Stay API")
rag_api.config["MAX_CONTENT_LENGTH"] = 16 * 1024      # reject request bodies over 16 KB


# ---------------------------------------------------------
# Load the embedding model
# ---------------------------------------------------------

embeddings = HuggingFaceEmbeddings(
    model_name=EMBED_MODEL,
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)


# ---------------------------------------------------------
# Load the saved FAISS vector store
# ---------------------------------------------------------

# Loading runs pickle, which is safe only for files we created ourselves (as here)
vectorstore = FAISS.load_local(
    VECTORSTORE_PATH,
    embeddings,
    allow_dangerous_deserialization=True
)

# Warm up: build the keyword index and load the reranker now, not during the first request
retrieve("warm-up", k=1, vectorstore=vectorstore)

print(f"Vectors stored: {vectorstore.index.ntotal}", flush=True)


# ---------------------------------------------------------
# Input validation
# ---------------------------------------------------------

class InvalidRequest(ValueError):
    """The request is not valid. The message is written for the caller."""


def read_number(data, name, default, low, high, whole=False):
    """Read an optional number from the request and check its type and range."""
    value = data.get(name, default)
    allowed = int if whole else (int, float)
    if isinstance(value, bool) or not isinstance(value, allowed) or not low <= value <= high:
        kind = "a whole number" if whole else "a number"
        raise InvalidRequest(f"'{name}' must be {kind} between {low} and {high}.")
    return value


def read_request():
    """Read and check the fields every endpoint needs: the question and k."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise InvalidRequest("Send a JSON object, for example {\"query\": \"What is the pet fee?\"}.")
    query = data.get("query")
    if not isinstance(query, str) or not query.strip():
        raise InvalidRequest("'query' is required and must be a non-empty text.")
    if len(query) > MAX_QUERY_CHARS:
        raise InvalidRequest(f"'query' is too long (maximum {MAX_QUERY_CHARS} characters).")
    return data, query.strip(), read_number(data, "k", DEFAULT_K, 1, MAX_K, whole=True)


def answer_question():
    """Validate the request and run the RAG pipeline. Shared by both answer endpoints."""
    data, query, k = read_request()
    model_name = data.get("model_name", DEFAULT_MODEL)
    if model_name not in ALLOWED_MODELS:
        raise InvalidRequest(f"'model_name' must be one of: {', '.join(ALLOWED_MODELS)}.")
    settings = {
        "k": k,
        "model_name": model_name,
        "temperature": read_number(data, "temperature", 0.0, 0, 2),
        "top_p": read_number(data, "top_p", 1.0, 0, 1),
        "max_tokens": read_number(data, "max_tokens", 512, 1, MAX_ANSWER_TOKENS, whole=True),
    }
    if not os.getenv("OPENAI_API_KEY", "").strip():
        log.error("OPENAI_API_KEY is not set")
        return None, error_response(503, "not_configured", "The assistant is not configured yet. Please contact support.")

    # Run the complete RAG pipeline
    answer_text, chunks = rag(query=query, vectorstore=vectorstore, **settings)
    if not (answer_text or "").strip():
        return None, error_response(502, "empty_answer", "The language model returned no answer. Please try again.")
    return {"query": query, **settings, "relevant_chunks": chunks, "answer": answer_text}, None


# ---------------------------------------------------------
# Error handling: every error is JSON with a code and a safe message
# ---------------------------------------------------------

def error_response(status, code, message):
    g.error_code = code
    response = jsonify({"error": {"code": code, "message": message, "request_id": g.get("request_id")}})
    response.status_code = status
    return response


@rag_api.errorhandler(InvalidRequest)
def handle_invalid_request(error):
    return error_response(400, "invalid_request", str(error))


@rag_api.errorhandler(HTTPException)
def handle_http_error(error):
    """Unknown address (404), wrong method (405), body too large (413)."""
    return error_response(error.code, error.name.lower().replace(" ", "_"), error.description)


@rag_api.errorhandler(openai.OpenAIError)
def handle_openai_error(error):
    """Turn OpenAI errors into clear answers. Only the error's type and status are logged,
    because its text can contain part of the API key."""
    log.error("request=%s openai_error=%s status=%s", g.get("request_id"),
              type(error).__name__, getattr(error, "status_code", None))
    if isinstance(error, (openai.AuthenticationError, openai.PermissionDeniedError)):
        return error_response(401, "llm_auth_failed", "The assistant's language-model credentials were rejected. Please contact support.")
    if isinstance(error, openai.RateLimitError):
        # 429 has two meanings: 'too many requests' (wait) and 'no credits left' (waiting does not help)
        details = f"{getattr(error, 'code', '')} {error}".lower()
        if any(word in details for word in ("quota", "credits", "billing")):
            return error_response(503, "llm_no_credits", "The assistant is temporarily unavailable. Please contact support.")
        response = error_response(429, "llm_rate_limited", "The assistant is busy. Please try again in a moment.")
        response.headers["Retry-After"] = "20"
        return response
    if isinstance(error, openai.APITimeoutError):
        return error_response(504, "llm_timeout", "The language model took too long to answer. Please try again.")
    if isinstance(error, (openai.APIConnectionError, openai.InternalServerError)):
        return error_response(503, "llm_unavailable", "The language model is not reachable right now. Please try again shortly.")
    return error_response(502, "llm_error", "The language model could not process this request.")


@rag_api.errorhandler(Exception)
def handle_unexpected_error(error):
    """Anything else: details go to the log, the caller gets a reference number only."""
    log.exception("request=%s unexpected error", g.get("request_id"))
    return error_response(500, "internal_error", "Something went wrong on our side. Please try again or contact support.")


# ---------------------------------------------------------
# Request log: status and time taken. The question is never logged (it may contain guest data).
# ---------------------------------------------------------

@rag_api.before_request
def start_request():
    g.request_id = uuid.uuid4().hex[:12]
    g.started = time.perf_counter()


@rag_api.after_request
def finish_request(response):
    response.headers["X-Request-ID"] = g.request_id
    if request.path != "/health":
        log.info("request=%s %s %s status=%s error=%s seconds=%.2f", g.request_id, request.method,
                 request.path, response.status_code, g.get("error_code", "-"), time.perf_counter() - g.started)
    return response


# ---------------------------------------------------------
# Default route and health check
# ---------------------------------------------------------

@rag_api.get("/")
def home():
    """
    Handles GET requests to the root URL.
    """
    return "Welcome to the Aurora Stay RAG API!"


@rag_api.get("/health")
def health():
    """
    Handles GET requests to /health. Used by Docker and the frontend to check that the API
    is ready. It does not call the language model, so it costs nothing.
    """
    return jsonify({"status": "ok", "vectors": vectorstore.index.ntotal,
                    "llm_key_configured": bool(os.getenv("OPENAI_API_KEY", "").strip())})


# ---------------------------------------------------------
# Relevant chunks endpoint
# ---------------------------------------------------------

@rag_api.post("/v1/relevant_chunks")
def relevant_chunks():
    """
    Handles POST requests to /v1/relevant_chunks.

    Example request:
    {
        "query": "What is the cancellation policy?",
        "k": 3
    }

    Returns the top-k relevant chunks retrieved from
    the vector store.
    """
    _, query, k = read_request()

    # Retrieve relevant chunks
    chunks = retrieve(
        query=query,
        k=k,
        vectorstore=vectorstore
    )

    # Return the retrieved chunks
    return jsonify({
        "query": query,
        "k": k,
        "relevant_chunks": chunks
    })


# ---------------------------------------------------------
# Answer with relevant chunks endpoint
# ---------------------------------------------------------

@rag_api.post("/v1/answer_with_relevant_chunks")
def answer_with_relevant_chunks():
    """
    Handles POST requests to /v1/answer_with_relevant_chunks.

    Example request (only "query" is required):
    {
        "query": "What is the cancellation policy?",
        "k": 5,
        "model_name": "gpt-4.1",
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": 512
    }

    Returns the generated answer, the relevant chunks used
    to generate it, and the parameters used.
    """
    result, error = answer_question()
    return error if error is not None else jsonify(result)


# ---------------------------------------------------------
# Answer endpoint
# ---------------------------------------------------------

@rag_api.post("/v1/answer")
def answer():
    """
    Handles POST requests to /v1/answer.

    Takes the same request as /v1/answer_with_relevant_chunks
    and returns only the generated answer.
    """
    result, error = answer_question()
    return error if error is not None else jsonify({"answer": result["answer"]})


# ---------------------------------------------------------
# Run the Flask application (local use only; the container runs Gunicorn)
# ---------------------------------------------------------

if __name__ == "__main__":
    rag_api.run(host="127.0.0.1", port=7860, debug=False)
