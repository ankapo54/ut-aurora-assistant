# FIX: evaluated defaults, request timeout, clear error messages, prices shown correctly,
# source document named for each chunk, hotel example instead of a hospital one, own design

import ast
import os
from pathlib import Path

import requests
import streamlit as st


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:7860")

# Seconds to wait: 5 to connect, 110 for the answer (the backend may retry a slow model call)
TIMEOUT = (5, 110)

EXAMPLES = [
    "What is the pet fee at ASH-DEN Union?",
    "Is an Advance Purchase rate refundable?",
    "What happens if a guest does not show up?",
]


# ---------------------------------------------------------
# Helper functions
# ---------------------------------------------------------

def plain_dollars(text):
    """Streamlit shows text between two $ signs as a formula, which garbles prices."""
    return text.replace("$", "\\$")


def split_chunk(chunk):
    """Split a chunk into its text and its metadata (source document, section, ...)."""
    text, _, metadata = chunk.partition("\n\nMetadata:\n")
    try:
        metadata = ast.literal_eval(metadata)
    except (ValueError, SyntaxError):
        metadata = {}
    return text.removeprefix("Content:\n"), metadata if isinstance(metadata, dict) else {}


def chunk_title(metadata):
    """Document and section, for example 'Room and property information, 5. Property-specific matrix'."""
    name = os.path.splitext(os.path.basename(str(metadata.get("source", ""))))[0]
    document = name.removeprefix("aurorastay_").replace("_", " ").capitalize() or "Unknown document"
    section = metadata.get("section")
    return f"{document}, {section}" if section else document


def ask_backend(endpoint, payload):
    """Send the question to the backend. Returns (result, error message); one of them is None."""
    try:
        response = requests.post(f"{BACKEND_URL}{endpoint}", json=payload, timeout=TIMEOUT)
    except requests.exceptions.ConnectionError:
        return None, ("Unable to connect to the RAG API. Please make sure the backend service "
                      "is running, then try again.")
    except requests.exceptions.Timeout:
        return None, "The answer is taking too long. Please try again in a moment."
    except requests.exceptions.RequestException:
        return None, "The request to the RAG API failed. Please try again."

    try:
        body = response.json()
    except ValueError:
        body = {}
    if response.status_code == 200 and "answer" in body:
        return body, None

    # The backend sends a safe message and a reference number for support
    error = body.get("error") if isinstance(body.get("error"), dict) else {}
    message = error.get("message", "Unable to get a response from the RAG API.")
    reference = f", reference: {error['request_id']}" if error.get("request_id") else ""
    return None, f"{message} (status code: {response.status_code}{reference})"


# ---------------------------------------------------------
# Page configuration
# ---------------------------------------------------------

st.set_page_config(
    page_title="Aurora Stays",
    page_icon="🗝️",
    layout="wide"
)

# Colours and fonts are in .streamlit/config.toml, the rest of the design is in style.css
STYLE = (Path(__file__).parent / "style.css").read_text()
SOURCE_NUMBERS = "".join(f'.st-key-source_{i}::before {{ content: "{i}"; }}' for i in range(1, 11))
st.html(f"<style>{STYLE}{SOURCE_NUMBERS}</style>")


# ---------------------------------------------------------
# Sidebar  -  Model parameters
# ---------------------------------------------------------

with st.sidebar:

    st.header("Parameters")
    st.caption("The defaults are the settings the assistant was evaluated with.")

    k = st.slider(
        "k (chunks to retrieve)",
        min_value=1,
        max_value=10,
        value=5,
        help="Number of relevant chunks fetched from the vector store."
    )

    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=0.0,
        step=0.1,
        help="Higher values make the output more creative; lower values make it more focused."
    )

    max_tokens = st.slider(
        "Max tokens",
        min_value=64,
        max_value=2048,
        value=512,
        step=64,
        help="Maximum number of tokens in the generated answer."
    )


# ---------------------------------------------------------
# Main area
# ---------------------------------------------------------

st.html("""
<div class="sign">
  <h1>Aurora Stays</h1>
  <p>Ask a question about Aurora Stays policies.</p>
  <div class="stripes" aria-hidden="true"><i></i><i></i><i></i></div>
</div>
""")
st.caption("For staff use. Please do not enter guests' names, card numbers or other personal details.")


# ---------------------------------------------------------
# Example questions: a click fills in the question box
# ---------------------------------------------------------

def use_example(text):
    st.session_state["query"] = text


for i, (column, example) in enumerate(zip(st.columns(len(EXAMPLES)), EXAMPLES)):
    column.button(example, key=f"example_{i}", on_click=use_example, args=(example,), width="stretch")


# ---------------------------------------------------------
# Question form (Enter also submits)
# ---------------------------------------------------------

with st.form("question_form"):

    # Response type selection (two options only)
    response_type = st.radio(
        "Response mode",
        ["Answer only", "Answer + Relevant Chunks"],
        horizontal=True
    )

    query = st.text_input(
        "Your question",
        key="query",
        max_chars=1000,
        placeholder="e.g., What is the cancellation deadline for a flexible rate?"
    )

    submitted = st.form_submit_button("Submit", type="primary")


# ---------------------------------------------------------
# Submit
# ---------------------------------------------------------

if submitted:

    if not query.strip():
        st.warning("Please enter a question.")

    else:

        # Pick endpoint
        if response_type == "Answer only":
            endpoint = "/v1/answer"
        else:
            endpoint = "/v1/answer_with_relevant_chunks"

        # Build request payload with parameters
        payload = {
            "query": query,
            "k": k,
            "temperature": temperature,
            "max_tokens": max_tokens
        }

        with st.spinner("Thinking…"):
            result, error = ask_backend(endpoint, payload)

        if error:
            st.error(error)

        else:
            with st.container(key="slip"):
                st.subheader("Answer")
                st.write(plain_dollars(result["answer"]))
                st.caption("Confirm property-specific fees and times in the live property profile "
                           "before you promise anything to a guest.")

            # -- Answer + Relevant Chunks: show the evidence -------
            if response_type == "Answer + Relevant Chunks":

                st.subheader("Relevant Chunks")
                for i, chunk in enumerate(result.get("relevant_chunks", []), start=1):
                    text, metadata = split_chunk(chunk)
                    with st.container(key=f"source_{i}"):
                        with st.expander(f"Chunk {i}: {chunk_title(metadata)}"):
                            st.text(text)
                            if metadata:
                                st.caption("Metadata")
                                st.json(metadata, expanded=False)
