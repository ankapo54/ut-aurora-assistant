
# AuroraStay policy assistant

A question-and-answer assistant for AuroraStay hotel staff. It finds the relevant passages in the hotel's policy documents and answers from those passages only (retrieval-augmented generation). This is a proof of concept.

- `backend/`: Flask API with the FAISS index, hybrid search, reranking and answer generation. Port 7860.
- `frontend/`: Streamlit web page. Port 8501.

## Run it in GitHub Codespaces

1. Add two Codespaces secrets with access to this repository: `OPENAI_API_KEY` and `OPENAI_API_BASE`.
2. Build and start the backend:

   ```bash
   cd backend
   docker build -t aurora-backend .
   docker run --name backend --network host -e OPENAI_API_KEY="$OPENAI_API_KEY" -e OPENAI_API_BASE="$OPENAI_API_BASE" aurora-backend
   ```

3. In a second terminal, build and start the frontend:

   ```bash
   cd frontend
   docker build -t aurora-frontend .
   docker run --name frontend --network host aurora-frontend
   ```

4. In the **Ports** tab, set ports 7860 and 8501 to **Public** and open the address of port 8501.

## API

| Endpoint | Purpose |
|---|---|
| `GET /health` | Is the API ready? |
| `POST /v1/relevant_chunks` | Policy passages for a question |
| `POST /v1/answer` | Answer only |
| `POST /v1/answer_with_relevant_chunks` | Answer and the passages it is based on |

Example: `{"query": "What is the pet fee at ASH-DEN Union?", "k": 5}`

The API has no login. Keep the ports public only while you need them.
