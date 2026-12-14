# Enterprise AI RAG Chatbot

I  have build **production-quality code at small scale**, not a prototype.

---

## The problem

A FastAPI backend that exposes a chatbot over WebSocket. The chatbot answers questions about company policy documents using Retrieval-Augmented Generation (RAG) and enforces role-based access control (RBAC) so users only see documents they are authorised to access.

---

## Requirements

### 1. Document ingestion

- Source documents are under `./docs/` organised by department:
  - `./docs/hr/` — HR policies (some accessible to all employees, some only to managers)
  - `./docs/finance/` — Finance policies
  - `./docs/exec/` — Executive-only documents (one of these is a scanned/image-based PDF)
- The ingestion script (`ingest.py`) performs the following steps
  - Extracts text from each PDF (both text-based and scanned PDFs)
  - Chunks the text with a justified strategy
  - Generates embeddings — A local model via `sentence-transformers` (e.g.`BAAI/bge-small-en-v1.5`)
  - Stores chunks + metadata in a vector database Chroma 

**Access level mapping:**

| File | department | access_level |
|------|-----------|-------------|
| `hr/leave_policy.pdf` | hr | 1 |
| `hr/code_of_conduct.pdf` | hr | 1 |
| `hr/performance_review.pdf` | hr | 2 |
| `finance/expense_policy.pdf` | finance | 1 |
| `finance/travel_reimbursement.pdf` | finance | 1 |
| `exec/compensation_committee.pdf` | exec | 3 |
| `exec/strategic_plan.pdf` | exec | 3 |

### 2. WebSocket chat endpoint

Expose `/ws/chat` with the following protocol:

**Client sends first:**
```json
{"type": "auth", "token": "<jwt>"}
```

**Server responds:**
```json
{"type": "auth_success", "user_id": "...", "department": "...", "level": ...}
```
or
```json
{"type": "auth_failed", "message": "..."}
```

**Client then sends messages:**
```json
{"type": "message", "text": "How many leave days do I get?"}
```

**Server streams back:**
```json
{"type": "stream", "text": "You are entitled to "}
{"type": "stream", "text": "22 working days..."}
{"type": "done"}
```

### 3. RBAC at retrieval time

When the user sends a message, retrieve relevant chunks **filtered at the vector DB query layer** using:

```
department == user.department  AND  access_level <= user.level
```

Exception: any user can access `hr` content regardless of their primary department. 

### 4. Test users

Includes mint_tokens.py to generate signed test JWTs for three sample roles

```json
{
  "sub": "emp-001",
  "email": "emp@test.com",
  "department": "hr",
  "level": 1,
  "iat": ...,
  "exp": ...
}
```

Three users are pre-defined:

| user_id | department | level |
|---------|-----------|-------|
| emp-001 | hr | 1 |
| mgr-002 | hr | 2 |
| exec-003 | exec | 3 |

### 5. Parallel tool call

Give the LLM one tool: `get_employee_context(user_id)`.

Internally, this tool will fetch three pieces of mock data **in parallel** (not sequentially):

- profile (mock: `asyncio.sleep(1)` then return `{"name": "Jane Doe", "grade": "Senior"}`)
- manager info (mock: `asyncio.sleep(1)` then return `{"manager": "John Smith"}`)
- team info (mock: `asyncio.sleep(1)` then return `{"team_size": 8, "team_name": "Platform"}`)

The LLM will be able to invoke this tool when the user asks something personal like "how much leave do I have given my grade" or "who is my manager".

### 6. LLM and embeddings

**LLMs:**
**OpenRouter**

**Embeddings (free, local):**
- `sentence-transformers/`BAAI/bge-small-en-v1.5` via the `sentence-transformers` Python package.

### 7. Error handling
1
- Invalid / expired / missing JWT → send `auth_failed` and close the connection
- LLM or tool failure → send a user-facing error, keep the connection open

---

## How to test your server

Includes `test_client.html`.To use it:

1. Copy `.env.example` to `.env` and set `JWT_SECRET` to any string you like.
2. Generate tokens: `python3 mint_tokens.py` — this prints three JWTs (one per test user). Copy one.
3. Start your server (e.g. `uvicorn app.main:app --reload`).
4. Open `test_client.html` in a browser — no build step required, just double-click the file.
5. Paste the JWT, confirm the WebSocket URL (default `ws://localhost:8000/ws/chat`), and click **Connect**.
6. Type a message and press Enter. Streamed tokens should appear progressively, not in one big chunk.

