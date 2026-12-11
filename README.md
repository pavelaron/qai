# qai

A small demo that asks a local Ollama model to generate a knowledge base for a question, ranks those passages with sentence embeddings and a quantum SWAP test, then asks the same model to answer using only the top matches.

[<img src="./static/images/screenshot_main.png" alt="qai chat window" width="700"/>](./static/images/screenshot_main.png)

## Requirements

- Python 3.11 or newer (the project was set up with Python 3.12)
- [Ollama](https://ollama.com) with the `llama3.2` model, and the Ollama server running on `localhost:11434`

Pull the model before the first run:

```bash
ollama pull llama3.2
```

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The first run also downloads the `all-MiniLM-L6-v2` sentence-transformers model. Use the project virtual environment (`python3.12`), not the system `python3`.

## Run

With the virtual environment activated and Ollama running, pass the question as an argument:

```bash
python main.py "What is quantum entanglement?"
```

Or, without activating the environment:

```bash
./main "What is quantum entanglement?"
```

If you omit the question, the script prompts for one:

```bash
python main.py
Question: What is quantum entanglement?
```

An empty question is rejected with an error. Generate a different number of on-topic passages with `--docs` (default: 8):

```bash
python main.py --docs 6 "How do quantum gates create superposition?"
```

The script prints the generated knowledge base, a ranked list of passages (quantum similarity scores), and the local LLM answer.

By default the SWAP test runs on the local Aer simulator. To run it on real IBM Quantum hardware instead, see [IBM Quantum hardware](#ibm-quantum-hardware-optional).

## Chat UI

A small local web UI that chats with the same Ollama model and runs the SWAP-test ranking pipeline on each new question.

With Ollama running:

```bash
./chat_server
```

Then open http://127.0.0.1:8765. On each new question the server generates a small knowledge base, ranks the passages with the SWAP test (Aer by default, or IBM if you passed `--ibm`), and streams an answer that can only use the top-ranked context. The UI shows a short status line while that is happening, then the backend, job id (when using IBM), and top passages.

To save the free IBM Open Plan minutes, ranking runs only on the first user message in a conversation. Follow-ups reuse that ranking and do not submit a new IBM job. Start a new chat to rank a different question, or pass `--rank-every` to re-rank on every message. `--docs` and `--shots` work the same as in `main.py`.

```bash
./chat_server
./chat_server --ibm
./chat_server --ibm --ibm-backend ibm_brisbane --shots 256 --docs 6
./chat_server --ibm --rank-every
```

Replies stream from the model as tokens arrive, and conversations are kept in this browser as tabs (including local storage). Click New chat to open another conversation, and close a tab after confirming. The last remaining tab cannot be closed. Press Ctrl+C in the terminal to stop the server. IBM queue waits can be long; the chat window shows a status update rather than hanging silently. If ranking fails, the server falls back to a direct chat answer and shows a warning.

## IBM Quantum hardware (optional)

The SWAP test uses a local `AerSimulator` unless you pass `--ibm`. With `--ibm`, the document circuits are transpiled (`optimization_level` 3) and submitted as one batched IBM Sampler job, which is kinder to the free Open Plan's monthly runtime. If you do not name a backend, the program picks the least-busy operational QPU with at least 9 qubits. The default shot count is 2048 on the simulator and 512 on IBM; override it with `--shots`. Queue waits can be long.

Get a free API key from the [IBM Quantum Platform](https://quantum.cloud.ibm.com/). Copy the example env file and put the key in `.env` at the project root. `./main` and `./chat_server` load that file on startup. `.env` is gitignored; do not commit it.

```bash
cp .env.example .env
```

```
QISKIT_IBM_TOKEN=your-api-key
QISKIT_IBM_INSTANCE=your-crn            # optional, your instance CRN
QISKIT_IBM_CHANNEL=ibm_quantum_platform # optional
```

`QISKIT_IBM_TOKEN` is required for `--ibm`. Instance and channel are optional. A previously saved IBM account still works if `.env` has no token. The program does not write credentials to disk.

```bash
./main --ibm "What is quantum entanglement?"
./main --ibm --ibm-backend ibm_brisbane --shots 256 "What is quantum entanglement?"
./chat_server --ibm
```

When the chat server submits a real IBM job, the terminal looks like this:

```
SWAP test: backend=ibm_brisbane shots=512
Transpiling 10 SWAP-test circuit(s) for ibm_brisbane...
IBM job id: <job-id>
Waiting for the job to finish. Queue waits can be long on the free Open Plan.
SWAP test complete: job_id=<job-id> circuits=10 top=0.979, 0.812, 0.104, 0.000
```

Follow-ups log `reusing ranking from the first question` and `no new IBM job`.

## Quantum Inspire hardware (optional)

`--qi` runs the same batched SWAP tests on [Quantum Inspire](https://www.quantum-inspire.com/) (QuTech, Delft) instead of the simulator. `--ibm` and `--qi` cannot be combined. The default is 512 shots, and `--shots` overrides it.

Quantum Inspire has no static API key. Its SDK reads the login saved by the `qi` command line tool in `~/.quantuminspire/config.json`. `QISKIT_QI_TOKEN` is not read; a token in `.env` would have no effect. The only Quantum Inspire setting in `.env` is the optional `QISKIT_QI_BACKEND`. `QISKIT_IBM_*` is ignored with `--qi`.

### Separate environment

`qiskit-quantuminspire` requires `qiskit<2.4`, which conflicts with the pinned `qiskit==2.6.2` in the main `.venv`. `--qi` therefore runs from a second environment, `.venv-qi` (qiskit 2.3.1), which also contains `quantuminspire` for the `qi` command. Create it once from the project root:

```bash
python3.12 -m venv .venv-qi && grep -v -E '^(qiskit==|qiskit-ibm-runtime)' requirements.txt | .venv-qi/bin/pip install -r /dev/stdin 'qiskit-quantuminspire==0.18.6' quantuminspire qiskit-ibm-runtime==0.51.0
```

`.venv-qi/` is gitignored. The main `.venv` is unchanged and is still used for the simulator and `--ibm`.

### Running

Just use the launch scripts; with `--qi` they switch to `.venv-qi` automatically:

```bash
./main --qi "What is quantum entanglement?"
./main --qi --qi-backend Tuna-17 --shots 256 "What is quantum entanglement?"
./main --qi --qi-backend "QX emulator" "What is quantum entanglement?"   # no hardware queue
./chat_server --qi
```

If you are not logged in to Quantum Inspire, the script starts `qi login` for you: a browser page opens, you approve the sign-in (confirming the code shown in the terminal), and the run continues. If the login fails or is cancelled, the script stops with a message and runs nothing. You can also log in by hand with `.venv-qi/bin/qi login`. The login check is skipped for `--help` and when `--ibm` and `--qi` are combined, so the program can print its own help or error. If `.venv-qi` is missing, the script prints the command above.

The login check (`lib/qi_login_check.py`) reads the saved login without creating it. If the access token is still valid it continues; if it has expired it lets the SDK refresh it with the saved refresh token. Only when there is no login, or the refresh is rejected, does it start `qi login`. If the refresh fails for another reason, such as no network, it stops instead of starting a login.

Quantum Inspire accepts at most 5 circuits per batch job (and at most 5 batch jobs queued at once), so the circuits are split into chunks of that size. The chunks are submitted before waiting, and the results are merged back in the original order. The limits are read from the backend; if they are not available, chunks of 5 are used and halved if the backend rejects them. The terminal prints progress such as `Submitting job 1/2 (5 circuits)...`. An optional `HF_TOKEN` in `.env` is used for Hugging Face downloads; without it, the harmless unauthenticated-request warning is hidden.

Without `--qi-backend` or `QISKIT_QI_BACKEND`, the program picks a Tuna chip with at least 9 qubits, preferring an idle one and the smallest first (Tuna-9, then Tuna-17). Emulators are never picked automatically, even though QI marks the Ry emulator as hardware; name one explicitly with `--qi-backend`. The SWAP test uses 9 qubits (1 ancilla + 4 + 4), so Tuna-5 is too small.

## Configuration

These values are set in `main.py`, except for the question, `--docs`, `--rank-every`, and the optional IBM and Quantum Inspire flags:

- Ollama endpoint: `http://localhost:11434/api/generate`
- Model: `llama3.2`
- Ollama timeout: 120 seconds
- Embedding model: `all-MiniLM-L6-v2`
- Default passage count: 8 on-topic passages, plus 2 fixed off-topic contrast passages (pasta and photosynthesis) so the ranking has clear negatives
- SWAP-test shots: 2048 on the simulator, 512 on IBM and on Quantum Inspire, overridable with `--shots`

Optional IBM credentials come from `.env` in the project root (`QISKIT_IBM_TOKEN`, and optionally `QISKIT_IBM_INSTANCE` and `QISKIT_IBM_CHANNEL`). See `.env.example`. A previously saved IBM account is used when `.env` has no token.

## How it works

• Classical feature compression: Because quantum simulators handle only a few qubits efficiently, you first compress text into tiny 2D or 4D numerical vectors (for example, using TF-IDF or a small embedding model reduced via PCA).
• Quantum state encoding: Each normalized vector is mapped onto qubit rotation angles (such as $`R_y(\theta)`$ gates) so the quantum state represents the direction of the text vector.
• SWAP test circuit: A circuit uses an ancillary qubit, a Hadamard gate, and a controlled-SWAP (Fredkin) gate to compare the query state against a document state.
• Similarity measurement: Measuring the ancillary qubit gives a probability

```math
P(0) = \frac{1}{2} + \frac{1}{2}\left\vert\langle \psi_{\text{query}} \vert \psi_{\text{doc}} \rangle\right\vert^2
```

Higher probability of measuring 0 means the two texts are more similar.

## Connecting It to an LLM

• Retrieve: The script asks Ollama for short factual passages about the question, then runs the quantum similarity loop and picks the top-scoring document strings.
• Generate: Pass those winning text strings into a standard LLM prompt (via Ollama) as context so the model can answer your question.

## How the End-to-End Flow Works

• Knowledge base: Ollama generates on-topic passages as JSON; two fixed off-topic contrast passages are appended.
• Quantum ranking: The Qiskit circuit evaluates the inner product between your query vector and each document vector, returning similarity scores between 0 and 1. On IBM hardware, all document circuits are batched into a single Sampler job.
• Context injection: Python formats the highest-scoring text chunks (the top four, or fewer if the knowledge base is smaller) into a strict system prompt so the local model relies on your retrieved facts rather than guessing.
• Local inference: The requests.post call sends that prompt to Ollama's local REST endpoint on port 11434, and your local GPU or CPU generates the final answer offline.

## Key Pipeline Details

• PCA compression: Since all-MiniLM-L6-v2 outputs 384 numbers, PCA keeps up to 4 semantic axes (and never more components than there are passages) so the circuit needs at most 9 total qubits (1 ancilla + 4 query + 4 document). If only one passage is available, PCA is skipped and the embedding is truncated instead.
• Multi-qubit SWAP test: Applying cswap across each pair of query and document qubits computes the combined inner product across all 4 dimensions at once.
• Scaling note: You can increase n_qubits to 6 or 8 for better semantic accuracy while still running fast on AerSimulator.

## Troubleshooting

**Ollama is not running.** The script posts to `http://localhost:11434/api/generate` and expects Ollama to be listening there. If the server is down, it prints a one-line message asking you to start Ollama rather than a traceback. Start the server, confirm `llama3.2` is pulled (`ollama pull llama3.2`), and run the script again.

**Knowledge base parsing failed.** The script asks Ollama for strict JSON and retries once if the reply cannot be parsed. If it still fails, it exits with a short message; run the question again. In the chat UI, ranking failure falls back to a direct chat answer and shows a warning.

**IBM Quantum credentials are missing.** `--ibm` needs a free API key from https://quantum.cloud.ibm.com/. Copy `.env.example` to `.env`, set `QISKIT_IBM_TOKEN` (and optionally `QISKIT_IBM_INSTANCE`), then rerun. A saved IBM account also works. The program will not write a token file for you.
