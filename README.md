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
.venv/bin/python main.py "What is quantum entanglement?"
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

## Chat UI

A small local web UI for chatting with the same Ollama model the CLI uses.

With Ollama running:

```bash
.venv/bin/python chat_server.py
```

Then open http://127.0.0.1:8765. Replies stream from the model as tokens arrive, and the conversation is kept in this browser (including local storage). Press Ctrl+C in the terminal to stop the server.

## Configuration

These values are set in `main.py`, except for the question and `--docs`:

- Ollama endpoint: `http://localhost:11434/api/generate`
- Model: `llama3.2`
- Ollama timeout: 120 seconds
- Embedding model: `all-MiniLM-L6-v2`
- Default passage count: 8 on-topic passages, plus 2 fixed off-topic contrast passages (pasta and photosynthesis) so the ranking has clear negatives

There is no config file or environment-variable layer.

## How it works

• Classical feature compression: Because quantum simulators handle only a few qubits efficiently, you first compress text into tiny 2D or 4D numerical vectors (for example, using TF-IDF or a small embedding model reduced via PCA).
• Quantum state encoding: Each normalized vector is mapped onto qubit rotation angles (such as \(R_y(\theta)\) gates) so the quantum state represents the direction of the text vector.
• SWAP test circuit: A circuit uses an ancillary qubit, a Hadamard gate, and a controlled-SWAP (Fredkin) gate to compare the query state against a document state.
• Similarity measurement: Measuring the ancillary qubit gives a probability \(P(0) = \frac{1}{2} + \frac{1}{2}\vert{}\langle \psi_{\text{query}} \vert{} \psi_{\text{doc}} \rangle\vert{}^2\). Higher probability of measuring 0 means the two texts are more similar.

## Connecting It to an LLM

• Retrieve: The script asks Ollama for short factual passages about the question, then runs the quantum similarity loop and picks the top-scoring document strings.
• Generate: Pass those winning text strings into a standard LLM prompt (via Ollama) as context so the model can answer your question.

## How the End-to-End Flow Works

• Knowledge base: Ollama generates on-topic passages as JSON; two fixed off-topic contrast passages are appended.
• Quantum ranking: The Qiskit circuit evaluates the inner product between your query vector and each document vector, returning similarity scores between 0 and 1.
• Context injection: Python formats the highest-scoring text chunks (the top four, or fewer if the knowledge base is smaller) into a strict system prompt so the local model relies on your retrieved facts rather than guessing.
• Local inference: The requests.post call sends that prompt to Ollama's local REST endpoint on port 11434, and your local GPU or CPU generates the final answer offline.

## Key Pipeline Details

• PCA compression: Since all-MiniLM-L6-v2 outputs 384 numbers, PCA keeps up to 4 semantic axes (and never more components than there are passages) so the circuit needs at most 9 total qubits (1 ancilla + 4 query + 4 document). If only one passage is available, PCA is skipped and the embedding is truncated instead.
• Multi-qubit SWAP test: Applying cswap across each pair of query and document qubits computes the combined inner product across all 4 dimensions at once.
• Scaling note: You can increase n_qubits to 6 or 8 for better semantic accuracy while still running fast on AerSimulator.

## Troubleshooting

**Ollama is not running.** The script posts to `http://localhost:11434/api/generate` and expects Ollama to be listening there. If the server is down, it prints a one-line message asking you to start Ollama rather than a traceback. Start the server, confirm `llama3.2` is pulled (`ollama pull llama3.2`), and run the script again.

**Knowledge base parsing failed.** The script asks Ollama for strict JSON and retries once if the reply cannot be parsed. If it still fails, it exits with a short message; run the question again.
