import argparse
import json
import re
import sys

import requests

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3.2"
OLLAMA_TIMEOUT = 120
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DEFAULT_DOCS = 8
MAX_QUBITS = 4
TOP_K = 4

# Fixed off-topic facts so the ranking has clear contrast with the generated set.
CONTRAST_PASSAGES = [
    "To boil pasta properly, use heavily salted water and cook until al dente.",
    "Photosynthesis allows green plants to convert sunlight into chemical energy.",
]



def load_pipeline_deps():
    global np, QuantumCircuit, AerSimulator, SentenceTransformer, PCA
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit_aer import AerSimulator
    from sentence_transformers import SentenceTransformer
    from sklearn.decomposition import PCA


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Generate a small knowledge base with a local Ollama model, "
            "rank it against a question with a quantum SWAP test, "
            "and answer using only the top passages."
        )
    )
    parser.add_argument(
        "question",
        nargs="*",
        help=(
            "Question to ask, for example: "
            'python main.py "What is quantum entanglement?"'
        ),
    )
    parser.add_argument(
        "--docs",
        type=int,
        default=DEFAULT_DOCS,
        metavar="N",
        help=f"Number of on-topic passages to generate (default: {DEFAULT_DOCS})",
    )
    return parser.parse_args(argv)


def get_question(args):
    question = " ".join(args.question).strip()
    if not question:
        try:
            question = input("Question: ").strip()
        except EOFError:
            question = ""
    if not question:
        print("Please enter a non-empty question.", file=sys.stderr)
        sys.exit(1)
    return question


def ollama_generate(prompt, *, json_mode=False):
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
    }
    if json_mode:
        payload["format"] = "json"
    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=OLLAMA_TIMEOUT)
        response.raise_for_status()
        data = response.json()
    except requests.ConnectionError:
        print(
            "Could not connect to Ollama at http://localhost:11434. "
            "Start the Ollama server and try again.",
            file=sys.stderr,
        )
        sys.exit(1)
    except requests.Timeout:
        print(
            f"Ollama did not respond within {OLLAMA_TIMEOUT} seconds. "
            "Try again in a moment.",
            file=sys.stderr,
        )
        sys.exit(1)
    except requests.RequestException as exc:
        print(f"Ollama request failed: {exc}", file=sys.stderr)
        sys.exit(1)
    except ValueError:
        print("Ollama returned a response that was not valid JSON.", file=sys.stderr)
        sys.exit(1)
    text = data.get("response")
    if not isinstance(text, str):
        print(
            "Ollama returned a response that was missing the answer text.",
            file=sys.stderr,
        )
        sys.exit(1)
    return text


def _list_from_parsed(data):
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("passages", "documents", "docs", "facts", "items", "texts"):
            value = data.get(key)
            if isinstance(value, list):
                return value
        values = list(data.values())
        if values and all(isinstance(value, str) for value in values):
            return values
    return []


def _item_text(item):
    if isinstance(item, str):
        return item
    if isinstance(item, dict):
        for key in ("text", "passage", "content", "fact", "document"):
            value = item.get(key)
            if isinstance(value, str):
                return value
    return ""


def clean_passages(items):
    seen = set()
    cleaned = []
    for item in items:
        text = " ".join(_item_text(item).split())
        if not text:
            continue
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(text)
    return cleaned


def parse_passages(raw):
    text = (raw or "").strip()
    if not text:
        raise ValueError("empty response")
    candidates = [text]
    for match in re.finditer(r"(\{.*\}|\[.*\])", text, re.DOTALL):
        candidates.append(match.group(1))
    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        passages = clean_passages(_list_from_parsed(data))
        if passages:
            return passages
    raise ValueError("could not parse passages from the model output")


def knowledge_base_prompt(question, n_docs):
    return (
        f"Generate exactly {n_docs} short, standalone factual passages about the topic "
        "of the question below. Each passage must be 1-2 sentences, self-contained, "
        "and relevant to the question.\n"
        'Return JSON only, with this exact shape: {"passages": ["passage one", "passage two"]}\n\n'
        f"Question: {question}\n"
    )


def generate_knowledge_base(question, n_docs):
    prompt = knowledge_base_prompt(question, n_docs)
    passages = []
    try:
        passages = parse_passages(ollama_generate(prompt, json_mode=True))
    except ValueError:
        passages = []

    if len(passages) < n_docs:
        retry_prompt = (
            prompt
            + "\nYour previous reply was missing passages or could not be parsed. "
            f"Reply with JSON only, no markdown, containing exactly {n_docs} "
            'strings in the form {"passages": ["..."]}.'
        )
        try:
            retried = parse_passages(ollama_generate(retry_prompt, json_mode=True))
            if len(retried) > len(passages):
                passages = retried
        except ValueError:
            pass

    passages = passages[:n_docs]
    if not passages:
        print(
            "Could not parse a knowledge base from Ollama. "
            "Try running the question again.",
            file=sys.stderr,
        )
        sys.exit(1)
    return passages


def add_contrast_passages(passages):
    existing = {text.casefold() for text in passages}
    extra = []
    for text in CONTRAST_PASSAGES:
        if text.casefold() not in existing:
            extra.append(text)
    return passages, extra


def compress_embeddings(doc_embeddings, query_embedding):
    n_samples, n_features = np.atleast_2d(doc_embeddings).shape
    n_qubits = min(MAX_QUBITS, n_samples, n_features)
    if n_samples < 2 or n_qubits < 1:
        width = min(MAX_QUBITS, n_features) or MAX_QUBITS

        def trim(matrix):
            matrix = np.atleast_2d(np.asarray(matrix, dtype=float))
            out = np.zeros((matrix.shape[0], width))
            take = min(matrix.shape[1], width)
            out[:, :take] = matrix[:, :take]
            return out

        return trim(doc_embeddings), trim(query_embedding)[0], width

    pca = PCA(n_components=n_qubits)
    doc_vectors = pca.fit_transform(doc_embeddings)
    query_vector = pca.transform(np.atleast_2d(query_embedding))[0]
    return doc_vectors, query_vector, n_qubits


def encode_vector(qc, vec, start_qubit):
    # Scale values to [0, pi] for Ry rotations
    norm = np.linalg.norm(vec)
    normalized = vec / norm if norm > 0 else vec
    angles = np.arccos(np.clip(normalized, -1.0, 1.0))
    for i, theta in enumerate(angles):
        qc.ry(2 * theta, start_qubit + i)


def multi_qubit_swap_test(vec_a, vec_b, shots=2048):
    n = len(vec_a)
    # Qubit 0: ancilla | Qubits 1..n: query | Qubits n+1..2n: document
    qc = QuantumCircuit(2 * n + 1, 1)

    encode_vector(qc, vec_a, 1)
    encode_vector(qc, vec_b, n + 1)

    qc.h(0)
    for i in range(n):
        qc.cswap(0, 1 + i, n + 1 + i)
    qc.h(0)
    qc.measure(0, 0)

    sim = AerSimulator()
    counts = sim.run(qc, shots=shots).result().get_counts()
    prob_0 = counts.get("0", 0) / shots
    return max(0.0, 2 * prob_0 - 1)


def main():
    args = parse_args()
    if args.docs < 1:
        print("Please set --docs to an integer of at least 1.", file=sys.stderr)
        sys.exit(1)

    question = get_question(args)
    generated = generate_knowledge_base(question, args.docs)
    generated, contrast = add_contrast_passages(generated)
    documents = generated + contrast

    print("--- Generated Knowledge Base ---")
    for index, text in enumerate(generated, start=1):
        print(f"{index}. {text}")
    if contrast:
        print("\n--- Contrast Passages ---")
        for index, text in enumerate(contrast, start=1):
            print(f"{index}. {text}")
    print()

    load_pipeline_deps()
    embedder = SentenceTransformer(EMBEDDING_MODEL)
    doc_embeddings = embedder.encode(documents)
    query_embedding = embedder.encode([question])
    doc_vectors, query_vector, _n_qubits = compress_embeddings(
        doc_embeddings, query_embedding
    )

    scored_docs = []
    for text, vec in zip(documents, doc_vectors):
        score = multi_qubit_swap_test(query_vector, vec)
        scored_docs.append((score, text))

    scored_docs.sort(key=lambda item: item[0], reverse=True)
    top_context = "\n".join(f"- {text}" for _, text in scored_docs[:TOP_K])

    prompt = f"""Answer the user's question using ONLY the context below.

Context:
{top_context}

Question: {question}
Answer:"""
    answer = ollama_generate(prompt)

    print("--- Quantum Similarity Rankings ---")
    for score, text in scored_docs:
        print(f"[{score:.3f}] {text}")

    print("\n--- Local LLM Answer ---")
    print(answer.strip())


if __name__ == "__main__":
    main()
