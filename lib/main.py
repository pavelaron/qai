import argparse
import json
import os
import re
import sys
import time
import warnings
import requests

from dotenv import load_dotenv
from pathlib import Path

load_dotenv(Path(__file__).parent.parent / ".env")

# An optional HF_TOKEN in .env is picked up by huggingface_hub automatically.
# Without one, hide the harmless "unauthenticated requests to the HF Hub" warning.
if not os.environ.get("HF_TOKEN"):
    import logging

    logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
    os.environ.setdefault("HF_HUB_VERBOSITY", "error")

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3.2"
OLLAMA_TIMEOUT = 120
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DEFAULT_DOCS = 8
MAX_QUBITS = 4
TOP_K = 4
DEFAULT_SIM_SHOTS = 2048
DEFAULT_IBM_SHOTS = 512
DEFAULT_QI_SHOTS = 512
MIN_IBM_QUBITS = 9
MIN_QI_QUBITS = 9
ANCILLA_CREG = "meas"

# Fixed off-topic facts so the ranking has clear contrast with the generated set.
CONTRAST_PASSAGES = [
    "To boil pasta properly, use heavily salted water and cook until al dente.",
    "Photosynthesis allows green plants to convert sunlight into chemical energy.",
]

_quantum_use_ibm = False
_quantum_use_qi = False
_quantum_shots = DEFAULT_SIM_SHOTS
_ibm_backend = None
_qi_backend = None
# Id of the last hardware job (IBM job id or Quantum Inspire batch job id).
_last_ibm_job_id = None
_embedder = None


class PipelineError(Exception):
    """Raised when the retrieval pipeline fails and the caller can recover."""


def load_pipeline_deps():
    global np, QuantumCircuit, AerSimulator, SentenceTransformer, PCA
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit_aer import AerSimulator
    from sentence_transformers import SentenceTransformer
    from sklearn.decomposition import PCA


def add_quantum_backend_args(parser):
    hardware = parser.add_mutually_exclusive_group()
    hardware.add_argument(
        "--ibm",
        action="store_true",
        help=(
            "Run the SWAP test on real IBM Quantum hardware (Open Plan) "
            "instead of the local Aer simulator"
        ),
    )
    hardware.add_argument(
        "--qi",
        action="store_true",
        help=(
            "Run the SWAP test on Quantum Inspire (QuTech) hardware "
            "instead of the local Aer simulator. Log in once with `qi login`"
        ),
    )
    parser.add_argument(
        "--ibm-backend",
        metavar="NAME",
        default=None,
        help=(
            "IBM backend name to use with --ibm. "
            "Default: the least-busy operational QPU with at least "
            f"{MIN_IBM_QUBITS} qubits"
        ),
    )
    parser.add_argument(
        "--qi-backend",
        metavar="NAME",
        default=None,
        help=(
            "Quantum Inspire backend name to use with --qi, for example "
            "Tuna-9, Tuna-17 or 'QX emulator'. Default: QISKIT_QI_BACKEND "
            "from .env, else the first online QPU with at least "
            f"{MIN_QI_QUBITS} qubits (smallest chip first)"
        ),
    )
    parser.add_argument(
        "--shots",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Number of measurement shots per circuit "
            f"(default: {DEFAULT_SIM_SHOTS} on the simulator, "
            f"{DEFAULT_IBM_SHOTS} on IBM, {DEFAULT_QI_SHOTS} on Quantum Inspire)"
        ),
    )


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
    add_quantum_backend_args(parser)
    return parser.parse_args(argv)


def _ibm_credentials_message():
    return (
        "No IBM Quantum credentials found. Get a free API key from the IBM "
        "Quantum Open Plan at https://quantum.cloud.ibm.com/ and set the "
        "QISKIT_IBM_TOKEN environment variable. You can also set "
        "QISKIT_IBM_INSTANCE to your instance CRN, or use a previously saved "
        "IBM account.\n\n"
        '  export QISKIT_IBM_TOKEN="your-api-key"\n'
        '  export QISKIT_IBM_INSTANCE="your-crn"   # optional\n\n'
        "Then rerun with --ibm. Credentials are read only from the environment "
        "or a saved account; this program does not write token files."
    )


def _safe_exc_text(exc):
    text = str(exc)
    token = os.environ.get("QISKIT_IBM_TOKEN")
    if token:
        text = text.replace(token, "***")
    return text


def _is_missing_account_error(exc):
    if type(exc).__name__ == "AccountNotFoundError":
        return True
    message = str(exc).lower()
    return "unable to find account" in message or "no saved account" in message


def _fail(message, *, fatal=True, exc=None):
    if fatal:
        print(message, file=sys.stderr)
        sys.exit(1)
    if exc is not None:
        raise PipelineError(message) from exc
    raise PipelineError(message)


def connect_ibm_service():
    from qiskit_ibm_runtime import QiskitRuntimeService

    token = os.getenv("QISKIT_IBM_TOKEN")
    instance = os.getenv("QISKIT_IBM_INSTANCE")
    channel = os.getenv("QISKIT_IBM_CHANNEL") or "ibm_quantum_platform"

    if token:
        kwargs = {"channel": channel, "token": token}
        if instance:
            kwargs["instance"] = instance
        try:
            return QiskitRuntimeService(**kwargs)
        except Exception as exc:
            print(
                "Could not connect to IBM Quantum: " + _safe_exc_text(exc),
                file=sys.stderr,
            )
            sys.exit(1)

    try:
        return QiskitRuntimeService()
    except Exception as exc:
        if _is_missing_account_error(exc):
            print(_ibm_credentials_message(), file=sys.stderr)
        else:
            print(
                "Could not connect to IBM Quantum: " + _safe_exc_text(exc),
                file=sys.stderr,
            )
        sys.exit(1)


def resolve_ibm_backend(service, name=None):
    try:
        if name:
            return service.backend(name)
        return service.least_busy(
            operational=True,
            simulator=False,
            min_num_qubits=MIN_IBM_QUBITS,
        )
    except Exception as exc:
        print(
            "Could not select an IBM Quantum backend: " + _safe_exc_text(exc),
            file=sys.stderr,
        )
        sys.exit(1)


def _qi_credentials_message():
    return (
        "Not logged in to Quantum Inspire. Quantum Inspire does not use a "
        "static API key; the SDK reads the login saved by the `qi` command "
        "line tool (~/.quantuminspire/config.json). Log in once, then rerun "
        "with --qi:\n\n"
        "  pip install quantuminspire   # provides the `qi` command\n"
        "  qi login                     # opens a browser/device-code sign-in\n\n"
        "The IBM variables in .env (QISKIT_IBM_*) are ignored with --qi."
    )


def _normalize_backend_name(name):
    return "".join(ch for ch in str(name).lower() if ch.isalnum())


def connect_qi_provider():
    """Return a QIProvider. Auth is the saved `qi login` session, not an env token."""
    if os.getenv("QISKIT_QI_TOKEN"):
        print(
            "Note: QISKIT_QI_TOKEN is ignored. Quantum Inspire has no static "
            "API token; run `qi login` instead.",
            file=sys.stderr,
        )
    try:
        from qiskit_quantuminspire.qi_provider import QIProvider
    except ImportError as exc:
        print(
            "Quantum Inspire support is not installed in this environment "
            f"({exc}). Install it with:\n\n"
            "  pip install qiskit-quantuminspire quantuminspire\n\n"
            "qiskit-quantuminspire currently pins qiskit<2.4, which conflicts "
            "with the main .venv (qiskit 2.6.2); see 'Quantum Inspire hardware' "
            "in README.md for a separate virtual environment.",
            file=sys.stderr,
        )
        sys.exit(1)

    try:
        return QIProvider()
    except (FileNotFoundError, ValueError, KeyError) as exc:
        text = str(exc).lower()
        if (
            isinstance(exc, (FileNotFoundError, KeyError))
            or "access token" in text
            or "cli" in text
            or "log" in text
        ):
            print(_qi_credentials_message(), file=sys.stderr)
        else:
            print(f"Could not connect to Quantum Inspire: {exc}", file=sys.stderr)
        sys.exit(1)
    except Exception as exc:
        print(f"Could not connect to Quantum Inspire: {exc}", file=sys.stderr)
        sys.exit(1)


def _qi_is_hardware(backend):
    """True for the Tuna chips. QI also flags the Ry emulator as hardware, so check the name too."""
    try:
        backend_type = backend.get_backend_type()
    except Exception:
        return False
    identifier = str(getattr(backend_type, "identifier", "") or "").lower()
    name = str(getattr(backend, "name", "") or "").lower()
    if not bool(getattr(backend_type, "is_hardware", False)):
        return False
    return identifier.startswith("tuna") or name.startswith("tuna")


def _qi_status(backend):
    try:
        return str(backend.status.value).lower()
    except Exception:
        return ""


def _qi_is_available(backend):
    try:
        return bool(backend.available)
    except Exception:
        return False


def resolve_qi_backend(provider, name=None):
    backends = list(provider.backends())
    if name:
        wanted = _normalize_backend_name(name)
        for backend in backends:
            names = {
                _normalize_backend_name(getattr(backend, "name", "")),
                _normalize_backend_name(getattr(backend, "description", "")),
            }
            if wanted in names:
                chosen = backend
                break
        else:
            available = ", ".join(sorted(getattr(b, "name", "?") for b in backends))
            print(
                f"Could not find Quantum Inspire backend {name!r}. "
                f"Available: {available}",
                file=sys.stderr,
            )
            sys.exit(1)
        if chosen.num_qubits < MIN_QI_QUBITS:
            print(
                f"Quantum Inspire backend {chosen.name} has {chosen.num_qubits} "
                f"qubits; the SWAP test needs at least {MIN_QI_QUBITS}.",
                file=sys.stderr,
            )
            sys.exit(1)
        return chosen

    candidates = sorted(
        (
            backend
            for backend in backends
            if backend.num_qubits >= MIN_QI_QUBITS and _qi_is_hardware(backend)
        ),
        key=lambda backend: backend.num_qubits,
    )
    usable = [backend for backend in candidates if _qi_is_available(backend)]
    # Prefer an idle chip; a chip that is calibrating or benchmarking may not take jobs.
    for backend in usable:
        if _qi_status(backend) == "idle":
            return backend
    if usable:
        return usable[0]
    print(
        "No online Quantum Inspire QPU with at least "
        f"{MIN_QI_QUBITS} qubits right now. Pick one explicitly with "
        "--qi-backend (for example 'QX emulator' for a test run).",
        file=sys.stderr,
    )
    sys.exit(1)


def apply_quantum_args(args):
    global _quantum_use_ibm, _quantum_use_qi, _quantum_shots, _ibm_backend, _qi_backend

    use_qi = bool(getattr(args, "qi", False))
    if args.ibm and use_qi:
        print("--ibm and --qi cannot be used together.", file=sys.stderr)
        sys.exit(1)
    if getattr(args, "ibm_backend", None) and not args.ibm:
        print("--ibm-backend requires --ibm.", file=sys.stderr)
        sys.exit(1)
    if getattr(args, "qi_backend", None) and not use_qi:
        print("--qi-backend requires --qi.", file=sys.stderr)
        sys.exit(1)
    if args.shots is not None and args.shots < 1:
        print("Please set --shots to an integer of at least 1.", file=sys.stderr)
        sys.exit(1)

    _quantum_use_ibm = bool(args.ibm)
    _quantum_use_qi = use_qi
    if args.shots is not None:
        _quantum_shots = args.shots
    elif args.ibm:
        _quantum_shots = DEFAULT_IBM_SHOTS
    elif use_qi:
        _quantum_shots = DEFAULT_QI_SHOTS
    else:
        _quantum_shots = DEFAULT_SIM_SHOTS

    if use_qi:
        # Only Quantum Inspire settings are read here; QISKIT_IBM_* is ignored.
        _ibm_backend = None
        provider = connect_qi_provider()
        qi_name = args.qi_backend or os.getenv("QISKIT_QI_BACKEND") or None
        _qi_backend = resolve_qi_backend(provider, qi_name)
        print(f"Using Quantum Inspire backend: {_qi_backend.name}", flush=True)
        print(
            "Queue waits depend on the shared QuTech chips; "
            "document SWAP tests are submitted as one batched job.",
            flush=True,
        )
        return

    _qi_backend = None
    if not args.ibm:
        _ibm_backend = None
        return

    service = connect_ibm_service()
    _ibm_backend = resolve_ibm_backend(service, args.ibm_backend)
    backend_name = getattr(_ibm_backend, "name", None) or str(_ibm_backend)
    print(f"Using IBM Quantum backend: {backend_name}", flush=True)
    print(
        "Queue waits can be long on the free Open Plan; "
        "document SWAP tests are submitted as one batched job.",
        flush=True,
    )


def configure_quantum_backend(*, use_ibm, backend=None, shots=None, use_qi=False):
    """Configure the SWAP-test backend. Used by tests to inject a fake QPU."""
    global _quantum_use_ibm, _quantum_use_qi, _quantum_shots
    global _ibm_backend, _qi_backend, _last_ibm_job_id

    _quantum_use_ibm = bool(use_ibm)
    _quantum_use_qi = bool(use_qi)
    if shots is not None:
        _quantum_shots = shots
    elif use_ibm:
        _quantum_shots = DEFAULT_IBM_SHOTS
    elif use_qi:
        _quantum_shots = DEFAULT_QI_SHOTS
    else:
        _quantum_shots = DEFAULT_SIM_SHOTS
    _ibm_backend = backend if use_ibm else None
    _qi_backend = backend if use_qi else None
    _last_ibm_job_id = None


def quantum_backend_info():
    if _quantum_use_qi:
        name = getattr(_qi_backend, "name", None) or (
            str(_qi_backend) if _qi_backend is not None else "Quantum Inspire"
        )
        return {
            "use_ibm": False,
            "use_qi": True,
            "backend": name,
            "shots": _quantum_shots,
        }
    if _quantum_use_ibm:
        name = getattr(_ibm_backend, "name", None) or (
            str(_ibm_backend) if _ibm_backend is not None else "IBM Quantum"
        )
        return {
            "use_ibm": True,
            "use_qi": False,
            "backend": name,
            "shots": _quantum_shots,
        }
    return {
        "use_ibm": False,
        "use_qi": False,
        "backend": "AerSimulator",
        "shots": _quantum_shots,
    }


def get_embedder():
    global _embedder
    load_pipeline_deps()
    if _embedder is None:
        _embedder = SentenceTransformer(EMBEDDING_MODEL)
    return _embedder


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


def ollama_generate(prompt, *, json_mode=False, fatal=True):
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
    except requests.ConnectionError as exc:
        _fail(
            "Could not connect to Ollama at http://localhost:11434. "
            "Start the Ollama server and try again.",
            fatal=fatal,
            exc=exc,
        )
    except requests.Timeout as exc:
        _fail(
            f"Ollama did not respond within {OLLAMA_TIMEOUT} seconds. "
            "Try again in a moment.",
            fatal=fatal,
            exc=exc,
        )
    except requests.RequestException as exc:
        _fail(f"Ollama request failed: {exc}", fatal=fatal, exc=exc)
    except ValueError as exc:
        _fail(
            "Ollama returned a response that was not valid JSON.",
            fatal=fatal,
            exc=exc,
        )
    text = data.get("response")
    if not isinstance(text, str):
        _fail(
            "Ollama returned a response that was missing the answer text.",
            fatal=fatal,
        )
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


def generate_knowledge_base(question, n_docs, *, fatal=True):
    prompt = knowledge_base_prompt(question, n_docs)
    passages = []
    try:
        passages = parse_passages(ollama_generate(prompt, json_mode=True, fatal=fatal))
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
            retried = parse_passages(
                ollama_generate(retry_prompt, json_mode=True, fatal=fatal)
            )
            if len(retried) > len(passages):
                passages = retried
        except ValueError:
            pass

    passages = passages[:n_docs]
    if not passages:
        _fail(
            "Could not parse a knowledge base from Ollama. "
            "Try running the question again.",
            fatal=fatal,
        )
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
    import numpy as np

    norm = np.linalg.norm(vec)
    normalized = vec / norm if norm > 0 else vec
    angles = np.arccos(np.clip(normalized, -1.0, 1.0))
    for i, theta in enumerate(angles):
        qc.ry(2 * theta, start_qubit + i)


def build_swap_test_circuit(vec_a, vec_b):
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

    n = len(vec_a)
    qreg = QuantumRegister(2 * n + 1, "q")
    creg = ClassicalRegister(1, ANCILLA_CREG)
    qc = QuantumCircuit(qreg, creg)

    encode_vector(qc, vec_a, 1)
    encode_vector(qc, vec_b, n + 1)

    qc.h(0)
    for i in range(n):
        qc.cswap(0, 1 + i, n + 1 + i)
    qc.h(0)
    qc.measure(qreg[0], creg[0])
    return qc


def score_from_counts(counts, shots):
    total = shots if shots else sum(counts.values())
    if total <= 0:
        return 0.0
    zeros = counts.get("0", 0) + counts.get(0, 0)
    return max(0.0, 2 * (zeros / total) - 1)


def counts_from_sampler_pub(pub_result):
    data = pub_result.data
    register = getattr(data, ANCILLA_CREG, None)
    if register is not None and hasattr(register, "get_counts"):
        return register.get_counts()
    for value in data.values():
        if hasattr(value, "get_counts"):
            return value.get_counts()
    raise RuntimeError("Sampler result did not contain measurable counts")


def run_aer_swap_tests(circuits, shots):
    from qiskit_aer import AerSimulator

    result = AerSimulator().run(circuits, shots=shots).result()
    return [
        score_from_counts(result.get_counts(index), shots)
        for index in range(len(circuits))
    ]


def _job_status_text(job):
    status = getattr(job, "status", None)
    try:
        status = status() if callable(status) else status
    except Exception:
        return ""
    if status is None:
        return ""
    name = getattr(status, "name", None) or getattr(status, "value", None)
    return str(name or status)


def _job_finished(job):
    for attr in ("done", "in_final_state"):
        fn = getattr(job, attr, None)
        if callable(fn):
            try:
                if fn():
                    return True
            except Exception:
                pass
    status = _job_status_text(job).lower()
    return status in {
        "done",
        "completed",
        "finished",
        "error",
        "failed",
        "cancelled",
        "canceled",
    }


def run_ibm_swap_tests(circuits, shots, backend, on_status=None):
    global _last_ibm_job_id
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    from qiskit_ibm_runtime import SamplerV2

    backend_name = getattr(backend, "name", None) or str(backend)
    print(f"Transpiling {len(circuits)} SWAP-test circuit(s) for {backend_name}...", flush=True)
    if on_status:
        on_status(f"Transpiling {len(circuits)} SWAP-test circuit(s) for {backend_name}...")
    pass_manager = generate_preset_pass_manager(
        backend=backend,
        optimization_level=3,
    )
    isa_circuits = [pass_manager.run(circuit) for circuit in circuits]

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            category=DeprecationWarning,
            message=r".*SamplerV2.*",
        )
        sampler = SamplerV2(mode=backend)

    job = sampler.run(isa_circuits, shots=shots)
    job_id = job.job_id() if hasattr(job, "job_id") else None
    _last_ibm_job_id = job_id
    if job_id:
        print(f"IBM job id: {job_id}", flush=True)
    print(
        "Waiting for the job to finish. Queue waits can be long on the free Open Plan.",
        flush=True,
    )
    if on_status:
        if job_id:
            on_status(
                f"Submitted IBM job {job_id}. Queue waits can be long on the free Open Plan."
            )
        else:
            on_status("Waiting for the IBM job to finish. Queue waits can be long.")

    if not _job_finished(job) and (
        hasattr(job, "done") or hasattr(job, "status") or hasattr(job, "in_final_state")
    ):
        started = time.monotonic()
        while not _job_finished(job):
            elapsed = int(time.monotonic() - started)
            status = _job_status_text(job) or "queued"
            if on_status:
                label = f"IBM job {job_id}" if job_id else "IBM job"
                on_status(f"Waiting for {label} ({status}, {elapsed}s)...")
            time.sleep(5)

    result = job.result()
    return [
        score_from_counts(counts_from_sampler_pub(result[index]), shots)
        for index in range(len(circuits))
    ]


QI_DEFAULT_JOBS_PER_BATCH = 5


def _qi_backend_limits(backend):
    """Read (max circuits per batch job, max queued batch jobs) from the SDK.

    Either value is None when the backend does not expose it.
    """
    per_batch = None
    per_queue = None
    try:
        backend_type = backend.get_backend_type()
        per_batch = getattr(backend_type, "max_jobs_per_batch_job", None)
        per_queue = getattr(backend_type, "batchjobs_per_queue_limit", None)
    except Exception:
        pass
    if not isinstance(per_batch, int) or per_batch < 1:
        per_batch = None
    if not isinstance(per_queue, int) or per_queue < 1:
        per_queue = None
    return per_batch, per_queue


def _qi_job_id(job):
    job_id = getattr(job, "batch_job_id", None)
    return str(job_id) if job_id is not None else None


def _qi_is_batch_size_error(exc):
    text = str(exc).lower()
    return "jobs per batch_job" in text or "jobs per batch job" in text


def _qi_is_queue_limit_error(exc):
    text = str(exc).lower()
    return "queue" in text and ("limit" in text or "maximum" in text or "too many" in text)


def _qi_submit(backend, circuits, shots):
    return backend.run(circuits, shots=shots)


def _qi_wait(jobs, on_status=None):
    started = time.monotonic()
    while True:
        pending = [job for job, _ in jobs if not _job_finished(job)]
        if not pending:
            return
        elapsed = int(time.monotonic() - started)
        status = _job_status_text(pending[0]) or "queued"
        if on_status:
            if len(jobs) == 1:
                job_id = _qi_job_id(jobs[0][0])
                label = f"Quantum Inspire job {job_id}" if job_id else "Quantum Inspire job"
            else:
                label = f"{len(pending)} of {len(jobs)} Quantum Inspire jobs"
            on_status(f"Waiting for {label} ({status}, {elapsed}s)...")
        time.sleep(5)


def run_qi_swap_tests(circuits, shots, backend, on_status=None):
    """Run the SWAP-test circuits on Quantum Inspire, split into batch jobs.

    A QI batch job takes at most `max_jobs_per_batch_job` circuits (5 on the
    current backends), so the circuits are split into chunks of that size.
    Chunks are submitted before waiting, at most `batchjobs_per_queue_limit`
    at a time, and the counts are merged back in the original circuit order.
    """
    global _last_ibm_job_id
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

    backend_name = getattr(backend, "name", None) or str(backend)
    max_shots = getattr(backend, "max_shots", None)
    if max_shots and shots > max_shots:
        raise PipelineError(
            f"{backend_name} allows at most {max_shots} shots per circuit; "
            f"got --shots {shots}."
        )
    print(f"Transpiling {len(circuits)} SWAP-test circuit(s) for {backend_name}...", flush=True)
    if on_status:
        on_status(f"Transpiling {len(circuits)} SWAP-test circuit(s) for {backend_name}...")
    pass_manager = generate_preset_pass_manager(
        backend=backend,
        optimization_level=3,
    )
    isa_circuits = [pass_manager.run(circuit) for circuit in circuits]

    per_batch, per_queue = _qi_backend_limits(backend)
    chunk_size = per_batch or min(QI_DEFAULT_JOBS_PER_BATCH, len(isa_circuits)) or 1
    chunks = [
        isa_circuits[start : start + chunk_size]
        for start in range(0, len(isa_circuits), chunk_size)
    ]
    queue_limit = per_queue or len(chunks)

    counts_by_chunk = [None] * len(chunks)
    job_ids = []
    submitted = []  # (job, chunk index) not yet collected
    next_chunk = 0
    total = len(chunks)

    def collect(job, chunk_index):
        result = job.result(wait_for_results=False)
        chunk_counts = []
        for index in range(len(chunks[chunk_index])):
            counts = result.get_counts(index)
            if not counts:
                circuit_number = chunk_index * chunk_size + index + 1
                raise PipelineError(
                    f"Quantum Inspire returned no counts for circuit {circuit_number}."
                )
            chunk_counts.append(counts)
        counts_by_chunk[chunk_index] = chunk_counts

    def submit(chunk_index, chunk):
        # If the limit was not exposed and the guess is too big, halve and retry.
        nonlocal chunk_size, chunks, total
        while True:
            print(
                f"Submitting job {chunk_index + 1}/{total} ({len(chunk)} circuit(s))...",
                flush=True,
            )
            if on_status:
                on_status(
                    f"Submitting Quantum Inspire job {chunk_index + 1}/{total} "
                    f"({len(chunk)} circuit(s))..."
                )
            try:
                return _qi_submit(backend, chunk, shots)
            except ValueError as exc:
                if per_batch is not None or not _qi_is_batch_size_error(exc) or len(chunk) == 1:
                    raise
                # Re-split everything not yet submitted with a smaller chunk size.
                chunk_size = max(1, len(chunk) // 2)
                rest = [c for part in chunks[chunk_index:] for c in part]
                new_chunks = [
                    rest[start : start + chunk_size]
                    for start in range(0, len(rest), chunk_size)
                ]
                chunks = chunks[:chunk_index] + new_chunks
                counts_by_chunk.extend([None] * (len(chunks) - len(counts_by_chunk)))
                total = len(chunks)
                chunk = chunks[chunk_index]

    while next_chunk < len(chunks) or submitted:
        # Fill the queue with as many chunks as allowed.
        while next_chunk < len(chunks) and len(submitted) < queue_limit:
            chunk_index = next_chunk
            try:
                job = submit(chunk_index, chunks[chunk_index])
            except Exception as exc:
                if submitted and _qi_is_queue_limit_error(exc):
                    break  # queue full: wait for earlier jobs first
                raise
            next_chunk += 1
            job_id = _qi_job_id(job)
            if job_id:
                job_ids.append(job_id)
                print(f"Quantum Inspire batch job id: {job_id}", flush=True)
            submitted.append((job, chunk_index))

        print("Waiting for the job(s) to finish. Queue waits can vary.", flush=True)
        _qi_wait(submitted, on_status)
        for job, chunk_index in submitted:
            collect(job, chunk_index)
        submitted = []

    _last_ibm_job_id = ", ".join(job_ids) if job_ids else None
    counts = [c for chunk_counts in counts_by_chunk for c in (chunk_counts or [])]
    if len(counts) != len(circuits):
        raise PipelineError(
            f"Quantum Inspire returned results for {len(counts)} of {len(circuits)} circuits."
        )
    return [score_from_counts(c, shots) for c in counts]


def swap_test_scores(query_vector, doc_vectors, *, shots=None, backend=None, use_ibm=None, use_qi=None, on_status=None):
    global _last_ibm_job_id

    if shots is None:
        shots = _quantum_shots
    if use_ibm is None:
        use_ibm = _quantum_use_ibm
    if use_qi is None:
        use_qi = _quantum_use_qi
    _last_ibm_job_id = None
    if len(doc_vectors) == 0:
        return []

    circuits = [build_swap_test_circuit(query_vector, vec) for vec in doc_vectors]
    if use_qi:
        qi_backend = _qi_backend if backend is None else backend
        if qi_backend is None:
            raise PipelineError("Quantum Inspire is selected, but no backend is configured.")
        return run_qi_swap_tests(
            circuits, shots=shots, backend=qi_backend, on_status=on_status
        )
    if use_ibm:
        ibm_backend = _ibm_backend if backend is None else backend
        if ibm_backend is None:
            raise PipelineError("IBM Quantum is selected, but no backend is configured.")
        return run_ibm_swap_tests(
            circuits, shots=shots, backend=ibm_backend, on_status=on_status
        )
    return run_aer_swap_tests(circuits, shots=shots)


def multi_qubit_swap_test(vec_a, vec_b, shots=None):
    if shots is None:
        shots = _quantum_shots
    return swap_test_scores(vec_a, [vec_b], shots=shots)[0]


def retrieve_and_rank(question, n_docs=DEFAULT_DOCS, *, on_status=None):
    """Generate passages, score them with the configured SWAP-test backend, and return metadata."""
    info = quantum_backend_info()
    if on_status:
        on_status("Generating a knowledge base with Ollama...")
    generated = generate_knowledge_base(question, n_docs, fatal=False)
    generated, contrast = add_contrast_passages(generated)
    documents = generated + contrast

    if on_status:
        on_status(
            f"Running SWAP test on {info['backend']} "
            f"({len(documents)} circuits, {info['shots']} shots)..."
        )

    embedder = get_embedder()
    doc_embeddings = embedder.encode(documents)
    query_embedding = embedder.encode([question])
    doc_vectors, query_vector, _n_qubits = compress_embeddings(
        doc_embeddings, query_embedding
    )
    scores = swap_test_scores(query_vector, doc_vectors, on_status=on_status)
    scored_docs = sorted(zip(scores, documents), key=lambda item: item[0], reverse=True)
    top = scored_docs[:TOP_K]
    return {
        "scored_docs": scored_docs,
        "top_passages": [{"score": float(score), "text": text} for score, text in top],
        "backend": info["backend"],
        "use_ibm": info["use_ibm"],
        "use_qi": info["use_qi"],
        "shots": info["shots"],
        "circuits": len(documents),
        "job_id": _last_ibm_job_id,
    }


def main():
    args = parse_args()
    if args.docs < 1:
        print("Please set --docs to an integer of at least 1.", file=sys.stderr)
        sys.exit(1)
    apply_quantum_args(args)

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
    embedder = get_embedder()
    doc_embeddings = embedder.encode(documents)
    query_embedding = embedder.encode([question])
    doc_vectors, query_vector, _n_qubits = compress_embeddings(
        doc_embeddings, query_embedding
    )

    scores = swap_test_scores(query_vector, doc_vectors)
    scored_docs = list(zip(scores, documents))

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
