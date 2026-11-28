#!/usr/bin/env python3
"""Miles — a hands-free voice assistant (e.g. for use while driving).

A small, self-contained voice web app. It reuses the same model pipeline as
docent — NCSA Lumen for speech-to-text and chat, ElevenLabs for the spoken
voice — but nothing else: Miles is its own app, not a docent domain.

First capability: a `documents/` folder of files you can ask Miles to read aloud.
Say "read me the trip checklist" and Miles finds the closest match and reads it.

    source setup.sh            # loads keys, makes/activates .venv
    ./server.py                # https://127.0.0.1:5005 (self-signed; accept the warning)
    MILES_HTTP=1 ./server.py   # plain http (e.g. behind your own TLS/reverse proxy)

Env: LUMEN_API_KEY (or lumen_key.txt), ELEVENLABS_API_KEY (or elevenlabs_key.txt),
MILES_HOST / MILES_PORT / MILES_HTTP.
"""
import io
import os
import re
import ssl
import sys
import json
import difflib

import yaml
from flask import Flask, Response, jsonify, request, send_file, send_from_directory
from openai import OpenAI

import lumen                       # NCSA Lumen gateway: base URL + API key

HERE = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(HERE, "web")
DOCS_DIR = os.path.join(HERE, "documents")

# --- config ----------------------------------------------------------------
def _load_config():
    path = os.path.join(HERE, "config.yaml")
    try:
        with open(path, encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except FileNotFoundError:
        return {}


CONFIG = _load_config()
NAME = CONFIG.get("name", "Miles")
CHAT_MODEL = os.environ.get("MILES_CHAT_MODEL", CONFIG.get("chat_model", "glm-5.3"))
SPEECH_MODEL = CONFIG.get("speech_model", "granite-speech-4.1-2b-plus")
_VOICE = CONFIG.get("voice") or {}
EL_VOICE_ID = _VOICE.get("id", "sJOXQXNK4fB4gu5vBL8z")
EL_MODEL = _VOICE.get("model", "eleven_multilingual_v2")
EL_OUTPUT_FORMAT = _VOICE.get("output_format", "mp3_44100_128")
# Read-aloud chunk size (characters). TTS is requested per chunk so playback can
# start quickly and be stopped between chunks.
CHUNK_CHARS = int(CONFIG.get("chunk_chars", 900))

SYSTEM_PROMPT = CONFIG.get("system_prompt") or (
    f"You are {NAME}, a hands-free voice assistant. The user is often driving, so "
    "keep spoken answers short, clear, and free of on-screen formatting, lists, or "
    "code. Answer in one or two sentences unless asked for more.")

# --- clients (lazy) --------------------------------------------------------
_llm = None
def llm():
    global _llm
    if _llm is None:
        _llm = OpenAI(base_url=lumen.BASE_URL, api_key=lumen.api_key())
    return _llm


_el = None
def elevenlabs():
    """ElevenLabs client, created on first spoken reply (needs a TTS key)."""
    global _el
    if _el is None:
        from elevenlabs.client import ElevenLabs
        key = os.environ.get("ELEVENLABS_API_KEY")
        kf = os.path.join(HERE, "elevenlabs_key.txt")
        if not key and os.path.exists(kf):
            with open(kf) as f:
                key = f.read().strip()
        if not key:
            raise RuntimeError("Set ELEVENLABS_API_KEY or create elevenlabs_key.txt")
        _el = ElevenLabs(api_key=key)
    return _el


# --- documents -------------------------------------------------------------
READABLE_EXTS = {".txt", ".md", ".markdown", ".pdf", ".docx"}


def list_documents():
    """Readable files in documents/ (name + extension), sorted by name."""
    out = []
    if os.path.isdir(DOCS_DIR):
        for name in sorted(os.listdir(DOCS_DIR)):
            if name.startswith("."):
                continue
            ext = os.path.splitext(name)[1].lower()
            if ext in READABLE_EXTS and os.path.isfile(os.path.join(DOCS_DIR, name)):
                out.append({"name": name, "title": os.path.splitext(name)[0]})
    return out


def _safe_doc_path(name):
    """Absolute path to a document inside DOCS_DIR, or None if it escapes/absent."""
    root = os.path.realpath(DOCS_DIR)
    full = os.path.realpath(os.path.join(root, name))
    if (full == root or full.startswith(root + os.sep)) and os.path.isfile(full):
        return full
    return None


def extract_text(path):
    """Plain text of a .txt/.md/.pdf/.docx document."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        from pypdf import PdfReader
        return "\n".join((p.extract_text() or "") for p in PdfReader(path).pages)
    if ext == ".docx":
        import docx
        return "\n".join(p.text for p in docx.Document(path).paragraphs)
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()


def match_document(query):
    """Best-matching document for a spoken title/name, or None. Matches on the
    stem (filename without extension), case-insensitively: exact, then substring,
    then fuzzy."""
    docs = list_documents()
    if not docs or not query:
        return None
    q = query.strip().lower()
    stems = {d["title"].lower(): d for d in docs}
    if q in stems:                                   # exact title
        return stems[q]
    for title, d in stems.items():                   # substring either way
        if q in title or title in q:
            return d
    near = difflib.get_close_matches(q, list(stems), n=1, cutoff=0.5)
    return stems[near[0]] if near else None


def chunk_text(text, size=CHUNK_CHARS):
    """Split text into speakable chunks on paragraph/sentence boundaries."""
    text = re.sub(r"[ \t]+", " ", (text or "").strip())
    if not text:
        return []
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, buf = [], ""
    for p in paras:
        if len(buf) + len(p) + 2 <= size:
            buf = (buf + "\n\n" + p) if buf else p
            continue
        if buf:
            chunks.append(buf)
            buf = ""
        while len(p) > size:                         # a single huge paragraph
            cut = p.rfind(". ", 0, size)
            cut = cut + 1 if cut > size // 2 else size
            chunks.append(p[:cut].strip())
            p = p[cut:].strip()
        buf = p
    if buf:
        chunks.append(buf)
    return chunks


# --- TTS text cleanup (from docent) ----------------------------------------
def tts_clean(text):
    out = re.sub(r"\[[^\]\n]*\]", "", text or "")     # drop [emotion] tags
    out = re.sub(r"[ \t]{2,}", " ", out)
    out = re.sub(r"[ \t]+([,.!?;:])", r"\1", out)
    return out.strip()


# --- intent routing --------------------------------------------------------
_ACTION_RE = re.compile(r"```action\s*(\{.*?\})\s*```", re.DOTALL)


def parse_action(text):
    """Pull a trailing ```action {json}``` block out of a model reply.
    Returns (spoken_text_without_block, action_dict_or_None)."""
    m = _ACTION_RE.search(text or "")
    if not m:
        return (text or "").strip(), None
    try:
        action = json.loads(m.group(1))
    except ValueError:
        action = None
    spoken = (text[:m.start()] + text[m.end():]).strip()
    return spoken, action


def _action_instruction():
    docs = list_documents()
    if not docs:
        return ""
    names = ", ".join(f'"{d["title"]}"' for d in docs)
    return (
        "\n\nYou can read a document aloud from the user's library. Available "
        f"documents: {names}. If the user asks you to read/open one, reply with a "
        "one-line spoken intro (e.g. \"Reading the trip checklist.\") followed by "
        'EXACTLY one block at the very end:\n```action\n{"read": "<document title>"}'
        "\n```\nUse the closest matching title. If they are not asking to read a "
        "document, just answer normally and omit the block.")


app = Flask(__name__)


# --- routes ----------------------------------------------------------------
@app.route("/")
def index():
    return send_from_directory(WEB, "index.html")


@app.route("/config")
def config():
    return jsonify({"name": NAME})


@app.route("/transcribe", methods=["POST"])
def transcribe():
    """WAV blob from the browser -> transcript (Lumen speech model)."""
    if "audio" not in request.files:
        return jsonify({"error": "no audio"}), 400
    data = request.files["audio"].read()
    try:
        resp = llm().audio.transcriptions.create(
            model=SPEECH_MODEL, file=("utterance.wav", data, "audio/wav"))
    except Exception as e:                            # noqa: BLE001
        print(f"transcribe failed: {e}", flush=True)
        return jsonify({"text": "", "error": "transcription unavailable"})
    return jsonify({"text": (resp.text or "").strip()})


@app.route("/documents")
def documents():
    return jsonify({"documents": list_documents()})


@app.route("/document/read", methods=["POST"])
def document_read():
    """Return a document's text as speakable chunks, by name or title."""
    body = request.json or {}
    doc = match_document(body.get("name") or body.get("title") or "")
    if not doc:
        return jsonify({"error": "no matching document"}), 404
    path = _safe_doc_path(doc["name"])
    if not path:
        return jsonify({"error": "not found"}), 404
    try:
        text = extract_text(path)
    except Exception as e:                            # noqa: BLE001
        return jsonify({"error": f"could not read: {e}"}), 500
    return jsonify({"name": doc["name"], "title": doc["title"],
                    "chunks": chunk_text(text)})


@app.route("/ask", methods=["POST"])
def ask():
    """Main turn: user text (+ short history) -> spoken reply, or a read-document
    action resolved to the document's chunks."""
    body = request.json or {}
    user_text = (body.get("text") or "").strip()
    if not user_text:
        return jsonify({"reply": ""})
    history = body.get("history") or []              # [{role, content}, ...]
    messages = [{"role": "system", "content": SYSTEM_PROMPT + _action_instruction()}]
    messages += [{"role": m.get("role", "user"), "content": m.get("content", "")}
                 for m in history[-8:]]
    messages.append({"role": "user", "content": user_text})
    try:
        raw = llm().chat.completions.create(
            model=CHAT_MODEL, messages=messages).choices[0].message.content
    except Exception as e:                            # noqa: BLE001
        print(f"ask failed: {e}", flush=True)
        return jsonify({"reply": "Sorry, I had trouble reaching the model."})

    spoken, action = parse_action(raw)
    result = {"reply": spoken}
    if action and action.get("read"):
        doc = match_document(action["read"])
        if doc:
            path = _safe_doc_path(doc["name"])
            try:
                chunks = chunk_text(extract_text(path)) if path else []
            except Exception as e:                    # noqa: BLE001
                chunks = []
                result["reply"] = f"I found {doc['title']} but couldn't read it."
            result["document"] = {"name": doc["name"], "title": doc["title"],
                                  "chunks": chunks}
            if not spoken:
                result["reply"] = f"Reading {doc['title']}."
        else:
            result["reply"] = spoken or "I couldn't find that document."
    return jsonify(result)


@app.route("/speak", methods=["POST"])
def speak():
    """Synthesize text to MP3 via ElevenLabs."""
    text = tts_clean((request.json or {}).get("text", ""))
    if not text:
        return Response(status=204)
    try:
        audio = elevenlabs().text_to_speech.convert(
            voice_id=EL_VOICE_ID, text=text, model_id=EL_MODEL,
            output_format=EL_OUTPUT_FORMAT)
    except Exception as e:                            # noqa: BLE001
        print(f"speak failed: {e}", flush=True)
        return jsonify({"error": "speech unavailable"}), 503
    return send_file(io.BytesIO(b"".join(audio)), mimetype="audio/mpeg")


def _ssl_context():
    """Self-signed cert for local HTTPS (mic access needs a secure context).
    Reused across restarts; generated on first run."""
    cert = os.path.join(HERE, "cert.pem")
    key = os.path.join(HERE, "key.pem")
    if not (os.path.exists(cert) and os.path.exists(key)):
        from cryptography import x509
        from cryptography.x509.oid import NameOID
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import rsa
        import datetime as _dt
        k = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")])
        crt = (x509.CertificateBuilder().subject_name(name).issuer_name(name)
               .public_key(k.public_key()).serial_number(x509.random_serial_number())
               .not_valid_before(_dt.datetime.utcnow())
               .not_valid_after(_dt.datetime.utcnow() + _dt.timedelta(days=3650))
               .add_extension(x509.SubjectAlternativeName([x509.DNSName("localhost")]), False)
               .sign(k, hashes.SHA256()))
        with open(key, "wb") as f:
            f.write(k.private_bytes(serialization.Encoding.PEM,
                    serialization.PrivateFormat.TraditionalOpenSSL,
                    serialization.NoEncryption()))
        with open(cert, "wb") as f:
            f.write(crt.public_bytes(serialization.Encoding.PEM))
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(cert, key)
    return ctx


def main():
    host = os.environ.get("MILES_HOST", "127.0.0.1")
    port = int(os.environ.get("MILES_PORT", "5005"))
    os.makedirs(DOCS_DIR, exist_ok=True)
    if os.environ.get("MILES_HTTP"):
        print(f"{NAME}: http://{host}:{port}")
        app.run(host=host, port=port, threaded=True)
    else:
        print(f"{NAME}: https://{host}:{port}  (self-signed cert; accept the warning)")
        app.run(host=host, port=port, threaded=True, ssl_context=_ssl_context())


if __name__ == "__main__":
    main()
