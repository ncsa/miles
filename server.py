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
import csv
import ssl
import sys
import hmac
import json
import difflib
import hashlib

import yaml
from flask import Flask, Response, jsonify, request, send_file, send_from_directory
from werkzeug.security import check_password_hash
from openai import OpenAI

import lumen                       # NCSA Lumen gateway: base URL + API key

HERE = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(HERE, "web")
DOCS_DIR = os.path.join(HERE, "documents")
USERS_FILE = os.environ.get("MILES_USERS", os.path.join(HERE, "users.csv"))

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
# STT engine the browser should use: "auto" (browser Web Speech API when available,
# else the server/Lumen endpoint), "browser" (force Web Speech), "server" (force
# Lumen). Browser STT is instant and on-device-ish but, in Chrome, sends audio to
# Google; "server" keeps audio within Lumen/NCSA (when that speech model is up).
STT_MODE = CONFIG.get("stt", "auto")
# Fail fast if the speech endpoint stalls, so the UI never hangs on it.
STT_TIMEOUT = int(CONFIG.get("stt_timeout", 20))
# Backend for the server/record STT path (used for recorded audio, e.g. from iPhone,
# where the browser's own recognition is unreliable): "elevenlabs" = ElevenLabs Scribe
# (reliable; uses the ElevenLabs key), "lumen" = NCSA granite-speech (keeps audio in
# NCSA, but currently prone to stalling).
STT_BACKEND = str(CONFIG.get("stt_backend", "elevenlabs")).strip().lower()
EL_STT_MODEL = CONFIG.get("stt_el_model", "scribe_v1")
# Milliseconds of quiet after you stop speaking before browser STT ends the turn.
SILENCE_MS = int(CONFIG.get("silence_ms", 1200))
# Where Miles listens: "local" = 127.0.0.1 only (this machine); "lan" = 0.0.0.0
# (reachable from phones/other devices on your Wi-Fi). MILES_HOST overrides either.
NETWORK = str(CONFIG.get("network", "local")).strip().lower()
HOST_DEFAULT = "0.0.0.0" if NETWORK in ("lan", "network", "all", "0.0.0.0") else "127.0.0.1"
PORT_DEFAULT = int(CONFIG.get("port", 5005))
_VOICE = CONFIG.get("voice") or {}
EL_VOICE_ID = _VOICE.get("id", "sJOXQXNK4fB4gu5vBL8z")
EL_MODEL = _VOICE.get("model", "eleven_multilingual_v2")
EL_OUTPUT_FORMAT = _VOICE.get("output_format", "mp3_44100_128")
# Cache synthesized document-read clips so re-reading a document doesn't re-synthesize
# (and re-bill) every block. Keyed by voice+model+format+text; capped LRU. Only used
# for document blocks (the client sets cache=true), not one-off chat replies.
AUDIO_CACHE_DIR = os.path.join(HERE, ".audio_cache")
AUDIO_CACHE_MAX = int(CONFIG.get("audio_cache_max", 400))   # keep most-recent N clips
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
        return "\n\n".join((p.extract_text() or "") for p in PdfReader(path).pages)
    if ext == ".docx":
        import docx
        # Blank line between paragraphs so each becomes its own spoken block.
        return "\n\n".join(p.text for p in docx.Document(path).paragraphs)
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


# Read a document one block at a time — like everDraft: each paragraph, heading, list
# item, or blockquote is its own spoken block (so playback starts fast and you can stop
# between blocks). Markdown markers are stripped for speech; oversized blocks are split
# on sentence boundaries.
_MD_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+")
_MD_LISTITEM = re.compile(r"^\s*([-*+]|\d+[.)])\s+")
_MD_QUOTE = re.compile(r"^\s{0,3}>\s?")


def _speakable(line):
    """Strip leading markdown markers (#, bullet, >) from a line for speech."""
    line = _MD_HEADING.sub("", line)
    line = _MD_LISTITEM.sub("", line)
    line = _MD_QUOTE.sub("", line)
    return line.strip()


def _cap(block, size):
    """Split one block into <=size pieces on sentence boundaries (for long paragraphs)."""
    out, block = [], block.strip()
    while len(block) > size:
        cut = block.rfind(". ", 0, size)
        cut = cut + 1 if cut > size // 2 else size
        out.append(block[:cut].strip())
        block = block[cut:].strip()
    if block:
        out.append(block)
    return out


def chunk_text(text, size=CHUNK_CHARS):
    """Split a document into speakable blocks, one per paragraph / heading / list item /
    blockquote — mirroring everDraft's block-by-block reading."""
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return []
    blocks = []
    for para in re.split(r"\n\s*\n", text):              # blank-line separated paragraphs
        lines = [ln for ln in para.split("\n") if ln.strip()]
        if not lines:
            continue
        if any(_MD_LISTITEM.match(ln) for ln in lines):  # list -> one block per item
            cur = ""
            for ln in lines:
                if _MD_LISTITEM.match(ln):
                    if cur:
                        blocks.append(cur)
                    cur = _speakable(ln)
                else:                                    # continuation of the current item
                    cur = (cur + " " + _speakable(ln)).strip()
            if cur:
                blocks.append(cur)
        else:                                            # headings on their own; else a paragraph
            cur = ""
            for ln in lines:
                if _MD_HEADING.match(ln):
                    if cur:
                        blocks.append(cur.strip())
                        cur = ""
                    blocks.append(_speakable(ln))
                else:
                    cur = (cur + " " + _speakable(ln)).strip()
            if cur:
                blocks.append(cur.strip())
    out = []
    for b in blocks:
        if b:
            out.extend(_cap(b, size))
    return out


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


# --- optional HTTP Basic Auth (open when there is no users.csv) -------------
# Same scheme as docent / everDraft: drop a users.csv (username,password per line)
# beside this file to require a login. Important for a public fleet deployment —
# otherwise anyone can drive the assistant and burn Lumen / ElevenLabs credits.
def load_users(path):
    users = {}
    if os.path.isfile(path):                             # isfile: a stray dir-mount reads as "no users"
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.reader(f):
                if len(row) >= 2 and row[0].strip():
                    users[row[0].strip()] = row[1].strip()
    return users


USERS = load_users(USERS_FILE)


def _password_ok(username, password):
    stored = USERS.get(username)
    if stored is None or password is None:
        return False
    if stored.startswith(("pbkdf2:", "scrypt:", "argon2")):
        return check_password_hash(stored, password)
    return hmac.compare_digest(stored, password)


@app.before_request
def _require_auth():
    if not USERS:                                        # no users.csv -> open
        return None
    auth = request.authorization
    if not auth or not _password_ok(auth.username, auth.password):
        return Response("Authentication required.", 401,
                        {"WWW-Authenticate": 'Basic realm="Miles"'})
    return None


# --- routes ----------------------------------------------------------------
@app.route("/")
def index():
    # no-store so phones always load the latest UI (avoids stale cached JS during dev).
    resp = send_from_directory(WEB, "index.html")
    resp.headers["Cache-Control"] = "no-store, max-age=0"
    return resp


@app.route("/config")
def config():
    return jsonify({"name": NAME, "stt": STT_MODE, "silence_ms": SILENCE_MS})


def _stt_elevenlabs(data):
    """Transcribe WAV bytes with ElevenLabs Scribe. Returns the transcript text."""
    import io
    bio = io.BytesIO(data)
    bio.name = "utterance.wav"                         # SDK infers format from the name
    resp = elevenlabs().speech_to_text.convert(model_id=EL_STT_MODEL, file=bio)
    return (getattr(resp, "text", "") or "").strip()


def _stt_lumen(data):
    """Transcribe WAV bytes with the NCSA Lumen speech model. Fails fast (no retries,
    bounded timeout) so a stalled endpoint returns instead of hanging."""
    resp = llm().with_options(max_retries=0, timeout=STT_TIMEOUT) \
        .audio.transcriptions.create(
            model=SPEECH_MODEL, file=("utterance.wav", data, "audio/wav"))
    return (resp.text or "").strip()


@app.route("/transcribe", methods=["POST"])
def transcribe():
    """Recorded audio from the browser -> transcript. Used by the record path (iPhone,
    Firefox, or stt: server). Backend is chosen by STT_BACKEND; on any failure it
    returns an error instead of hanging the caller."""
    if "audio" not in request.files:
        return jsonify({"error": "no audio"}), 400
    data = request.files["audio"].read()
    try:
        text = _stt_lumen(data) if STT_BACKEND == "lumen" else _stt_elevenlabs(data)
    except Exception as e:                             # noqa: BLE001
        print(f"transcribe failed ({STT_BACKEND}): {e}", flush=True)
        return jsonify({"text": "", "error": "transcription unavailable"})
    return jsonify({"text": text})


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


def _clip_path(text):
    """Cache path for a clip, keyed by voice + model + format + text (like everDraft)."""
    key = "\n".join([EL_VOICE_ID, EL_MODEL, EL_OUTPUT_FORMAT, text])
    return os.path.join(AUDIO_CACHE_DIR, hashlib.sha1(key.encode("utf-8")).hexdigest()[:20] + ".mp3")


def _trim_cache():
    """Keep only the most-recently-used AUDIO_CACHE_MAX clips."""
    try:
        files = [os.path.join(AUDIO_CACHE_DIR, f)
                 for f in os.listdir(AUDIO_CACHE_DIR) if f.endswith(".mp3")]
    except FileNotFoundError:
        return
    if len(files) <= AUDIO_CACHE_MAX:
        return
    files.sort(key=lambda p: os.path.getmtime(p))        # oldest first
    for p in files[:len(files) - AUDIO_CACHE_MAX]:
        try:
            os.remove(p)
        except OSError:
            pass


@app.route("/speak", methods=["POST"])
def speak():
    """Synthesize text to MP3 via ElevenLabs. Document blocks (cache=true) are cached to
    disk so re-reading a document replays instantly without re-synthesizing; one-off
    chat replies are not cached."""
    body = request.json or {}
    text = tts_clean(body.get("text", ""))
    if not text:
        return Response(status=204)
    cache_path = _clip_path(text) if body.get("cache") else None
    if cache_path and os.path.exists(cache_path):
        os.utime(cache_path, None)                       # touch -> most-recently-used
        return send_file(cache_path, mimetype="audio/mpeg")
    try:
        audio = b"".join(elevenlabs().text_to_speech.convert(
            voice_id=EL_VOICE_ID, text=text, model_id=EL_MODEL,
            output_format=EL_OUTPUT_FORMAT))
    except Exception as e:                            # noqa: BLE001
        print(f"speak failed: {e}", flush=True)
        return jsonify({"error": "speech unavailable"}), 503
    if cache_path and audio:
        try:
            os.makedirs(AUDIO_CACHE_DIR, exist_ok=True)
            tmp = cache_path + ".tmp"
            with open(tmp, "wb") as f:
                f.write(audio)
            os.replace(tmp, cache_path)
            _trim_cache()
        except OSError as e:                          # noqa: BLE001
            print(f"audio cache write failed: {e}", flush=True)
    return send_file(io.BytesIO(audio), mimetype="audio/mpeg")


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


def _lan_ip():
    """Best-effort primary LAN IP (no traffic actually sent)."""
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except Exception:
        return None
    finally:
        s.close()


def main():
    host = os.environ.get("MILES_HOST", HOST_DEFAULT)
    port = int(os.environ.get("MILES_PORT", str(PORT_DEFAULT)))
    scheme = "http" if os.environ.get("MILES_HTTP") else "https"
    os.makedirs(DOCS_DIR, exist_ok=True)

    print(f"{NAME}: {scheme}://{host}:{port}"
          + ("" if scheme == "http" else "  (self-signed cert; accept the warning)"))
    # When bound to all interfaces, show the address a phone on the same Wi-Fi uses.
    if host in ("0.0.0.0", "::"):
        ip = _lan_ip()
        if ip:
            print(f"{NAME}: on your network at {scheme}://{ip}:{port}")
        if scheme == "https":
            print(f"{NAME}: phones need to trust the cert for mic access "
                  f"(install it, or serve behind a real HTTPS hostname).")

    if scheme == "http":
        app.run(host=host, port=port, threaded=True)
    else:
        app.run(host=host, port=port, threaded=True, ssl_context=_ssl_context())


if __name__ == "__main__":
    main()
