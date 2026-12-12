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
import time
import difflib
import hashlib

import yaml
import requests
from flask import Flask, Response, jsonify, request, send_file, send_from_directory
from werkzeug.security import check_password_hash
from werkzeug.utils import secure_filename
from openai import OpenAI

import lumen                       # NCSA Lumen gateway: base URL + API key

HERE = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(HERE, "web")
DOCS_DIR = os.path.join(HERE, "documents")
NOTES_DIR = os.path.join(HERE, "notes")                  # one plain notes file per document
SOURCES_FILE = os.path.join(DOCS_DIR, ".sources.json")   # maps doc filename -> origin URL
NOTEMODE_FILE = os.path.join(DOCS_DIR, ".notemode.json")  # docs with "ask after each paragraph" on
VIDEOS_FILE = os.path.join(DOCS_DIR, ".videos.json")     # YouTube video entries (playable, not read)
FOLDERS_FILE = os.path.join(DOCS_DIR, ".folders.json")   # item key (filename or yt:/vid:) -> folder name
FOLDERLIST_FILE = os.path.join(DOCS_DIR, ".folderlist.json")  # folder names that exist (incl. empty ones)
ARCHIVE_FILE = os.path.join(DOCS_DIR, ".archive.json")   # item keys set aside in the Archive (hidden from All)
USERS_FILE = os.environ.get("MILES_USERS", os.path.join(HERE, "users.csv"))


def _load_sources():
    """Filename -> source URL for docs added from a link. Missing/corrupt -> {}."""
    try:
        with open(SOURCES_FILE, encoding="utf-8") as fh:
            d = json.load(fh)
            return d if isinstance(d, dict) else {}
    except Exception:                                    # noqa: BLE001
        return {}


def _set_source(name, url):
    src = _load_sources()
    src[name] = url
    try:
        os.makedirs(DOCS_DIR, exist_ok=True)
        with open(SOURCES_FILE, "w", encoding="utf-8") as fh:
            json.dump(src, fh)
    except Exception as e:                               # noqa: BLE001
        print(f"couldn't record source for {name}: {e}", flush=True)


def _clear_source(name):
    src = _load_sources()
    if src.pop(name, None) is not None:
        try:
            with open(SOURCES_FILE, "w", encoding="utf-8") as fh:
                json.dump(src, fh)
        except Exception:                                # noqa: BLE001
            pass


def _notemode_set():
    """Set of doc filenames that have 'ask for notes after each paragraph' turned on."""
    try:
        with open(NOTEMODE_FILE, encoding="utf-8") as fh:
            d = json.load(fh)
            return set(d) if isinstance(d, list) else set()
    except Exception:                                    # noqa: BLE001
        return set()


def _set_notemode(name, on):
    names = _notemode_set()
    names.discard(name) if not on else names.add(name)
    try:
        os.makedirs(DOCS_DIR, exist_ok=True)
        with open(NOTEMODE_FILE, "w", encoding="utf-8") as fh:
            json.dump(sorted(names), fh)
    except Exception as e:                               # noqa: BLE001
        print(f"couldn't save note-mode for {name}: {e}", flush=True)
    return name in names


def _notes_path(doc_name):
    """Path to the plain notes file for a document (notes/<stem>.md)."""
    stem = secure_filename(os.path.splitext(doc_name)[0]) or "notes"
    return os.path.join(NOTES_DIR, stem + ".md")


def _load_prefs():
    """Runtime UI preferences (persisted, override config defaults). Missing/corrupt -> {}."""
    try:
        with open(PREFS_FILE, encoding="utf-8") as fh:
            d = json.load(fh)
            return d if isinstance(d, dict) else {}
    except Exception:                                    # noqa: BLE001
        return {}


def _set_pref(key, value):
    prefs = _load_prefs()
    prefs[key] = value
    try:
        os.makedirs(DOCS_DIR, exist_ok=True)
        with open(PREFS_FILE, "w", encoding="utf-8") as fh:
            json.dump(prefs, fh)
    except Exception as e:                               # noqa: BLE001
        print(f"couldn't save pref {key}: {e}", flush=True)


def _global_notes_on():
    """Whether notes go to one shared file (True) or per-document files. The saved pref
    wins; otherwise the config default (on unless config says otherwise)."""
    v = _load_prefs().get("global_notes")
    return GLOBAL_NOTES_DEFAULT if v is None else bool(v)


def _load_folders():
    """Item key (doc filename, or yt:/vid: video key) -> folder name. One flat level;
    an item with no entry is 'Unfiled'. Missing/corrupt -> {}."""
    try:
        with open(FOLDERS_FILE, encoding="utf-8") as fh:
            d = json.load(fh)
            return d if isinstance(d, dict) else {}
    except Exception:                                    # noqa: BLE001
        return {}


def _write_folders(folders):
    try:
        os.makedirs(DOCS_DIR, exist_ok=True)
        with open(FOLDERS_FILE, "w", encoding="utf-8") as fh:
            json.dump(folders, fh)
    except Exception as e:                               # noqa: BLE001
        print(f"couldn't save folders: {e}", flush=True)


def _set_folder(name, folder):
    """File item `name` under `folder`; a blank/None folder unfiles it. Returns the
    stored folder name, or None if it ended up Unfiled."""
    folders = _load_folders()
    folder = (folder or "").strip()
    if folder:
        folders[name] = folder
    elif folders.pop(name, None) is None:
        return None                                      # wasn't filed; nothing to write
    _write_folders(folders)
    if folder:
        _add_folder_name(folder)                         # keep the registry in step
    return folder or None


def _clear_folder(name):
    _set_folder(name, "")


def _load_folder_names():
    """The folders the user has created (a flat list), including empty ones. These persist
    so an empty folder still shows and can be chosen. Missing/corrupt -> []."""
    try:
        with open(FOLDERLIST_FILE, encoding="utf-8") as fh:
            d = json.load(fh)
            return [s for s in d if isinstance(s, str) and s.strip()] if isinstance(d, list) else []
    except Exception:                                    # noqa: BLE001
        return []


def _save_folder_names(names):
    seen, out = set(), []
    for n in names:                                      # de-dup, keep first spelling
        k = n.strip()
        if k and k.lower() not in seen:
            seen.add(k.lower())
            out.append(k)
    try:
        os.makedirs(DOCS_DIR, exist_ok=True)
        with open(FOLDERLIST_FILE, "w", encoding="utf-8") as fh:
            json.dump(sorted(out, key=str.lower), fh)
    except Exception as e:                               # noqa: BLE001
        print(f"couldn't save folder list: {e}", flush=True)


def _add_folder_name(name):
    name = (name or "").strip()
    if not name:
        return
    names = _load_folder_names()
    if name.lower() not in {n.lower() for n in names}:
        _save_folder_names(names + [name])


def _remove_folder_name(name):
    """Delete a folder: drop it from the registry and unfile any items that were in it
    (they become Unfiled — nothing is deleted)."""
    name = (name or "").strip()
    _save_folder_names([n for n in _load_folder_names() if n.lower() != name.lower()])
    folders = _load_folders()
    kept = {k: v for k, v in folders.items() if (v or "").lower() != name.lower()}
    if len(kept) != len(folders):
        _write_folders(kept)


def _load_archive():
    """Set of item keys (filename or yt:/vid:) that are archived — hidden from All and
    every folder, visible only under Archive. Missing/corrupt -> set()."""
    try:
        with open(ARCHIVE_FILE, encoding="utf-8") as fh:
            d = json.load(fh)
            return set(d) if isinstance(d, list) else set()
    except Exception:                                    # noqa: BLE001
        return set()


def _set_archive(name, on):
    """Archive or restore item `name`. Archiving also unfiles it (drops it from its
    folder). Returns True if it is now archived."""
    names = _load_archive()
    if on:
        names.add(name)
        _clear_folder(name)                              # archived items live only in Archive
    else:
        names.discard(name)
    try:
        os.makedirs(DOCS_DIR, exist_ok=True)
        with open(ARCHIVE_FILE, "w", encoding="utf-8") as fh:
            json.dump(sorted(names), fh)
    except Exception as e:                               # noqa: BLE001
        print(f"couldn't save archive for {name}: {e}", flush=True)
    return name in names


def _all_folders():
    """Sorted union of registered folders and any folder currently in use."""
    names = {n for n in _load_folder_names()}
    by_lower = {n.lower(): n for n in names}
    for v in _load_folders().values():                   # fold in any in use but unregistered
        if v and v.lower() not in by_lower:
            by_lower[v.lower()] = v
    return sorted(by_lower.values(), key=str.lower)


# --- Videos (playable tiles, not read-aloud documents) -----------------------
# Two kinds: YouTube links (embedded player) and direct video-file URLs (HTML5 <video>).
_VIDEO_EXTS = (".mp4", ".m4v", ".webm", ".ogg", ".ogv", ".mov", ".mkv", ".m3u8", ".mpd", ".avi")


def _youtube_id(url):
    """Return the 11-char video id if this is a YouTube URL, else None."""
    m = re.match(r"^https?://(?:www\.|m\.|music\.)?"
                 r"(?:youtube\.com/(?:watch\?(?:.*&)?v=|shorts/|embed/|live/)|youtu\.be/)"
                 r"([A-Za-z0-9_-]{11})", url, re.I)
    return m.group(1) if m else None


def _is_video_file_url(url):
    """True if the URL path ends in a known video extension."""
    return url.split("?", 1)[0].split("#", 1)[0].lower().endswith(_VIDEO_EXTS)


def _head_is_video(url):
    """Cheaply check (HEAD) whether a URL serves a video, for links with no extension."""
    try:
        r = requests.head(url, timeout=8, allow_redirects=True,
                          headers={"User-Agent": "Miles/1.0"})
        return (r.headers.get("Content-Type") or "").lower().startswith("video/")
    except Exception:                                    # noqa: BLE001
        return False


def _embed_url(url):
    """For provider pages whose media plays only inside their own embeddable viewer,
    return an iframe-able embed URL (else None). Box shared links are the common case."""
    # Box shared link: https://<org>.box.com/s/<id>  ->  https://<org>.app.box.com/embed/s/<id>
    m = re.match(r"^https?://([a-z0-9-]+\.)?box\.com/s/([A-Za-z0-9!_-]+)", url, re.I)
    if m:
        sub = (m.group(1) or "").rstrip(".").lower()
        host = "app.box.com" if sub in ("", "www", "app") else f"{sub}.app.box.com"
        return f"https://{host}/embed/s/{m.group(2)}"
    return None


def _page_title(url):
    """Best-effort page <title> (for naming an embedded video), minus a provider suffix."""
    try:
        r = requests.get(url, timeout=12, allow_redirects=True,
                         headers={"User-Agent": "Miles/1.0"})
        if r.ok:
            from lxml import html as lxml_html
            t = (lxml_html.fromstring(r.text).findtext(".//title") or "").strip()
            t = re.sub(r"\s*[|·–-]\s*(Powered by )?Box\s*$", "", t, flags=re.I)
            if t:
                return t
    except Exception:                                    # noqa: BLE001
        pass
    return None


def _youtube_title(video_id, url):
    """Best-effort video title via YouTube's public oEmbed (no API key). Falls back to id."""
    try:
        r = requests.get("https://www.youtube.com/oembed",
                         params={"url": "https://www.youtube.com/watch?v=" + video_id,
                                 "format": "json"},
                         timeout=10, headers={"User-Agent": "Miles/1.0"})
        if r.ok:
            t = (r.json().get("title") or "").strip()
            if t:
                return t
    except Exception:                                    # noqa: BLE001
        pass
    return "YouTube video " + video_id


def _load_videos():
    try:
        with open(VIDEOS_FILE, encoding="utf-8") as fh:
            d = json.load(fh)
            return d if isinstance(d, list) else []
    except Exception:                                    # noqa: BLE001
        return []


def _save_videos(vids):
    try:
        os.makedirs(DOCS_DIR, exist_ok=True)
        with open(VIDEOS_FILE, "w", encoding="utf-8") as fh:
            json.dump(vids, fh)
    except Exception as e:                               # noqa: BLE001
        print(f"couldn't save videos: {e}", flush=True)


def _video_provider(v):
    return v.get("provider") or ("youtube" if v.get("video_id") else "file")


def _video_key(v):
    """Stable tile id: yt:<video_id> for YouTube, vid:<hash-of-url> for a file."""
    if _video_provider(v) == "youtube":
        return "yt:" + v["video_id"]
    return "vid:" + hashlib.sha1((v.get("url") or "").encode()).hexdigest()[:12]


def _video_item(v):
    """Normalize a stored entry into a tile dict for /documents."""
    prov = _video_provider(v)
    item = {"name": _video_key(v), "title": v.get("title") or "Video",
            "kind": "video", "provider": prov, "source": v.get("url")}
    if prov == "youtube":
        item["video_id"] = v.get("video_id")
    elif prov == "embed":
        item["embed"] = v.get("embed")                   # played in an iframe (e.g. Box)
    else:
        item["src"] = v.get("url")                       # played directly by <video>
    return item


def _add_youtube(video_id, url, title):
    vids = _load_videos()
    if not any(x.get("video_id") == video_id for x in vids):            # de-dup
        vids.append({"provider": "youtube", "video_id": video_id, "url": url, "title": title})
        _save_videos(vids)
    return _video_item({"provider": "youtube", "video_id": video_id, "url": url, "title": title})


def _add_file_video(url, title):
    vids = _load_videos()
    if not any(_video_provider(x) == "file" and x.get("url") == url for x in vids):   # de-dup
        vids.append({"provider": "file", "url": url, "title": title})
        _save_videos(vids)
    return _video_item({"provider": "file", "url": url, "title": title})


def _add_embed(url, embed, title):
    vids = _load_videos()
    if not any(_video_provider(x) == "embed" and x.get("url") == url for x in vids):   # de-dup
        vids.append({"provider": "embed", "url": url, "embed": embed, "title": title})
        _save_videos(vids)
    return _video_item({"provider": "embed", "url": url, "embed": embed, "title": title})


def _remove_video(name):
    vids = _load_videos()
    kept = [v for v in vids if _video_key(v) != name]
    if len(kept) != len(vids):
        _save_videos(kept)
        return True
    return False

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
# HTTPS is on by default (mic/getUserMedia needs a secure context). config https: false
# or the MILES_HTTP env var forces plain http. Point ssl_cert/ssl_key at a real cert to
# use your own instead of the auto-generated self-signed one.
HTTPS = bool(CONFIG.get("https", True))
SSL_CERT = CONFIG.get("ssl_cert") or None
SSL_KEY = CONFIG.get("ssl_key") or None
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
GLOBAL_NOTES_DEFAULT = bool(CONFIG.get("global_notes", True))   # one shared notes file (vs per-document)
GLOBAL_NOTES_FILE = os.path.join(NOTES_DIR, "All Notes.md")
GLOBAL_NOTES_NAME = "__global__"                               # sentinel the viewer uses for the shared file
PREFS_FILE = os.path.join(DOCS_DIR, ".prefs.json")             # runtime UI preferences (overrides config)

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
        sources = _load_sources()
        notemode = _notemode_set()
        folders = _load_folders()
        archive = _load_archive()
        for name in sorted(os.listdir(DOCS_DIR)):
            if name.startswith("."):
                continue
            ext = os.path.splitext(name)[1].lower()
            if ext in READABLE_EXTS and os.path.isfile(os.path.join(DOCS_DIR, name)):
                out.append({"name": name,
                            "title": os.path.splitext(name)[0].replace("_", " "),
                            "source": sources.get(name),
                            "notemode": name in notemode,
                            "folder": folders.get(name),
                            "archived": name in archive,
                            "has_notes": os.path.isfile(_notes_path(name))})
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
    def norm(s):                                     # strip extension, underscores -> spaces
        base, ext = os.path.splitext(s.strip().lower())
        if ext not in READABLE_EXTS:
            base = s.strip().lower()
        return base.replace("_", " ")
    q = norm(query)
    stems = {}
    for d in docs:
        stems[norm(d["title"])] = d                  # title words
        stems[norm(d["name"])] = d                   # filename stem
    if q in stems:                                   # exact match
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
app.config["MAX_CONTENT_LENGTH"] = int(CONFIG.get("upload_max_mb", 50)) * 1024 * 1024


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
    return jsonify({"name": NAME, "stt": STT_MODE, "silence_ms": SILENCE_MS,
                    "global_notes": _global_notes_on()})


@app.route("/notes/mode", methods=["POST"])
def notes_mode():
    """Select where notes are saved: one shared file (global) or one per document."""
    on = bool((request.json or {}).get("global"))
    _set_pref("global_notes", on)
    return jsonify({"global_notes": on})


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
    folders = _load_folders()
    archive = _load_archive()
    vids = []
    for v in _load_videos():
        if not (v.get("video_id") or v.get("url")):
            continue
        item = _video_item(v)
        item["folder"] = folders.get(item["name"])
        item["archived"] = item["name"] in archive
        vids.append(item)
    return jsonify({"documents": list_documents() + vids, "folders": _all_folders()})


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
                    "notemode": doc["name"] in _notemode_set(),
                    "chunks": chunk_text(text)})


def _save_doc_bytes(name, data):
    """Write bytes into DOCS_DIR under a sanitized, de-duplicated name; return the name."""
    os.makedirs(DOCS_DIR, exist_ok=True)
    base, e = os.path.splitext(name)
    final, i = name, 1
    while os.path.exists(os.path.join(DOCS_DIR, final)):  # don't overwrite an existing doc
        final = f"{base} ({i}){e}"
        i += 1
    with open(os.path.join(DOCS_DIR, final), "wb") as fh:
        fh.write(data)
    return final


@app.route("/document/upload", methods=["POST"])
def document_upload():
    """Save an uploaded file into the library (txt/md/pdf/docx). Names are sanitized
    and de-duplicated so an upload never escapes the folder or clobbers an existing doc."""
    f = request.files.get("file")
    if not f or not f.filename:
        return jsonify({"error": "no file"}), 400
    ext = os.path.splitext(f.filename)[1].lower()
    if ext not in READABLE_EXTS:
        return jsonify({"error": "unsupported type"}), 400
    name = secure_filename(f.filename) or ("document" + ext)
    if not name.lower().endswith(ext):                   # secure_filename may drop the ext
        name += ext
    try:
        final = _save_doc_bytes(name, f.read())
    except OSError as e:                                  # e.g. library mounted read-only
        print(f"upload save failed: {e}", flush=True)
        return jsonify({"error": "couldn't save (is the library writable?)"}), 500
    return jsonify({"name": final, "title": os.path.splitext(final)[0].replace("_", " ")})


def _url_title(url, title):
    """A filename stem for a fetched URL: its <title> if any, else the last path segment."""
    if title:
        return title
    from urllib.parse import urlparse
    p = urlparse(url)
    base = (p.path.rstrip("/").rsplit("/", 1)[-1] or p.netloc) or "page"
    return os.path.splitext(base)[0] or p.netloc or "page"


def _html_to_text(html_str, url):
    """Extract a page's title and readable text as paragraph blocks (so it reads
    block-by-block). Prefers <article>/<main>; drops nav/scripts/boilerplate."""
    from lxml import html as lxml_html
    doc = lxml_html.fromstring(html_str)
    title = (doc.findtext(".//title") or "").strip()
    for el in doc.xpath("//script|//style|//noscript|//nav|//header|//footer"
                        "|//aside|//form|//svg|//button|//figure"):
        el.drop_tree()
    root = doc.find(".//article")
    if root is None:
        root = doc.find(".//main")
    if root is None:
        root = doc.find(".//body")
    if root is None:
        root = doc
    if not title:
        h1 = root.find(".//h1")
        if h1 is not None:
            title = " ".join((h1.text_content() or "").split())
    blocks = []
    for el in root.iter("h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "blockquote", "pre"):
        txt = " ".join((el.text_content() or "").split())
        if txt:
            blocks.append(txt)
    body = "\n\n".join(blocks)
    title = title or _url_title(url, None)
    if title and not body.lower().startswith(title.lower()):
        body = "# " + title + "\n\n" + body
    return title, body


@app.route("/document/add_url", methods=["POST"])
def document_add_url():
    """Fetch a web page (or a linked PDF / text file) and save it as a document."""
    url = ((request.json or {}).get("url") or "").strip()
    if not url:
        return jsonify({"error": "no url"}), 400
    if not re.match(r"^https?://", url, re.I):
        url = "https://" + url                           # allow a bare domain
    if not re.match(r"^https?://[^/\s]+", url, re.I):
        return jsonify({"error": "invalid url"}), 400
    # A YouTube link becomes a playable video tile, not a scraped text document.
    vid = _youtube_id(url)
    if vid:
        v = _add_youtube(vid, url, _youtube_title(vid, url))
        return jsonify({**v})
    # A direct video-file URL (by extension, or by content-type for extensionless links)
    # becomes a playable tile too — streamed by the browser, never downloaded here.
    if _is_video_file_url(url) or _head_is_video(url):
        v = _add_file_video(url, _url_title(url, None))
        return jsonify({**v})
    # A provider page that only plays in its own viewer (e.g. a Box shared link): embed it.
    emb = _embed_url(url)
    if emb:
        v = _add_embed(url, emb, _page_title(url) or _url_title(url, None))
        return jsonify({**v})
    try:
        # Generic User-Agent — never leak the user's identity to the fetched site.
        r = requests.get(url, timeout=20, allow_redirects=True,
                         headers={"User-Agent": "Miles/1.0 (document reader)"})
        r.raise_for_status()
    except Exception as e:                               # noqa: BLE001
        print(f"add_url fetch failed: {e}", flush=True)
        return jsonify({"error": "couldn't fetch that URL"}), 502
    if len(r.content) > app.config["MAX_CONTENT_LENGTH"]:
        return jsonify({"error": "page too large"}), 413
    ctype = (r.headers.get("Content-Type") or "").lower()
    path_lower = url.split("?", 1)[0].lower()
    if ctype.startswith("video/"):                       # a video after all — play, don't save
        return jsonify({**_add_file_video(url, _url_title(url, None))})
    if "pdf" in ctype or path_lower.endswith(".pdf"):
        kind, data, title = ".pdf", r.content, _url_title(url, None)
    elif "html" in ctype or "<html" in (r.text[:2000].lower()):
        title, text = _html_to_text(r.text, url)
        kind, data = ".md", text.encode("utf-8")
    else:                                                # treat anything else as plain text
        kind, data, title = ".txt", r.content, _url_title(url, None)
    if not data.strip():
        return jsonify({"error": "no readable text found"}), 422
    name = (secure_filename(title) or "page")
    if not name.lower().endswith(kind):
        name += kind
    try:
        final = _save_doc_bytes(name, data)
    except OSError as e:                                  # e.g. library mounted read-only
        print(f"add_url save failed: {e}", flush=True)
        return jsonify({"error": "couldn't save (is the library writable?)"}), 500
    _set_source(final, url)
    return jsonify({"name": final, "title": os.path.splitext(final)[0].replace("_", " "), "source": url})


@app.route("/document/delete", methods=["POST"])
def document_delete():
    """Remove a document from the library. It's moved to documents/.trash (recoverable),
    not hard-deleted."""
    name = (request.json or {}).get("name") or ""
    if name.startswith(("yt:", "vid:")):                 # a video entry, not a file
        ok = _remove_video(name)
        _clear_folder(name)
        _set_archive(name, False)
        return jsonify({"ok": ok})
    path = _safe_doc_path(name)
    if not path:
        return jsonify({"error": "not found"}), 404
    trash = os.path.join(DOCS_DIR, ".trash")
    os.makedirs(trash, exist_ok=True)
    base = os.path.basename(path)
    root, e = os.path.splitext(base)
    dest, i = os.path.join(trash, base), 1
    while os.path.exists(dest):
        dest = os.path.join(trash, f"{root} ({i}){e}")
        i += 1
    os.replace(path, dest)
    _clear_source(os.path.basename(path))
    _set_notemode(os.path.basename(path), False)
    _clear_folder(os.path.basename(path))
    _set_archive(os.path.basename(path), False)
    return jsonify({"ok": True})


@app.route("/document/file")
def document_file():
    """Serve a document's raw bytes as a download (used by the tile's download link)."""
    path = _safe_doc_path(request.args.get("name") or "")
    if not path:
        return jsonify({"error": "not found"}), 404
    return send_from_directory(DOCS_DIR, os.path.basename(path), as_attachment=True)


@app.route("/cert")
def download_cert():
    """Download the self-signed cert so a phone can install + trust it (no more warning,
    and a reliable secure context for the microphone)."""
    cert = os.path.join(HERE, "cert.pem")
    if not os.path.exists(cert):
        return jsonify({"error": "no cert (running over http?)"}), 404
    return send_file(cert, as_attachment=True, download_name="miles-cert.pem",
                     mimetype="application/x-x509-ca-cert")


@app.route("/document/notemode", methods=["POST"])
def document_notemode():
    """Turn 'ask for notes after each paragraph' on/off for one document."""
    body = request.json or {}
    doc = match_document(body.get("name") or body.get("title") or "")
    if not doc:
        return jsonify({"error": "not found"}), 404
    on = _set_notemode(doc["name"], bool(body.get("on")))
    return jsonify({"name": doc["name"], "notemode": on})


@app.route("/document/folder", methods=["POST"])
def document_folder():
    """File a document or video under a folder (blank folder = Unfiled). The tile sends
    the exact item key (filename or yt:/vid:), so match on that, not a spoken title."""
    body = request.json or {}
    name = body.get("name") or ""
    if name.startswith(("yt:", "vid:")):                 # a video entry
        if not any(_video_key(v) == name for v in _load_videos()):
            return jsonify({"error": "not found"}), 404
    elif not _safe_doc_path(name):                       # a real file
        return jsonify({"error": "not found"}), 404
    folder = _set_folder(name, body.get("folder"))
    return jsonify({"name": name, "folder": folder})


@app.route("/document/archive", methods=["POST"])
def document_archive():
    """Archive a document/video (hidden from All and every folder, kept in Archive) or
    restore it. The tile sends the exact item key (filename or yt:/vid:)."""
    body = request.json or {}
    name = body.get("name") or ""
    if name.startswith(("yt:", "vid:")):
        if not any(_video_key(v) == name for v in _load_videos()):
            return jsonify({"error": "not found"}), 404
    elif not _safe_doc_path(name):
        return jsonify({"error": "not found"}), 404
    archived = _set_archive(name, bool(body.get("on", True)))
    return jsonify({"name": name, "archived": archived})


@app.route("/folder/create", methods=["POST"])
def folder_create():
    """Create an (initially empty) folder so it can be chosen before anything is in it."""
    name = ((request.json or {}).get("name") or "").strip()
    if not name:
        return jsonify({"error": "empty name"}), 400
    _add_folder_name(name)
    return jsonify({"folders": _all_folders()})


@app.route("/folder/delete", methods=["POST"])
def folder_delete():
    """Remove a folder; its items become Unfiled (nothing is deleted)."""
    name = ((request.json or {}).get("name") or "").strip()
    _remove_folder_name(name)
    return jsonify({"folders": _all_folders()})


def _notes_file_for(arg):
    """Resolve a /note name argument to a notes file path (shared file for the sentinel,
    else the matched document's per-doc file)."""
    if arg == GLOBAL_NOTES_NAME:
        return GLOBAL_NOTES_FILE
    doc = match_document(arg)
    return _notes_path(doc["name"] if doc else arg)


def _parse_note_blocks(text):
    """Split a notes file into (title_header, [note_blocks]). A note block runs from a
    '## ' heading line up to (but not including) the next '## ' or EOF; the leading
    '# ...' title and any blank lines before the first note are the header."""
    header, blocks, cur = "", [], None
    for ln in text.splitlines(keepends=True):
        if ln.startswith("## "):
            if cur is not None:
                blocks.append(cur)
            cur = ln
        elif cur is None:                                # still in the header/preamble
            header += ln
        else:
            cur += ln
    if cur is not None:
        blocks.append(cur)
    return header, blocks


def _note_items(path):
    """Parse a notes file into display items: [{index, heading, context, text}]."""
    try:
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
    except OSError:
        return []
    _, blocks = _parse_note_blocks(text)
    items = []
    for i, b in enumerate(blocks):
        lines = b.splitlines()
        heading = lines[0][3:].strip() if lines else ""  # drop the '## '
        context, body = "", []
        for ln in lines[1:]:
            if ln.startswith("> ") and not body and not context:
                context = ln[2:].strip()
            else:
                body.append(ln)
        items.append({"index": i, "heading": heading, "context": context,
                      "text": "\n".join(body).strip()})
    return items


def _delete_note_block(path, index):
    """Remove the note at `index` and rewrite the file (deleting it if no notes remain).
    Returns True if a note was removed."""
    with open(path, encoding="utf-8") as fh:
        header, blocks = _parse_note_blocks(fh.read())
    if index < 0 or index >= len(blocks):
        return False
    del blocks[index]
    if blocks:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(header + "".join(blocks))
    else:
        os.remove(path)                                  # last note gone — clear the file
    return True


@app.route("/note", methods=["GET"])
def get_note():
    """Return saved notes (full text + parsed items), or download them, or 404 if none.
    name=__global__ returns the shared notes file."""
    arg = request.args.get("name") or ""
    path = _notes_file_for(arg)
    if not os.path.isfile(path):
        return jsonify({"error": "no notes"}), 404
    if request.args.get("download"):
        return send_from_directory(NOTES_DIR, os.path.basename(path), as_attachment=True)
    with open(path, encoding="utf-8") as fh:
        return jsonify({"text": fh.read(), "file": os.path.basename(path),
                        "items": _note_items(path)})


@app.route("/note/delete", methods=["POST"])
def note_delete():
    """Delete one note (by index) from a notes file; works for the shared or a per-doc file."""
    body = request.json or {}
    try:
        index = int(body.get("index"))
    except (TypeError, ValueError):
        return jsonify({"error": "bad index"}), 400
    path = _notes_file_for(body.get("name") or "")
    if not os.path.isfile(path):
        return jsonify({"error": "no notes"}), 404
    if not _delete_note_block(path, index):
        return jsonify({"error": "note not found"}), 404
    return jsonify({"ok": True, "items": _note_items(path)})


@app.route("/note", methods=["POST"])
def add_note():
    """Append a spoken note to the document's plain notes file (notes/<stem>.md)."""
    body = request.json or {}
    note = (body.get("note") or "").strip()
    if not note:
        return jsonify({"error": "empty note"}), 400
    doc = match_document(body.get("name") or body.get("title") or "")
    title = (doc["title"] if doc else (body.get("title") or "document"))
    doc_name = doc["name"] if doc else (body.get("name") or "document")
    near = (body.get("block_text") or "").strip().replace("\n", " ")
    if len(near) > 90:
        near = near[:90].rsplit(" ", 1)[0] + "…"
    stamp = time.strftime("%Y-%m-%d %H:%M")
    glob = _global_notes_on()
    # Global mode: one shared file, each note headed by the document name + timestamp.
    # Per-document mode: one file per doc, each note headed by the timestamp.
    path = GLOBAL_NOTES_FILE if glob else _notes_path(doc_name)
    try:
        os.makedirs(NOTES_DIR, exist_ok=True)
        new = not os.path.exists(path)
        with open(path, "a", encoding="utf-8") as fh:
            if new:
                fh.write("# Notes\n\n" if glob else f"# Notes — {title}\n\n")
            fh.write(f"## {title} — {stamp}\n" if glob else f"## {stamp}\n")
            if near:
                fh.write(f"> {near}\n\n")
            fh.write(note + "\n\n")
    except Exception as e:                               # noqa: BLE001
        print(f"note save failed: {e}", flush=True)
        return jsonify({"error": "couldn't save note"}), 500
    return jsonify({"ok": True, "file": os.path.basename(path), "global": glob})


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
                                  "notemode": doc["name"] in _notemode_set(),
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


def _san_entries():
    """Names/addresses the self-signed cert should cover: localhost, loopback, this
    machine's hostname (+ .local for iOS/Bonjour), and the current LAN IP — so a phone
    reaching https://<lan-ip>:port doesn't hit a hard cert-mismatch failure."""
    import socket
    from cryptography import x509
    import ipaddress
    entries = [x509.DNSName("localhost"),
               x509.IPAddress(ipaddress.ip_address("127.0.0.1")),
               x509.IPAddress(ipaddress.ip_address("::1"))]
    try:
        host = socket.gethostname()
        if host:
            entries.append(x509.DNSName(host))
            if not host.endswith(".local"):
                entries.append(x509.DNSName(host + ".local"))
    except Exception:                                    # noqa: BLE001
        pass
    ip = _lan_ip()
    if ip:
        try: entries.append(x509.IPAddress(ipaddress.ip_address(ip)))
        except Exception: pass                           # noqa: BLE001
    return entries


def _cert_covers(cert_path, want_ip):
    """True if the stored cert already lists want_ip in its SAN (so we can reuse it)."""
    if not want_ip:
        return True
    try:
        from cryptography import x509
        import ipaddress
        crt = x509.load_pem_x509_certificate(open(cert_path, "rb").read())
        san = crt.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
        return ipaddress.ip_address(want_ip) in san.get_values_for_type(x509.IPAddress)
    except Exception:                                    # noqa: BLE001
        return False


def _ssl_context():
    """TLS context for HTTPS. Uses a real cert if ssl_cert/ssl_key are configured,
    otherwise a self-signed cert (regenerated when the LAN IP it must cover changes)."""
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    if SSL_CERT and SSL_KEY and os.path.exists(SSL_CERT) and os.path.exists(SSL_KEY):
        ctx.load_cert_chain(SSL_CERT, SSL_KEY)           # user-supplied real cert
        return ctx
    cert = os.path.join(HERE, "cert.pem")
    key = os.path.join(HERE, "key.pem")
    have = os.path.exists(cert) and os.path.exists(key)
    if not have or not _cert_covers(cert, _lan_ip()):    # (re)generate to cover this LAN IP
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
               .add_extension(x509.SubjectAlternativeName(_san_entries()), False)
               .sign(k, hashes.SHA256()))
        with open(key, "wb") as f:
            f.write(k.private_bytes(serialization.Encoding.PEM,
                    serialization.PrivateFormat.TraditionalOpenSSL,
                    serialization.NoEncryption()))
        with open(cert, "wb") as f:
            f.write(crt.public_bytes(serialization.Encoding.PEM))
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
    scheme = "http" if (os.environ.get("MILES_HTTP") or not HTTPS) else "https"
    own_cert = bool(SSL_CERT and SSL_KEY and os.path.exists(SSL_CERT) and os.path.exists(SSL_KEY))
    os.makedirs(DOCS_DIR, exist_ok=True)

    note = "" if scheme == "http" else ("  (own cert)" if own_cert
                                        else "  (self-signed cert; accept the warning)")
    print(f"{NAME}: {scheme}://{host}:{port}{note}")
    # When bound to all interfaces, show the address a phone on the same Wi-Fi uses.
    if host in ("0.0.0.0", "::"):
        ip = _lan_ip()
        if ip:
            print(f"{NAME}: on your network at {scheme}://{ip}:{port}")
        if scheme == "https" and not own_cert and ip:
            print(f"{NAME}: on the phone, accept the warning — or install the cert once "
                  f"from https://{ip}:{port}/cert (then trust it in Settings) for no warnings.")

    if scheme == "http":
        app.run(host=host, port=port, threaded=True)
    else:
        app.run(host=host, port=port, threaded=True, ssl_context=_ssl_context())


if __name__ == "__main__":
    main()
