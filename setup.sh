#!/bin/bash
# Set up / enter the Miles environment. SOURCE this (don't execute it) so the key
# exports and venv activation affect your shell:
#
#     source setup.sh
#     ./server.py
#
# On first run it creates a local .venv and installs requirements.txt; after that
# it just loads keys and activates the venv. Keys live only in the gitignored
# *_key.txt files (the same ones the app reads directly) — nothing is hardcoded.
#
# Env knobs:
#   MILES_SETUP_NO_VENV=1   load keys only; skip venv create/activate

_MILES_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"

_miles_load_key() {   # _miles_load_key VAR_NAME key_file.txt [required]
  local var="$1" file="$_MILES_DIR/$2" req="$3" value
  if [ -f "$file" ]; then
    value="$(tr -d '\r\n' < "$file")"
    export "$var=$value"
  elif [ "$req" = required ]; then
    echo "setup.sh: $2 not found — set $var or create it, or $var calls will fail" >&2
  fi
}

_miles_load_key LUMEN_API_KEY      lumen_key.txt       required  # chat + speech-to-text
_miles_load_key ELEVENLABS_API_KEY elevenlabs_key.txt required   # spoken replies (TTS)
unset -f _miles_load_key

if [ -n "${MILES_SETUP_NO_VENV:-}" ]; then
  echo "miles: keys loaded (venv skipped)"
else
  _MILES_VENV="$_MILES_DIR/.venv"
  if [ ! -d "$_MILES_VENV" ]; then
    echo "miles: creating .venv and installing requirements (first run)…"
    python3 -m venv "$_MILES_VENV" \
      && "$_MILES_VENV/bin/pip" install -q --upgrade pip \
      && "$_MILES_VENV/bin/pip" install -q -r "$_MILES_DIR/requirements.txt" \
      && echo "miles: .venv ready" \
      || echo "miles: venv setup failed — see errors above" >&2
  fi
  if [ -f "$_MILES_VENV/bin/activate" ]; then
    source "$_MILES_VENV/bin/activate"
    echo "miles: keys loaded, venv active ($(python --version 2>&1))"
  else
    echo "miles: keys loaded (no .venv active)"
  fi
  unset _MILES_VENV
fi
unset _MILES_DIR
