"""Minimal NCBI E-utilities client used by the harvesting scripts (standard library only).

Set ``NCBI_API_KEY`` in the environment to raise the request rate from 3 to 10 per second, and
``NCBI_EMAIL`` if NCBI should be able to contact you; neither is required.
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

EUTILS_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
MAX_ATTEMPTS = 5

_last_request = 0.0


def eutils_get(endpoint: str, params: dict[str, str | int]) -> str | None:
    """Calls one E-utilities endpoint (e.g. ``efetch.fcgi``); returns the response text, or None on failure."""
    global _last_request
    query = dict(params)
    api_key = os.environ.get("NCBI_API_KEY", "")
    if api_key:
        query["api_key"] = api_key
    if os.environ.get("NCBI_EMAIL"):
        query["email"] = os.environ["NCBI_EMAIL"]
    min_interval = 0.1 if api_key else 0.34
    data = urllib.parse.urlencode(query).encode("ascii")

    error: Exception | None = None
    for attempt in range(MAX_ATTEMPTS):
        time.sleep(max(0.0, min_interval - (time.monotonic() - _last_request)))
        _last_request = time.monotonic()
        try:
            # POST: long UID lists exceed the GET URL limit.
            with urllib.request.urlopen(f"{EUTILS_BASE}/{endpoint}", data=data, timeout=120) as res:
                return res.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as e:
            error = e
            if e.code != 429 and e.code < 500:
                break
        except OSError as e:
            error = e
        time.sleep(2.0**attempt)
    # Report the error type/status only: the request may carry an API key.
    print(f"{endpoint} failed: {type(error).__name__} {getattr(error, 'code', '')}", file=sys.stderr)
    return None


def efetch(db: str, db_id: str | int, retmode: str = "text", rettype: str = "fasta") -> str | None:
    """Fetches one or more comma-separated records."""
    return eutils_get("efetch.fcgi", {"db": db, "id": str(db_id), "rettype": rettype, "retmode": retmode})


def esearch(db: str, term: str, retmax: int = 20) -> tuple[list[str], int]:
    """Runs an Entrez query; returns the UIDs and the total number of hits."""
    text = eutils_get("esearch.fcgi", {"db": db, "term": term, "retmode": "json", "retmax": retmax})
    if not text:
        return [], 0
    try:
        result = json.loads(text).get("esearchresult", {})
        return result.get("idlist", []), int(result.get("count", 0))
    except ValueError as e:
        print(f"esearch parse error: {e}", file=sys.stderr)
        return [], 0
