"""Optional live cricket score adapter using CricAPI (free tier key via CRICAPI_KEY in .env).

Gracefully returns None / empty list when CRICAPI_KEY is not configured so manual mode always works.
"""
import os
import requests

_BASE_URL = "https://api.cricapi.com/v1"


def get_api_key() -> str | None:
    key = os.getenv("CRICAPI_KEY", "").strip()
    if key:
        return key
    try:
        import streamlit as st
        if "CRICAPI_KEY" in st.secrets:
            return str(st.secrets["CRICAPI_KEY"]).strip() or None
    except Exception:
        pass
    return None


def fetch_current_ipl_matches(timeout: int = 6) -> list[dict]:
    """Fetch currently active/recent matches from CricAPI (filtered for T20/IPL if present)."""
    api_key = get_api_key()
    if not api_key:
        return []
    try:
        r = requests.get(f"{_BASE_URL}/currentMatches", params={"apikey": api_key, "offset": 0}, timeout=timeout)
        r.raise_for_status()
        payload = r.json()
        if payload.get("status") != "success":
            return []
        matches = payload.get("data", []) or []
        results = []
        for m in matches:
            name = str(m.get("name", ""))
            mtype = str(m.get("matchType", "")).lower()
            if mtype != "t20" and "ipl" not in name.lower():
                continue
            results.append({
                "id": m.get("id"),
                "name": name,
                "status": m.get("status", ""),
                "venue": m.get("venue", ""),
                "teams": m.get("teams", []),
                "score": m.get("score", []),
                "matchStarted": bool(m.get("matchStarted")),
                "matchEnded": bool(m.get("matchEnded")),
            })
        return results
    except Exception:
        return []
