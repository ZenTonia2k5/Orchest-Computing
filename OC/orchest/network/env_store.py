"""
Manages user-configured API & HuggingFace tokens persisted in a local `.env` file
(`OC/.env` by default, or `ORCHEST_ENV_FILE`), updating `os.environ` immediately.
"""

import os
from typing import Any, Dict, Optional

OC_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ENV_FILE_OVERRIDE = "ORCHEST_ENV_FILE"
MIN_DASHBOARD_TOKEN_LEN = 16

EXTERNAL_PROVIDER_KEYS = {
    "gemini": "GEMINI_API_KEY",
    "openai": "OPENAI_API_KEY",
    "claude": "ANTHROPIC_API_KEY",
}


def get_env_file_path() -> str:
    custom = os.environ.get(ENV_FILE_OVERRIDE, "").strip()
    if custom:
        return os.path.abspath(custom)
    return os.path.join(OC_ROOT, ".env")


def _parse_env_lines(path: str) -> Dict[str, str]:
    values: Dict[str, str] = {}
    if not os.path.isfile(path):
        return values
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k:
                values[k] = v
    return values


def load_env_file(path: Optional[str] = None) -> Dict[str, str]:
    target = path or get_env_file_path()
    parsed = _parse_env_lines(target)
    for k, v in parsed.items():
        if v and k not in os.environ:
            os.environ[k] = v
    if parsed.get("HF_TOKEN") and "HUGGING_FACE_HUB_TOKEN" not in os.environ:
        os.environ["HUGGING_FACE_HUB_TOKEN"] = parsed["HF_TOKEN"]
    return parsed


def _write_env_file(path: str, values: Dict[str, str]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    lines = ["# Orchest Computing local environment tokens (auto-managed)\n"]
    for k, v in sorted(values.items()):
        if v:
            safe_v = v.replace("\n", "").replace("\r", "")
            lines.append(f'{k}="{safe_v}"\n')
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(lines)
    try:
        os.chmod(path, 0o600)
    except Exception:
        pass


def mask_secret(val: Optional[str]) -> Optional[str]:
    if not val:
        return None
    if len(val) <= 8:
        return "•" * len(val)
    return f"{val[:4]}••••{val[-4:]}"


def get_token_status(path: Optional[str] = None) -> Dict[str, Any]:
    target = path or get_env_file_path()
    hf = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""
    dash = os.environ.get("ORCHEST_DASHBOARD_TOKEN") or ""
    gemini = os.environ.get("GEMINI_API_KEY") or ""
    openai = os.environ.get("OPENAI_API_KEY") or ""
    claude = os.environ.get("ANTHROPIC_API_KEY") or ""
    return {
        "env_path": target,
        "hf_token_set": bool(hf.strip()),
        "hf_token_masked": mask_secret(hf.strip()),
        "dashboard_token_set": bool(dash.strip()),
        "dashboard_token_masked": mask_secret(dash.strip()),
        "dashboard_token_valid": len(dash.strip()) >= MIN_DASHBOARD_TOKEN_LEN,
        "gemini_key_set": bool(gemini.strip()),
        "gemini_key_masked": mask_secret(gemini.strip()),
        "openai_key_set": bool(openai.strip()),
        "openai_key_masked": mask_secret(openai.strip()),
        "claude_key_set": bool(claude.strip()),
        "claude_key_masked": mask_secret(claude.strip()),
    }


def save_env_tokens(
    hf_token: Optional[str] = None,
    dashboard_token: Optional[str] = None,
    gemini_key: Optional[str] = None,
    openai_key: Optional[str] = None,
    claude_key: Optional[str] = None,
    clear_hf: bool = False,
    clear_dashboard: bool = False,
    clear_gemini: bool = False,
    clear_openai: bool = False,
    clear_claude: bool = False,
    path: Optional[str] = None,
) -> Dict[str, Any]:
    target = path or get_env_file_path()
    values = _parse_env_lines(target)

    if clear_hf:
        values.pop("HF_TOKEN", None)
        values.pop("HUGGING_FACE_HUB_TOKEN", None)
        os.environ.pop("HF_TOKEN", None)
        os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)
    elif hf_token is not None and hf_token.strip():
        clean_hf = hf_token.strip()
        values["HF_TOKEN"] = clean_hf
        values["HUGGING_FACE_HUB_TOKEN"] = clean_hf
        os.environ["HF_TOKEN"] = clean_hf
        os.environ["HUGGING_FACE_HUB_TOKEN"] = clean_hf

    if clear_dashboard:
        values.pop("ORCHEST_DASHBOARD_TOKEN", None)
        os.environ.pop("ORCHEST_DASHBOARD_TOKEN", None)
    elif dashboard_token is not None and dashboard_token.strip():
        clean_dash = dashboard_token.strip()
        if len(clean_dash) < MIN_DASHBOARD_TOKEN_LEN:
            raise ValueError(
                f"ORCHEST_DASHBOARD_TOKEN must be at least {MIN_DASHBOARD_TOKEN_LEN} characters."
            )
        values["ORCHEST_DASHBOARD_TOKEN"] = clean_dash
        os.environ["ORCHEST_DASHBOARD_TOKEN"] = clean_dash

    for env_key, raw_val, do_clear in (
        ("GEMINI_API_KEY", gemini_key, clear_gemini),
        ("OPENAI_API_KEY", openai_key, clear_openai),
        ("ANTHROPIC_API_KEY", claude_key, clear_claude),
    ):
        if do_clear:
            values.pop(env_key, None)
            os.environ.pop(env_key, None)
        elif raw_val is not None and raw_val.strip():
            clean_v = raw_val.strip()
            values[env_key] = clean_v
            os.environ[env_key] = clean_v

    _write_env_file(target, values)
    return get_token_status(target)
