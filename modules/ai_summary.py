"""Optional, privacy-conscious plain-language summaries of model outputs."""
from __future__ import annotations

import json
import os
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


SUMMARY_NOTICE = (
    "AI-generated explanation of research-model output. This is not a medical assessment."
)


def _dotenv_setting(name: str) -> str:
    env_path = Path(__file__).resolve().parents[1] / ".env"
    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:].lstrip()
            key, separator, env_value = line.partition("=")
            if not separator or key.strip() != name:
                continue
            env_value = env_value.strip()
            if len(env_value) >= 2 and env_value[0] == env_value[-1] and env_value[0] in ("'", '"'):
                env_value = env_value[1:-1]
            else:
                env_value = env_value.split(" #", 1)[0].rstrip()
            return env_value
    except OSError:
        pass
    return ""


def _setting(name: str, default: str = "") -> str:
    value = os.getenv(name, "")
    if value:
        return value

    value = _dotenv_setting(name)
    if value:
        return value

    project_root = Path(__file__).resolve().parents[1]
    secret_files = (
        project_root / ".streamlit" / "secrets.toml",
        Path.home() / ".streamlit" / "secrets.toml",
    )
    if any(path.is_file() for path in secret_files):
        try:
            import streamlit as st

            value = st.secrets.get(name, "")
            if value:
                return str(value)
        except Exception:
            pass
    return default


def generate_summary(result_facts: dict) -> str:
    """Send only caller-prepared structured facts to an OpenAI-compatible API."""
    api_key = _setting("AI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "AI summaries need a provider key. Add AI_API_KEY=your-key to the project .env file, "
            "then click Generate plain-language summary again. Environment variables and "
            "Streamlit secrets are also supported; all analysis results remain available."
        )

    base_url = _setting("AI_API_BASE_URL", "https://api.openai.com/v1/chat/completions").rstrip("/")
    if not base_url.endswith("/chat/completions"):
        base_url += "/chat/completions"
    model = _setting("AI_MODEL", "gpt-4o-mini")
    body = {
        "model": model,
        "temperature": 0.2,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Explain the supplied research-model output to a beginner using only the supplied JSON facts. "
                    "Return these seven headings exactly and in this order: Overview, Key Findings, "
                    "Skeleton Analysis, Detailed Explanation, Step-by-Step Interpretation, "
                    "Important Observations, Final Summary. Under each heading, use short, clear language. "
                    "Explain that visibility is a model landmark quality indicator, not a medical measurement. "
                    "List only provided landmark names and counts. Coordinates or anatomical alignment "
                    "measurements are unavailable unless explicitly present in the input. "
                    "Do not infer sleep quality, diagnose disorders, confirm apnea, calculate AHI, "
                    "recommend treatment, or invent missing measurements. Describe event scores as "
                    "video-derived candidates that need human review. For still images, state that "
                    "movement, respiratory-motion, duration, and transition results cannot be determined. "
                    "Under Final Summary, include one concise research takeaway grounded only in the supplied facts. "
                    "For video, summarize the observed posture counts, transitions, and review-candidate counts when present. "
                    "For a still image, describe only the frame estimate and state that night-level sleep quality cannot be determined. "
                    "Never label sleep or a night good or bad. Mention missing data and state that this is not a medical assessment."
                ),
            },
            {"role": "user", "content": json.dumps(result_facts, allow_nan=False)},
        ],
    }
    request = Request(
        base_url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=30) as response:
            parsed = json.loads(response.read().decode("utf-8"))
        content = parsed["choices"][0]["message"]["content"]
        if isinstance(content, list):
            content = "\n".join(
                part["text"] for part in content
                if isinstance(part, dict) and isinstance(part.get("text"), str)
            )
    except HTTPError as exc:
        messages = {
            400: "The AI provider rejected the request. Check the configured model and endpoint.",
            401: "The AI provider rejected the API key. Check AI_API_KEY in the server configuration.",
            403: "The API key does not have access to this AI model or service.",
            404: "The configured AI endpoint or model was not found. Check AI_API_BASE_URL and AI_MODEL.",
            408: "The AI provider timed out. Retry the summary request.",
            429: "The AI provider rate limit or quota was reached. Retry later or check provider billing/quota.",
        }
        detail = messages.get(exc.code, f"The AI provider returned HTTP {exc.code}.")
        try:
            provider_error = json.loads(exc.read(4096).decode("utf-8", errors="replace"))
            provider_message = provider_error.get("error", {}).get("message")
            if isinstance(provider_message, str) and provider_message.strip():
                detail += " Provider detail: " + provider_message.strip()[:240]
        except (ValueError, AttributeError, TypeError):
            pass
        raise RuntimeError(detail + " Analysis and exports are still available.") from exc
    except (TimeoutError, URLError, OSError) as exc:
        raise RuntimeError(
            "Could not connect to the configured AI provider. Check internet access, "
            "AI_API_BASE_URL, and try again. Analysis and exports are still available."
        ) from exc
    except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            "The AI provider returned an invalid response. Check AI_API_BASE_URL and AI_MODEL. "
            "Analysis and exports are still available."
        ) from exc
    except Exception as exc:
        raise RuntimeError(
            f"AI summary request failed ({type(exc).__name__}). Check the server configuration and retry. "
            "Analysis and exports are still available."
        ) from exc
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError("The AI service returned an empty summary. Analysis and exports are still available.")
    return content.strip()
