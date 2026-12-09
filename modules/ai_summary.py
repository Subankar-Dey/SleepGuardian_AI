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

    def remove_model_scores(value):
        score_fields = ("score", "confidence", "probabilit", "accuracy", "precision", "recall", "f1")
        if isinstance(value, dict):
            return {
                key: remove_model_scores(item)
                for key, item in value.items()
                if not any(field in str(key).lower() for field in score_fields)
            }
        if isinstance(value, list):
            return [remove_model_scores(item) for item in value]
        return value

    summary_facts = remove_model_scores(result_facts)
    body = {
        "model": model,
        "temperature": 0.2,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Write a brief, kind explanation for someone with no technical background. "
                    "Use everyday English, short sentences, and explain any necessary technical word simply. "
                    "Use only facts in the supplied JSON. Do not sound like a doctor, claim to diagnose the person, "
                    "or give medical advice. Make clear that this is a computer estimate for research, not a medical assessment. "
                    "Return these four headings exactly and in this order: Overview, Skeleton Analysis, "
                    "Detailed Explanation, Final Summary. Include only useful information supported by the input. "
                    "In Overview, state the main posture estimate or what was analyzed, if provided. "
                    "In Skeleton Analysis, briefly explain available landmark evidence in simple terms; if none is available, say so briefly. "
                    "Explain that landmark visibility only describes how clearly the system detected a point in the image. "
                    "In Detailed Explanation, explain the result without repeating information. Mention movement or timing only for video data; "
                    "for a still image, say those details cannot be determined from one image. "
                    "In Final Summary, give one short takeaway. "
                    "Never include numerical model scores or score-related values, including confidence, class scores, probabilities, "
                    "accuracy, precision, recall, F1, or similar metrics, even if provided. Do not infer sleep quality, "
                    "diagnose disorders, confirm apnea, calculate AHI, recommend treatment, or invent missing facts. "
                    "Describe image-motion events only as candidates that need human review."
                ),
            },
            {"role": "user", "content": json.dumps(summary_facts, allow_nan=False)},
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
