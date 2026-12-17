"""Local assistant settings: validated edits, atomic persistence and runtime refresh."""
from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Mapping
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import set_key

from src.agent import llm_factory
from src.agent.llm_factory import LLMConfigurationError, load_llm_settings


# Only these keys are written by the form; other lines of .env (an old workflow switch included) are kept.
CONFIG_KEYS = ("LLM_PROVIDER", "LLM_MODEL", "LLM_API_KEY", "LLM_BASE_URL", "LLM_TEMPERATURE")
BETA_TEST_KEY = "BETA_TEST_CONVERSATION_ENABLED"
ASSESSMENT_DIALOGUE_KEY = "ASSESSMENT_SHOW_INTERNAL_DIALOGUE"


def configuration_values() -> dict[str, str]:
    llm_factory.load_dotenv(dotenv_path=llm_factory.ENV_PATH, override=False)
    return {key: os.environ.get(key, "") for key in CONFIG_KEYS}


def beta_test_conversation_enabled() -> bool:
    """Debug panels of the assistant page are shown only for the exact value `true`."""
    llm_factory.load_dotenv(dotenv_path=llm_factory.ENV_PATH, override=False)
    return os.environ.get(BETA_TEST_KEY) == "true"


def assessment_dialogue_shown() -> bool:
    """The Statistical Assessment's internal dialogue (the questions to the chat and its answers, after the confirmation
    of Define) is shown only for the value `true`, in any case; absent, empty, `false` or any other value hides it. Only
    the drawing of the page: the messages stay in the session, the models receive the same."""
    llm_factory.load_dotenv(dotenv_path=llm_factory.ENV_PATH, override=False)
    return os.environ.get(ASSESSMENT_DIALOGUE_KEY, "").strip().lower() == "true"


def write_env_values(path: Path, values: Mapping[str, str]) -> None:
    """Replace only approved keys, preserving other settings; commit the whole edit once."""
    if any(key not in CONFIG_KEYS for key in values):
        raise LLMConfigurationError("Configuration variable not allowed.")
    if path.is_symlink():
        raise LLMConfigurationError("The .env file must be a local file, not a link.")
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(prefix=".env.", suffix=".tmp", dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
        if path.exists():
            shutil.copyfile(path, temporary)
        for key, value in values.items():
            set_key(temporary, key, value, quote_mode="always")
        if path.exists():
            shutil.copymode(path, temporary)
        os.replace(temporary, path)
    except OSError:
        raise LLMConfigurationError("Unable to save .env. Check the permissions of the project folder.") from None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def save_configuration(
    values: Mapping[str, str], *, api_key_action: str = "keep", new_api_key: str = "", path: Path | None = None,
) -> dict[str, str]:
    """Validate before writing, then apply saved values to this application's environment."""
    current = configuration_values()
    updated = {key: str(values.get(key, current[key])).strip() for key in CONFIG_KEYS}
    if api_key_action == "keep":
        updated["LLM_API_KEY"] = current["LLM_API_KEY"]
    elif api_key_action == "replace":
        if not new_api_key.strip():
            raise LLMConfigurationError("Enter the new API key or choose to keep the current one.")
        updated["LLM_API_KEY"] = new_api_key.strip()
    elif api_key_action == "remove":
        updated["LLM_API_KEY"] = ""
    else:
        raise LLMConfigurationError("Invalid API key choice.")
    if any(any(character in value for character in "\r\n\0") for value in updated.values()):
        raise LLMConfigurationError("Configuration fields must occupy a single line.")
    settings = load_llm_settings(updated)
    updated["LLM_PROVIDER"] = settings.provider
    if settings.base_url:
        try:
            parsed = urlsplit(settings.base_url)
            valid = parsed.scheme in {"http", "https"} and bool(parsed.hostname) and parsed.port != 0
        except ValueError:
            valid = False
        if not valid:
            raise LLMConfigurationError("LLM_BASE_URL must be a valid http or https URL.")
    write_env_values(path or llm_factory.ENV_PATH, updated)
    os.environ.update(updated)
    return updated
