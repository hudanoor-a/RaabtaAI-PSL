"""Optional Urdu text-to-speech, through a separate adapter.

Pipeline position: inference.py, after an ACCEPTED result only. Recognition and translation never depend on it.
Only the final verified Urdu text is passed to a provider — never video, landmarks or any signer data.

Providers (configuration `provider`):
  none     (default) no speech
  gtts     Google Translate TTS via the optional `gtts` package; REQUIRES INTERNET ACCESS; no paid credentials
  command  a local command template, e.g. "espeak-ng -v ur -w {output_file} {text}" (offline if the tool is installed)
Any failure returns a text-only result with the error, never an exception.
"""

from __future__ import annotations

import shlex
import subprocess
from pathlib import Path


def synthesise_urdu_speech(text: str, output_file: str | Path, provider: str = "none", command_template: str | None = None) -> dict:
    output_file = Path(output_file)
    if provider == "none":
        return {"speech_generated": False, "reason": "speech provider is none"}
    try:
        if provider == "gtts":
            from gtts import gTTS
            gTTS(text=text, lang="ur").save(str(output_file))
        elif provider == "command":
            if not command_template:
                return {"speech_generated": False, "reason": "command provider needs command_template"}
            arguments = [part.format(text=text, output_file=str(output_file)) for part in shlex.split(command_template)]
            subprocess.run(arguments, check=True, capture_output=True, timeout=60)
        else:
            return {"speech_generated": False, "reason": f"unknown provider {provider!r}"}
    except Exception as error:  # noqa: BLE001 - speech is optional: report and fall back to text only
        return {"speech_generated": False, "reason": f"{provider} failed: {type(error).__name__}: {error}"}
    return {"speech_generated": output_file.exists(), "audio_file": str(output_file), "provider": provider,
            "network_required": provider == "gtts"}
