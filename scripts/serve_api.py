"""Minimal HTTP server for a model package: the app sends MediaPipe Holistic values for one clip, gets the sentence back.

Optional: needs `pip install fastapi uvicorn`. The model is loaded once when the server starts. One clip (one
sentence) per request; this is not live streaming. See docs/INFERENCE_GUIDE.md.

    GET  /health      -> {"status": "ok", "model_version": ..., "sentences": 65}
    GET  /sentences   -> the sentences the model can answer
    POST /translate   {"frames": [[1662 numbers], ...], "frames_per_second": 30, "mirror_input": false}
                      -> {"status", "no_match", "sentence_id", "urdu_text", "glosses", "confidence", "no_match_reason",
                          "message_urdu", "quality_warnings", "seconds", "mirror_input", "model_version"}

Example:
  python scripts/serve_api.py --model-package RaabtaAI-PSL-handshape-model.zip --host 127.0.0.1 --port 8000
"""

import argparse
import sys

from script_setup import configure_logging

from raabta_mvs.model_package import SignLanguageTranslator

MAXIMUM_FRAMES_PER_REQUEST = 1800   # 60 seconds at 30 fps; the model itself accepts at most 600 frames after trimming


def create_app(package_path: str, threads: int | None = None):
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel

    translator = SignLanguageTranslator(package_path, threads=threads)

    class Clip(BaseModel):
        frames: list[list[float]]
        frames_per_second: float | None = None
        mirror_input: bool = False

    app = FastAPI(title="RaabtaAI-PSL sign to Urdu", version=str(translator.model_version))

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "model_version": translator.model_version, "sentences": len(translator.sentences())}

    @app.get("/sentences")
    def sentences() -> list[dict]:
        return translator.sentences()

    @app.post("/translate")
    def translate(clip: Clip) -> dict:
        if not clip.frames:
            raise HTTPException(status_code=422, detail="frames is empty")
        if len(clip.frames) > MAXIMUM_FRAMES_PER_REQUEST:
            raise HTTPException(status_code=413, detail=f"more than {MAXIMUM_FRAMES_PER_REQUEST} frames; send one sentence per request")
        return translator.translate_landmarks(clip.frames, clip.frames_per_second, mirror_input=clip.mirror_input)

    return app


def main(arguments=None) -> int:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-package", required=True, help="Model package folder or zip")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--threads", type=int, help="CPU threads for the model (default: PyTorch's choice)")
    parsed = parser.parse_args(arguments)
    try:
        import uvicorn
    except ImportError as error:
        raise RuntimeError("The server needs fastapi and uvicorn (pip install fastapi uvicorn).") from error
    uvicorn.run(create_app(parsed.model_package, parsed.threads), host=parsed.host, port=parsed.port, workers=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
