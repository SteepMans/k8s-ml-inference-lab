from enum import Enum

import lorem
from fastapi import FastAPI

MODEL_VERSION = "v2.0"

app = FastAPI(title="Inference API", version=MODEL_VERSION)


class Size(str, Enum):
    sentence = "sentence"
    paragraph = "paragraph"
    text = "text"


GENERATORS = {
    Size.sentence: lorem.sentence,
    Size.paragraph: lorem.paragraph,
    Size.text: lorem.text,
}


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/infer")
def infer(size: Size = Size.sentence) -> dict:
    return {
        "model_version": MODEL_VERSION,
        "size": size.value,
        "result": GENERATORS[size](),
    }
