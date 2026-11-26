import pickle
from pathlib import Path
from typing import Literal, Optional

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

MODEL_VERSION = "v3.0"
VARIANT = "titanic"
THRESHOLD = 0.5

with open(Path(__file__).parent / "model.pkl", "rb") as f:
    ARTIFACT = pickle.load(f)

app = FastAPI(title="Inference API: Titanic survival", version=MODEL_VERSION)


class Passenger(BaseModel):
    Pclass: Literal[1, 2, 3]
    Sex: Literal["male", "female"]
    Age: Optional[float] = Field(default=None, ge=0, le=120, description="пусто -> медиана")
    SibSp: int = Field(ge=0)
    Parch: int = Field(ge=0)
    Fare: float = Field(ge=0)

    model_config = {
        "json_schema_extra": {
            "examples": [{"Pclass": 3, "Sex": "male", "Age": 22, "SibSp": 1, "Parch": 0, "Fare": 7.25}]
        }
    }


def to_frame(p: Passenger) -> pd.DataFrame:
    age = ARTIFACT["age_median"] if p.Age is None else p.Age
    row = {"Pclass": p.Pclass, "Age": age, "SibSp": p.SibSp, "Parch": p.Parch, "Fare": p.Fare,
           "Sex_male": int(p.Sex == "male")}
    return pd.DataFrame([row])[ARTIFACT["columns"]]


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": ARTIFACT is not None}


@app.post("/predict")
def predict(p: Passenger) -> dict:
    proba = float(ARTIFACT["model"].predict_proba(to_frame(p))[0, 1])
    return {
        "model_version": MODEL_VERSION,
        "variant": VARIANT,
        "survival_probability": round(proba, 4),
        "survived": proba >= THRESHOLD,
    }
