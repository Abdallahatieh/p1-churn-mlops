from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="ai-template")


class EchoIn(BaseModel):
    text: str


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/echo")
def echo(body: EchoIn) -> dict[str, int | str]:
    return {"text": body.text, "length": len(body.text)}
