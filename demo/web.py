"""The demo's web server: one page and three small endpoints."""
from __future__ import annotations

import datetime
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse

from .service import DATABASES, MAX_QUESTION, describe


def build(data, ask_model, store, daily_limit: int) -> FastAPI:
    """ask_model(question, db name) runs the model. store is a shared dict of past answers and today's count."""
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    page = Path(__file__).with_name("index.html").read_text()
    seen = {}

    def no(status, text):
        return JSONResponse({"message": text}, status_code=status)

    @app.get("/")
    def home():
        return HTMLResponse(page)

    @app.get("/api/databases")
    def databases():
        return [{"name": n, "title": title} for n, (title, _) in DATABASES.items()]

    @app.get("/api/databases/{name}")
    def database(name: str):
        if name not in DATABASES:
            return no(404, "There is no database with that name.")
        if name not in seen:
            seen[name] = describe(data, name)
        return seen[name]

    @app.post("/api/ask")
    async def ask(request: Request):
        try:
            body = await request.json()
            question, name = " ".join(str(body["question"]).split()), str(body["database"])
        except Exception:
            return no(400, "Send a question and a database name.")
        if name not in DATABASES:
            return no(404, "There is no database with that name.")
        if not question or len(question) > MAX_QUESTION:
            return no(400, f"Write a question of 1 to {MAX_QUESTION} characters.")
        key = f"{name}|{question.lower()}"
        saved = await store.get(key)
        if saved:
            return {**saved, "saved": True}
        today = f"count|{datetime.date.today()}"
        count = await store.get(today) or 0
        if count >= daily_limit:  # the model runs on a small monthly budget
            return no(429, "The demo has reached its limit of new questions for today. The example questions may still work.")
        await store.put(today, count + 1)
        try:
            result = await ask_model(question, name)
        except Exception as e:
            print(f"model failed: {type(e).__name__}: {e}")
            return no(503, "The model didn't answer. Try again in a minute.")
        await store.put(key, result)
        return result

    return app
