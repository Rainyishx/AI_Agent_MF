import json
import os
import uuid
from typing import Optional

from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import datasources  # noqa: F401 - registers built-in datasources (see datasources/__init__.py)
from datasource import get_active_datasources
from config import ACTIVE_DATASOURCE_NAMES
from agent import handle_message, handle_message_stream

app = FastAPI(title="Conversational Data Agent")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def startup():
    # Only the datasource(s) actually selected via ACTIVE_DATASOURCES get
    # their (potentially I/O-touching) init() called - see config.py.
    for ds in get_active_datasources(ACTIVE_DATASOURCE_NAMES):
        ds.init()


class ChatRequest(BaseModel):
    session_id: Optional[str] = None
    message: str


@app.post("/chat")
def chat(req: ChatRequest):
    session_id = req.session_id or str(uuid.uuid4())
    result = handle_message(session_id, req.message)
    result["session_id"] = session_id
    return result


@app.post("/chat/stream")
def chat_stream(req: ChatRequest):
    """Same as /chat, but emits newline-delimited JSON debug events as the
    tool-calling loop runs, ending with a 'final' event carrying the same
    payload /chat returns directly. Powers the live debug panel - not meant
    as a replacement for /chat, which is simpler for any caller that just
    wants the finished answer."""
    session_id = req.session_id or str(uuid.uuid4())

    def event_stream():
        for event in handle_message_stream(session_id, req.message):
            if event["event"] == "final":
                event["data"]["session_id"] = session_id
            yield json.dumps(event, default=str) + "\n"

    return StreamingResponse(event_stream(), media_type="application/x-ndjson")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "active_datasources": ACTIVE_DATASOURCE_NAMES,
    }


app.mount(
    "/",
    StaticFiles(directory=os.path.join(os.path.dirname(__file__), "static"), html=True),
    name="static",
)