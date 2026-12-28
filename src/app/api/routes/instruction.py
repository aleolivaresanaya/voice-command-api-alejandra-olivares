import json
import re

from fastapi import APIRouter, HTTPException
from groq import AsyncGroq, APIError
from pydantic import ValidationError

from src.app.core.config import get_settings
from src.app.schemas.voice import InstructionRequest, InstructionPayload

router = APIRouter(tags=["instruction"])

SYSTEM_PROMPT = """
You are a task management API assistant.

Interpret the user's transcription in any language.
Return only a JSON object with endpoint, method and params.

Available operations:

GET /tasks
List all tasks. Params must be {}.

POST /tasks
Create a task. Params: title (string), optional done (boolean).

PUT /tasks/{task_id}
Replace a task. Params: title (string), done (boolean).

PATCH /tasks/{task_id}
Update a task partially. Params: title and/or done.

DELETE /tasks/{task_id}
Delete a task. Params must be {}.

Use the actual numeric task ID in the endpoint.
Never invent a task ID.
Preserve the language of the task title.
If the instruction is unclear or unsupported, return
{"endpoint": "unsupported", "method": "NONE", "params": {}}.

Examples:

"Agrega una tarea para comprar leche"
{"endpoint": "/tasks", "method": "POST", "params": {"title": "Comprar leche"}}

"Muéstrame mis tareas"
{"endpoint": "/tasks", "method": "GET", "params": {}}

"Completa la tarea 1"
{"endpoint": "/tasks/1", "method": "PATCH", "params": {"done": true}}

"Elimina la tarea 2"
{"endpoint": "/tasks/2", "method": "DELETE", "params": {}}

Return JSON only, without markdown or explanations.
"""


@router.post("/instruction", response_model=InstructionPayload)
async def route_instruction(
    payload: InstructionRequest,
) -> InstructionPayload:
    settings = get_settings()

    client = AsyncGroq(
        api_key=settings.groq_api_key,
        timeout=settings.request_timeout_seconds,
    )

    try:
        response = await client.chat.completions.create(
            model=settings.groq_model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": payload.transcription},
            ],
            response_format={"type": "json_object"},
            temperature=0,
        )

        content = response.choices[0].message.content
        instruction = InstructionPayload.model_validate(
            json.loads(content or "{}")
        )

    except (APIError, ValueError, ValidationError):
        raise HTTPException(
            status_code=502,
            detail="Unable to interpret instruction",
        )

    method = instruction.method
    endpoint = instruction.endpoint

    valid_collection = (
        endpoint == "/tasks" and method in {"GET", "POST"}
    )

    valid_item = (
        re.fullmatch(r"/tasks/[1-9][0-9]*", endpoint)
        and method in {"PUT", "PATCH", "DELETE"}
    )

    if not (valid_collection or valid_item):
        raise HTTPException(
            status_code=422,
            detail="Unsupported instruction",
        )

    return instruction
