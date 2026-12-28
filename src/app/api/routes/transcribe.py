import httpx

from fastapi import APIRouter, HTTPException, Request
from groq import AsyncGroq, APIError
from pydantic import ValidationError
from starlette.datastructures import UploadFile

from src.app.core.config import get_settings
from src.app.api.routes.instruction import route_instruction
from src.app.schemas.voice import (
    InstructionRequest,
    TranscribeFlowResponse,
)

router = APIRouter(tags=["transcribe"])


@router.get("/")
async def healthcheck() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/transcribe", response_model=TranscribeFlowResponse)
async def transcribe_and_run_flow(
    request: Request,
) -> TranscribeFlowResponse:
    settings = get_settings()
    content_type = request.headers.get("content-type", "")

    if "application/json" in content_type:
        try:
            data = await request.json()
            payload = InstructionRequest.model_validate(data)
            transcription = payload.transcription.strip()
        except (ValueError, ValidationError):
            raise HTTPException(
                status_code=422,
                detail="Invalid transcription",
            )

    elif "multipart/form-data" in content_type:
        async with request.form() as form:
            file = form.get("file")
            language = form.get("language")

            if not isinstance(file, UploadFile):
                raise HTTPException(
                    status_code=422,
                    detail="Audio file is required",
                )

            audio = await file.read(25 * 1024 * 1024 + 1)

            if not audio:
                raise HTTPException(
                    status_code=400,
                    detail="Audio file is empty",
                )

            if len(audio) > 25 * 1024 * 1024:
                raise HTTPException(
                    status_code=413,
                    detail="Audio file is too large",
                )

            options = {
                "file": (
                    file.filename or "audio.webm",
                    audio,
                    file.content_type or "audio/webm",
                ),
                "model": settings.groq_transcription_model,
                "response_format": "json",
            }

            if isinstance(language, str) and language.strip():
                options["language"] = language.strip()

            try:
                async with AsyncGroq(
                    api_key=settings.groq_api_key,
                    timeout=settings.request_timeout_seconds,
                ) as client:
                    response = await client.audio.transcriptions.create(
                        **options
                    )

                transcription = response.text.strip()

            except APIError:
                raise HTTPException(
                    status_code=502,
                    detail="Audio transcription failed",
                )

    else:
        raise HTTPException(
            status_code=415,
            detail="Unsupported content type",
        )

    if not transcription:
        raise HTTPException(
            status_code=422,
            detail="Transcription is empty",
        )

    instruction = await route_instruction(
        InstructionRequest(transcription=transcription)
    )

    transport = httpx.ASGITransport(app=request.app)

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://internal",
    ) as client:
        if instruction.method in {"POST", "PUT", "PATCH"}:
            result = await client.request(
                instruction.method,
                instruction.endpoint,
                json=instruction.params,
            )
        else:
            result = await client.request(
                instruction.method,
                instruction.endpoint,
            )

    if result.is_error:
        raise HTTPException(
            status_code=result.status_code,
            detail=result.json().get("detail", "Task operation failed"),
        )

    return TranscribeFlowResponse(
        transcription=transcription,
        instruction=instruction,
        result=result.json(),
    )
