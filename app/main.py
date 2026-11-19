"""Agent Web API 入口。"""

from pathlib import Path

from dotenv import load_dotenv
from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Response,
    UploadFile,
    status,
)
from pydantic import BaseModel

from fastapi.responses import FileResponse, RedirectResponse

from app.models.precheck_rag_agent_demo import PrecheckRagAgentDemoReport
from app.models.precheck_interactive_demo import (
    PrecheckInteractiveAdjustmentAnswer,
    PrecheckInteractiveDemoSnapshot,
    PrecheckInteractiveFactAnswer,
)
from app.models.source_backed_agent_api import (
    SourceBackedAgentSessionSnapshot,
    SourceBackedAgentSessionStartRequest,
)
from app.models.source_backed_user_input import SourceBackedUserResponse
from app.models.material_ingestion import (
    AutoMaterialDocumentInspection,
    MaterialClassificationConfirmationRequest,
    MaterialDocumentInspection,
)
from app.models.source_backed_precheck_input import MaterialType, WorkItemId
from app.models.task_api import AgentTaskRequest, AgentTaskResponse
from app.services.precheck_interactive_demo import (
    PrecheckDemoSessionConflict,
    PrecheckDemoSessionNotFound,
    InMemoryPrecheckInteractiveDemoService,
    get_precheck_interactive_demo_service,
)
from app.services.precheck_rag_agent_demo import run_precheck_rag_agent_demo
from app.services.task_service import AgentTaskService, get_task_service, LiveModeUnavailable
from app.services.source_backed_agent_session import (
    InMemorySourceBackedAgentSessionService,
    SourceBackedSessionConflict,
    SourceBackedSessionNotFound,
    SourceBackedSessionUnavailable,
    get_source_backed_agent_session_service,
)
from app.services.material_ingestion import (
    InMemoryMaterialIngestionService,
    MaterialIngestionError,
    MaterialIngestionUnavailable,
    get_material_ingestion_service,
)
from app.services.live_readiness import (
    LiveReadiness,
    get_live_readiness,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


app = FastAPI(
    title="Enterprise Evidence Agent",
    version="0.1.0",
)


INDEX_PATH = (
    PROJECT_ROOT
    / "app"
    / "static"
    / "index.html"
)

PRECHECK_INDEX_PATH = (
    PROJECT_ROOT
    / "app"
    / "static"
    / "precheck.html"
)

PRECHECK_DEMO_FIXTURE_PATH = (
    PROJECT_ROOT
    / "data"
    / "precheck"
    / "PRECHECK-AGENT-01-development-case.json"
)


class HealthResponse(BaseModel):
    status: str
    service: str

@app.get("/health")
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        service="agent-api",
    )


@app.get("/ready")
async def readiness(
    response: Response,
    result: LiveReadiness = Depends(
        get_live_readiness
    ),
) -> LiveReadiness:
    if result.status != "ready":
        response.status_code = (
            status.HTTP_503_SERVICE_UNAVAILABLE
        )
    return result

@app.post("/api/tasks")
async def api_task(
    request: AgentTaskRequest,
    service: AgentTaskService = Depends(get_task_service),
) -> AgentTaskResponse:
    try:
        task_response = await service.run_task(request)
    except LiveModeUnavailable as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(error),
        ) from error

    if (
        request.mode == "live"
        and task_response.stop_reason in {
            "tool_failed",
            "timeout",
        }
    ):
        raise HTTPException(
            status_code=(
                status.HTTP_503_SERVICE_UNAVAILABLE
            ),
            detail="真实RAG服务暂时不可用",
        )

    return task_response


@app.get("/api/precheck/rag-agent-demo")
def precheck_rag_agent_demo() -> PrecheckRagAgentDemoReport:
    """Return the deterministic, fully synthetic Precheck comparison."""

    return run_precheck_rag_agent_demo(PRECHECK_DEMO_FIXTURE_PATH)


@app.post(
    "/api/precheck/rag-agent-demo/sessions",
    status_code=status.HTTP_201_CREATED,
)
def start_precheck_interactive_demo(
    service: InMemoryPrecheckInteractiveDemoService = Depends(
        get_precheck_interactive_demo_service
    ),
) -> PrecheckInteractiveDemoSnapshot:
    return service.start()


@app.post(
    "/api/precheck/rag-agent-demo/sessions/{session_id}/facts",
)
def answer_precheck_demo_facts(
    session_id: str,
    answer: PrecheckInteractiveFactAnswer,
    service: InMemoryPrecheckInteractiveDemoService = Depends(
        get_precheck_interactive_demo_service
    ),
) -> PrecheckInteractiveDemoSnapshot:
    try:
        return service.submit_facts(session_id, answer)
    except PrecheckDemoSessionNotFound as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(error),
        ) from error
    except PrecheckDemoSessionConflict as error:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(error),
        ) from error


@app.post(
    "/api/precheck/rag-agent-demo/sessions/{session_id}/adjustment",
)
def answer_precheck_demo_adjustment(
    session_id: str,
    answer: PrecheckInteractiveAdjustmentAnswer,
    service: InMemoryPrecheckInteractiveDemoService = Depends(
        get_precheck_interactive_demo_service
    ),
) -> PrecheckInteractiveDemoSnapshot:
    try:
        return service.submit_adjustment(session_id, answer)
    except PrecheckDemoSessionNotFound as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(error),
        ) from error
    except PrecheckDemoSessionConflict as error:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(error),
        ) from error


@app.post(
    "/api/precheck/materials/auto-inspect",
    status_code=status.HTTP_201_CREATED,
)
async def auto_inspect_material_document(
    document: UploadFile = File(...),
    service: InMemoryMaterialIngestionService = Depends(
        get_material_ingestion_service
    ),
) -> AutoMaterialDocumentInspection:
    """OCR and classify one attachment before binding it to a work item."""

    try:
        content = await document.read(12 * 1024 * 1024 + 1)
        return await service.auto_inspect(
            filename=document.filename or "",
            declared_media_type=document.content_type,
            content=content,
        )
    except MaterialIngestionError as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(error),
        ) from error
    except MaterialIngestionUnavailable as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(error),
        ) from error
    finally:
        await document.close()


@app.post(
    "/api/precheck/materials/confirm-classification",
    status_code=status.HTTP_200_OK,
)
async def confirm_material_classification(
    request: MaterialClassificationConfirmationRequest,
    service: InMemoryMaterialIngestionService = Depends(
        get_material_ingestion_service
    ),
) -> MaterialDocumentInspection:
    """Bind a parsed attachment to a user-confirmed expense subcategory."""

    try:
        return await service.confirm_classification(
            ingestion_id=request.ingestion_id,
            choice=request.choice,
        )
    except MaterialIngestionError as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(error),
        ) from error
    except MaterialIngestionUnavailable as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(error),
        ) from error


@app.post(
    "/api/precheck/materials/inspect",
    status_code=status.HTTP_201_CREATED,
)
async def inspect_material_document(
    work_item_id: WorkItemId = Form(...),
    material_type: MaterialType = Form(...),
    document: UploadFile = File(...),
    service: InMemoryMaterialIngestionService = Depends(
        get_material_ingestion_service
    ),
) -> MaterialDocumentInspection:
    """Inspect one real PDF/photo without persisting its binary payload."""

    try:
        content = await document.read(12 * 1024 * 1024 + 1)
        return await service.inspect(
            filename=document.filename or "",
            declared_media_type=document.content_type,
            content=content,
            work_item_id=work_item_id,
            material_type=material_type,
        )
    except MaterialIngestionError as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(error),
        ) from error
    except MaterialIngestionUnavailable as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(error),
        ) from error
    finally:
        await document.close()


@app.post(
    "/api/precheck/source-backed-agent/sessions",
    status_code=status.HTTP_201_CREATED,
)
async def start_source_backed_agent_session(
    request: SourceBackedAgentSessionStartRequest,
    service: InMemorySourceBackedAgentSessionService = Depends(
        get_source_backed_agent_session_service
    ),
    ingestion_service: InMemoryMaterialIngestionService = Depends(
        get_material_ingestion_service
    ),
) -> SourceBackedAgentSessionSnapshot:
    try:
        bound_application = ingestion_service.bind_application(
            request.application
        )
        return await service.start(
            request.model_copy(
                update={"application": bound_application}
            )
        )
    except MaterialIngestionError as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(error),
        ) from error
    except SourceBackedSessionUnavailable as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(error),
        ) from error


@app.get(
    "/api/precheck/source-backed-agent/sessions/{session_id}",
)
def get_source_backed_agent_session(
    session_id: str,
    service: InMemorySourceBackedAgentSessionService = Depends(
        get_source_backed_agent_session_service
    ),
) -> SourceBackedAgentSessionSnapshot:
    try:
        return service.get(session_id)
    except SourceBackedSessionNotFound as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(error),
        ) from error


@app.post(
    "/api/precheck/source-backed-agent/sessions/{session_id}/responses",
)
async def answer_source_backed_agent_session(
    session_id: str,
    response: SourceBackedUserResponse,
    service: InMemorySourceBackedAgentSessionService = Depends(
        get_source_backed_agent_session_service
    ),
) -> SourceBackedAgentSessionSnapshot:
    try:
        return await service.submit_response(session_id, response)
    except SourceBackedSessionNotFound as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(error),
        ) from error
    except SourceBackedSessionConflict as error:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(error),
        ) from error
    except SourceBackedSessionUnavailable as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(error),
        ) from error


@app.get("/", include_in_schema=False)
def index_page() -> RedirectResponse:
    return RedirectResponse(url="/precheck")


@app.get("/precheck", include_in_schema=False)
def precheck_demo_page() -> FileResponse:
    return FileResponse(PRECHECK_INDEX_PATH)
