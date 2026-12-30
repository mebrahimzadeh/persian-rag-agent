from fastapi import APIRouter, Depends

from ..auth import allowed_collections, current_user, issue_token
from ..schemas import DemoLoginRequest, DemoLoginResponse

router = APIRouter(prefix="/api", tags=["auth"])


@router.post("/auth/demo-login", response_model=DemoLoginResponse)
def demo_login(payload: DemoLoginRequest) -> DemoLoginResponse:
    return DemoLoginResponse(
        access_token=issue_token(payload.role),
        role=payload.role,
        allowed_collections=allowed_collections(payload.role),
    )


@router.get("/me")
def me(user: dict = Depends(current_user)) -> dict:
    return {**user, "allowed_collections": allowed_collections(user["role"])}
