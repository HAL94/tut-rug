from fastapi import APIRouter, HTTPException
from sqlalchemy import text

from app.core.database import session_manager

v1_router = APIRouter(prefix="/v1")


@v1_router.get("/welcome")
def welcome():
    return {"Welcome": "to your seed project"}


@v1_router.get("/health")
async def health():
    try:
        async with session_manager.session() as session:
            await session.execute(text("SELECT 1"))
            return {"health": "ok"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An unknown error occured {e!s}")
