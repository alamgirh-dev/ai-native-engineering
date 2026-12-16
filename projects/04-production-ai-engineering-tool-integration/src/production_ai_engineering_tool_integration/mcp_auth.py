import asyncio
from uuid import UUID

import jwt
from mcp.server.auth.provider import AccessToken, TokenVerifier

from .database import SessionLocal
from .models import User
from .security import decode_access_token


def _user_is_active(user_id: UUID) -> bool:
    with SessionLocal() as session:
        user = session.get(User, user_id)
        return user is not None and user.is_active


class ApplicationTokenVerifier(TokenVerifier):
    async def verify_token(self, token: str) -> AccessToken | None:
        try:
            user_id = UUID(decode_access_token(token))
        except (jwt.InvalidTokenError, ValueError):
            return None

        if not await asyncio.to_thread(_user_is_active, user_id):
            return None

        return AccessToken(
            token=token,
            client_id=str(user_id),
            scopes=[],
            subject=str(user_id),
        )
