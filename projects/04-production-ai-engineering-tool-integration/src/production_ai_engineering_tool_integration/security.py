from datetime import datetime, timedelta, timezone

import jwt
from pwdlib import PasswordHash

from .settings import get_settings

_password_hash = PasswordHash.recommended()
_jwt_algorithm = "HS256"
_access_token_lifetime = timedelta(minutes=15)


def hash_password(password: str) -> str:
    if not password:
        raise ValueError("password must not be empty")
    return _password_hash.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    if not password:
        return False
    return _password_hash.verify(password, password_hash)


def create_access_token(subject: str) -> str:
    if not subject:
        raise ValueError("subject must not be empty")

    now = datetime.now(timezone.utc)
    payload = {
        "sub": subject,
        "iat": now,
        "exp": now + _access_token_lifetime,
    }
    secret = get_settings().jwt_secret_key.get_secret_value()
    return jwt.encode(payload, secret, algorithm=_jwt_algorithm)


def decode_access_token(token: str) -> str:
    secret = get_settings().jwt_secret_key.get_secret_value()
    payload = jwt.decode(
        token,
        secret,
        algorithms=[_jwt_algorithm],
        options={"require": ["exp", "iat", "sub"]},
    )

    subject = payload["sub"]
    if not isinstance(subject, str) or not subject:
        raise jwt.InvalidTokenError("token subject must be a non-empty string")

    return subject
