from datetime import datetime, timedelta, timezone

import jwt
import pytest

from production_ai_engineering_tool_integration.security import (
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)
from production_ai_engineering_tool_integration.settings import get_settings


def test_password_hash_accepts_only_the_original_password() -> None:
    password = "test-password-for-hashing"
    encoded = hash_password(password)

    assert encoded != password
    assert verify_password(password, encoded)
    assert not verify_password("incorrect-password", encoded)


def test_empty_password_is_rejected() -> None:
    with pytest.raises(ValueError, match="password must not be empty"):
        hash_password("")

    assert not verify_password("", "unused-hash")


def test_access_token_round_trip() -> None:
    token = create_access_token("test-user")

    assert decode_access_token(token) == "test-user"


def test_decode_rejects_malformed_token() -> None:
    with pytest.raises(jwt.InvalidTokenError):
        decode_access_token("not-a-token")


def test_decode_rejects_expired_token() -> None:
    now = datetime.now(timezone.utc)
    secret = get_settings().jwt_secret_key.get_secret_value()
    token = jwt.encode(
        {
            "sub": "test-user",
            "iat": now - timedelta(minutes=2),
            "exp": now - timedelta(minutes=1),
        },
        secret,
        algorithm="HS256",
    )

    with pytest.raises(jwt.ExpiredSignatureError):
        decode_access_token(token)
