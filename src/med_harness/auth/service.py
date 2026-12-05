from __future__ import annotations

import hashlib
import hmac
import secrets
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from http.cookies import SimpleCookie
from typing import Mapping, Optional

from med_harness.db.database import Database

SESSION_COOKIE_NAME = "med_harness_session"


class AuthError(Exception):
    def __init__(self, code: str, message: str, status: int = 401):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status


@dataclass(frozen=True)
class AuthSession:
    session_id: str
    token: str
    user_id: str
    email: str
    name: str
    expires_at: str


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _hash_password(password: str, salt: Optional[str] = None) -> str:
    salt_hex = salt or secrets.token_hex(16)
    dk = hashlib.scrypt(
        password.encode("utf-8"),
        salt=bytes.fromhex(salt_hex),
        n=2**14,
        r=8,
        p=1,
        dklen=32,
    )
    return f"scrypt${salt_hex}${dk.hex()}"


def _verify_password(password: str, stored_hash: str) -> bool:
    try:
        scheme, salt_hex, expected_hex = stored_hash.split("$", 2)
        if scheme != "scrypt":
            return False
        actual = _hash_password(password, salt=salt_hex)
        return hmac.compare_digest(actual, stored_hash)
    except Exception:
        return False


class AuthService:
    """
    鉴权服务（对标 better-auth 的 user/session/account 拆表设计）：
    - user 只管身份
    - account 管登录方式（email+password，可扩展 SSO/OIDC）
    - session 专管登录凭证（严格与 AI 对话窗口 chat 隔离）
    """

    def __init__(self, db: Database, session_ttl_hours: int = 24 * 7):
        self.db = db
        self.session_ttl_hours = session_ttl_hours

    def sign_up(
        self,
        email: str,
        password: str,
        name: str = "",
        ip_address: Optional[str] = None,
        user_agent: Optional[str] = None,
    ) -> AuthSession:
        clean_email = email.strip().lower()
        if not clean_email or "@" not in clean_email:
            raise AuthError("INVALID_EMAIL", "邮箱格式不合法", status=400)
        if len(password) < 6:
            raise AuthError("WEAK_PASSWORD", "密码长度至少 6 位", status=400)
        clean_name = name.strip() or clean_email.split("@", 1)[0]

        now = _utc_now()
        now_iso = now.isoformat()
        user_id = f"usr_{uuid.uuid4().hex[:16]}"
        account_id = f"acc_{uuid.uuid4().hex[:16]}"
        pw_hash = _hash_password(password)

        with self.db.transaction() as conn:
            existing = conn.execute("SELECT id FROM users WHERE email = ?", (clean_email,)).fetchone()
            if existing is not None:
                raise AuthError("EMAIL_EXISTS", "该邮箱已注册", status=409)
            conn.execute(
                """
                INSERT INTO users (id, name, email, email_verified, image, created_at, updated_at)
                VALUES (?, ?, ?, 0, NULL, ?, ?)
                """,
                (user_id, clean_name, clean_email, now_iso, now_iso),
            )
            conn.execute(
                """
                INSERT INTO accounts (id, provider_id, account_id, user_id, password_hash, created_at, updated_at)
                VALUES (?, 'credential', ?, ?, ?, ?, ?)
                """,
                (account_id, clean_email, user_id, pw_hash, now_iso, now_iso),
            )

        return self._create_session(user_id, clean_email, clean_name, ip_address=ip_address, user_agent=user_agent)

    def sign_in(
        self,
        email: str,
        password: str,
        ip_address: Optional[str] = None,
        user_agent: Optional[str] = None,
    ) -> AuthSession:
        clean_email = email.strip().lower()
        with self.db.connection() as conn:
            row = conn.execute(
                """
                SELECT u.id AS user_id, u.email, u.name, a.password_hash
                FROM users u
                JOIN accounts a ON a.user_id = u.id AND a.provider_id = 'credential'
                WHERE u.email = ?
                LIMIT 1
                """,
                (clean_email,),
            ).fetchone()

        if row is None or not row["password_hash"] or not _verify_password(password, str(row["password_hash"])):
            raise AuthError("INVALID_CREDENTIALS", "邮箱或密码错误", status=401)

        return self._create_session(
            str(row["user_id"]),
            str(row["email"]),
            str(row["name"]),
            ip_address=ip_address,
            user_agent=user_agent,
        )

    def _create_session(
        self,
        user_id: str,
        email: str,
        name: str,
        ip_address: Optional[str] = None,
        user_agent: Optional[str] = None,
    ) -> AuthSession:
        now = _utc_now()
        expires = now + timedelta(hours=self.session_ttl_hours)
        session_id = f"ses_{uuid.uuid4().hex[:16]}"
        token = secrets.token_urlsafe(32)
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO sessions (id, token, user_id, expires_at, ip_address, user_agent, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (session_id, token, user_id, expires.isoformat(), ip_address, user_agent, now.isoformat(), now.isoformat()),
            )
        return AuthSession(
            session_id=session_id,
            token=token,
            user_id=user_id,
            email=email,
            name=name,
            expires_at=expires.isoformat(),
        )

    def sign_out(self, token: str) -> None:
        if not token:
            return
        with self.db.transaction() as conn:
            conn.execute("DELETE FROM sessions WHERE token = ?", (token,))

    def extract_token(self, headers: Mapping[str, str]) -> Optional[str]:
        auth_header = headers.get("Authorization") or headers.get("authorization") or ""
        if auth_header.lower().startswith("bearer "):
            tok = auth_header[7:].strip()
            if tok:
                return tok
        cookie_header = headers.get("Cookie") or headers.get("cookie") or ""
        if cookie_header:
            cookie = SimpleCookie()
            try:
                cookie.load(cookie_header)
                if SESSION_COOKIE_NAME in cookie and cookie[SESSION_COOKIE_NAME].value:
                    return cookie[SESSION_COOKIE_NAME].value
            except Exception:
                pass
        return None

    def get_session(self, headers: Mapping[str, str]) -> Optional[AuthSession]:
        token = self.extract_token(headers)
        if not token:
            return None
        with self.db.connection() as conn:
            row = conn.execute(
                """
                SELECT s.id AS session_id, s.token, s.user_id, s.expires_at, u.email, u.name
                FROM sessions s
                JOIN users u ON u.id = s.user_id
                WHERE s.token = ?
                LIMIT 1
                """,
                (token,),
            ).fetchone()
        if row is None:
            return None
        try:
            exp = datetime.fromisoformat(str(row["expires_at"]))
            if exp <= _utc_now():
                self.sign_out(token)
                return None
        except Exception:
            return None
        return AuthSession(
            session_id=str(row["session_id"]),
            token=str(row["token"]),
            user_id=str(row["user_id"]),
            email=str(row["email"]),
            name=str(row["name"]),
            expires_at=str(row["expires_at"]),
        )
