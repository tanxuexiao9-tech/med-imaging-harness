from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

from med_harness.db.database import Database

DEFAULT_DEMO_USER_ID = "user_local_doctor"
DEFAULT_DEMO_EMAIL = "doctor@medharness.local"
DEFAULT_DEMO_NAME = "本地值班医师"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def seed_database(db: Database, profiles_yaml_path: Optional[Path] = None) -> Dict[str, int]:
    """
    幂等初始化基础数据：
    1. 默认本地医师账号（便于桌面端免登录平滑体验，多账号场景可通过 /api/auth/* 注册独立账号）
    2. 专病配置本地落库（不依赖外部服务随时可用）
    """
    now = _utc_now()
    inserted_users = 0
    inserted_profiles = 0

    with db.transaction() as conn:
        cur = conn.execute(
            """
            INSERT OR IGNORE INTO users (id, name, email, email_verified, image, created_at, updated_at)
            VALUES (?, ?, ?, 1, NULL, ?, ?)
            """,
            (DEFAULT_DEMO_USER_ID, DEFAULT_DEMO_NAME, DEFAULT_DEMO_EMAIL, now, now),
        )
        inserted_users += cur.rowcount

        if profiles_yaml_path and profiles_yaml_path.exists():
            raw = yaml.safe_load(profiles_yaml_path.read_text(encoding="utf-8")) or {}
            profiles: Dict[str, Any] = raw.get("profiles") or {}
            for key, prof in profiles.items():
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO specialty_profiles
                        (profile_key, modality, display_name, allowed_tools_json, focused_instruction, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(key),
                        str(prof.get("modality", "ct_3d")),
                        str(prof.get("name", key)),
                        json.dumps(prof.get("allowed_tools") or [], ensure_ascii=False),
                        str(prof.get("focused_instruction", "")),
                        now,
                    ),
                )
                inserted_profiles += cur.rowcount

    return {"users_seeded": inserted_users, "profiles_seeded": inserted_profiles}
