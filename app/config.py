import os
from pathlib import Path
from typing import Any

from pydantic_settings import BaseSettings, SettingsConfigDict


_BACKEND_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_ENV_FILE = str(_BACKEND_ROOT / ".env") if (_BACKEND_ROOT / ".env").is_file() else ".env"


class Settings(BaseSettings):
    """Single source of truth for all Varman configuration.

    Values are loaded from environment variables first, then from the ``.env``
    file in the backend root (or in the current working directory).
    """

    model_config = SettingsConfigDict(
        env_file=_DEFAULT_ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── Paths ──────────────────────────────────────────────────────────────
    base_dir: str = str(Path(__file__).resolve().parent.parent)
    storage_dir: str = ""  # resolved in model_post_init

    # ── Database ───────────────────────────────────────────────────────────
    database_url: str = "sqlite+aiosqlite:///./varman.db"

    # ── Auth / JWT ─────────────────────────────────────────────────────────
    jwt_secret: str = ""  # MUST be set via env — startup guard will enforce
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 60
    refresh_token_expire_days: int = 7
    
    # ── Admin Operator Seed Credentials ────────────────────────────────────
    varman_admin_email: str = ""
    varman_admin_password: str = ""
    varman_admin_display_name: str = "Operator"

    # ── Email Delivery (Brevo HTTPS / SMTP) ────────────────────────────────
    email_provider: str = ""  # "brevo" or "smtp"
    brevo_api_key: str = ""
    email_from: str = ""      # Verified sender email for Brevo / SMTP fallback
    smtp_host: str = "smtp.gmail.com"
    smtp_port: int = 587
    smtp_user: str = ""
    smtp_password: str = ""
    smtp_from: str = ""
    app_env: str = "production"
    dev_print_otp: bool = False
    reveal_unregistered_email: bool = True

    # ── Upload Limits ──────────────────────────────────────────────────────
    max_upload_files: int = 10
    max_upload_bytes: int = 15 * 1024 * 1024  # 15 MB
    allowed_extensions: str = "jpg,jpeg,png,webp"

    # ── Protection Engine (Lightweight Engine) ──────────────────────────────
    default_preset: str = "Balanced"  # "Light", "Balanced", "Aggressive"
    enable_grid_layer: bool = False   # Optional low-priority grid layer
    min_global_ssim: float = 0.90
    min_face_ssim: float = 0.90
    cv2_threads: int = 1
    onnx_threads: int = 1
    device: str = "cpu"  # "cpu" or "cuda" (for ONNX CUDAExecutionProvider)
    yunet_model_path: str = "models/face_detection_yunet_2023mar.onnx"
    eot_iterations: int = 50
    epsilon_max: float = 0.0313
    ssim_min_threshold: float = 0.90

    # ── CORS ───────────────────────────────────────────────────────────────
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://127.0.0.1:3000,https://varman-frontend.vercel.app"

    # ── Derived helpers (not env-driven) ───────────────────────────────────

    def model_post_init(self, __context: Any = None) -> None:
        """Resolve defaults that depend on other fields and ensure dirs exist."""
        if not self.storage_dir:
            self.storage_dir = os.path.join(self.base_dir, "storage")

        # Guarantee storage directories exist at import time
        for folder in (self.storage_dir,):
            os.makedirs(folder, exist_ok=True)

    @property
    def allowed_extensions_set(self) -> set[str]:
        return {ext.strip().lower() for ext in self.allowed_extensions.split(",") if ext.strip()}

    @property
    def cors_origins_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


# Module-level singleton — import ``settings`` everywhere.
settings = Settings()
