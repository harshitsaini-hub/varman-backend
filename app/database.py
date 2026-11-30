from collections.abc import AsyncGenerator
from typing import Any

from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.config import settings

is_postgres = settings.database_url.startswith("postgresql")
is_mysql = settings.database_url.startswith("mysql")
is_aiomysql = "aiomysql" in settings.database_url

engine_kwargs: dict[str, Any] = {
    "echo": False,
    "pool_pre_ping": not is_aiomysql,
}

if is_postgres or is_mysql:
    engine_kwargs["pool_size"] = 5
    engine_kwargs["max_overflow"] = 10
    if is_mysql:
        engine_kwargs["pool_recycle"] = 1800  # Prevent stale connections in MySQL

engine = create_async_engine(
    settings.database_url,
    **engine_kwargs
)

# ── Session factory ────────────────────────────────────────────────────────

async_session = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


# ── FastAPI dependency ─────────────────────────────────────────────────────

async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """Yield a request-scoped DB session and guarantee cleanup."""
    session = async_session()
    try:
        yield session
    finally:
        await session.close()


# ── Startup helper ─────────────────────────────────────────────────────────

async def init_db() -> None:
    """Create all tables that don't exist yet and seed default user."""
    import logging

    logger = logging.getLogger("varman")

    try:
        from app.models import Base  # deferred to avoid circular import

        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
            
        # Seed default operator
        if settings.varman_admin_email and settings.varman_admin_password:
            import os
            from app.auth import security
            from app.models.user import User
            from sqlalchemy import func, select

            admin_email = settings.varman_admin_email.strip().lower()
            async with async_session() as session:
                stmt = select(User).where(func.lower(User.email) == admin_email)
                res = await session.execute(stmt)
                existing = res.scalar_one_or_none()
                if existing is None:
                    logger.info("[STARTUP] Seeding default operator %s...", settings.varman_admin_display_name)
                    hashed_pwd = await security.get_password_hash_async(settings.varman_admin_password)
                    default_user = User(
                        email=admin_email,
                        hashed_password=hashed_pwd,
                        display_name=settings.varman_admin_display_name,
                        vault_salt=os.urandom(32).hex(),
                        is_active=True,
                    )
                    session.add(default_user)
                    await session.commit()
                    logger.info("[STARTUP] Seeding complete.")
                elif not existing.vault_salt:
                    existing.vault_salt = os.urandom(32).hex()
                    await session.commit()
                    logger.info("[STARTUP] Backfilled vault_salt for seeded operator.")
        else:
            logger.info("[STARTUP] Admin credentials not configured in environment. Skipping operator seeding.")
    except Exception:
        logger.exception(
            "[STARTUP] Could not connect to or initialize database. "
            "DB-dependent routes will fail until the database is available."
        )
