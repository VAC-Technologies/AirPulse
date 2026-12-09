"""Alembic migration environment for AirPulse."""

from logging.config import fileConfig

from alembic import context
from sqlalchemy import engine_from_config, pool

from backend.app.config import get_settings
from backend.app.database.connection import normalize_database_url
from backend.app.database.models import Base

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def _resolve_sqlalchemy_url() -> str:
    """Resolve database URL from Alembic override or AirPulse environment settings."""
    configured = config.get_main_option("sqlalchemy.url")
    if configured and configured != "sqlite:///./airpulse.db":
        return normalize_database_url(configured)
    return normalize_database_url(get_settings().database_url)


def run_migrations_offline() -> None:
    """Run migrations in offline mode without creating a live DB connection."""
    url = _resolve_sqlalchemy_url()
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        render_as_batch=url.startswith("sqlite"),
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations in online mode using SQLAlchemy Engine."""
    section = config.get_section(config.config_ini_section, {})
    url = _resolve_sqlalchemy_url()
    section["sqlalchemy.url"] = url

    connectable = engine_from_config(
        section,
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            render_as_batch=url.startswith("sqlite"),
        )

        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
