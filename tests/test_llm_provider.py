from app.config import Settings
from app.services.llm import GroqEngine, create_llm_engine


def test_groq_provider_uses_groq_engine():
    settings = Settings(llm_provider="groq", groq_api_key="test-key")

    engine = create_llm_engine(settings)

    assert isinstance(engine, GroqEngine)
    assert engine.model_name == settings.groq_model


def test_vercel_uses_writable_runtime_paths(monkeypatch):
    monkeypatch.setenv("VERCEL", "1")
    settings = Settings.from_env()

    assert settings.crm_db_path.as_posix().startswith("/tmp/")
    assert settings.tools_db_path.as_posix().startswith("/tmp/")
    assert settings.index_dir.as_posix().startswith("/tmp/")
    assert settings.documents_dir.as_posix() == "data/documents"
