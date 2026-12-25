from app.config import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_EMBEDDING_MODEL_REVISION,
    Settings,
)


def test_default_embedding_model_is_pinned_bge_small():
    settings = Settings(_env_file=None)

    assert settings.embedding_model == "BAAI/bge-small-en-v1.5"
    assert settings.embedding_model == DEFAULT_EMBEDDING_MODEL
    assert settings.resolved_embedding_model_revision == (
        "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
    )
    assert settings.resolved_embedding_model_revision == DEFAULT_EMBEDDING_MODEL_REVISION
    assert settings.retrieval_min_score == 0.42


def test_custom_embedding_model_does_not_inherit_bge_revision():
    settings = Settings(
        _env_file=None,
        embedding_model="sentence-transformers/all-MiniLM-L6-v2",
    )

    assert settings.resolved_embedding_model_revision == ""


def test_explicit_embedding_revision_is_trimmed_and_respected():
    settings = Settings(
        _env_file=None,
        embedding_model="sentence-transformers/all-MiniLM-L6-v2",
        embedding_model_revision="  1110a243fdf4706b3f48f1d95db1a4f5529b4d41  ",
    )

    assert settings.resolved_embedding_model_revision == (
        "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
    )
