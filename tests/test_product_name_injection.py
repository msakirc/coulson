import pytest


def test_product_name_block_present():
    from coulson.context import _product_name_block
    block = _product_name_block("FlowState")
    assert block is not None
    assert "FlowState" in block
    assert "EXACTLY" in block


def test_product_name_block_empty_returns_none():
    from coulson.context import _product_name_block
    assert _product_name_block("   ") is None
    assert _product_name_block(None) is None


@pytest.mark.asyncio
async def test_load_product_name_from_store(monkeypatch):
    from coulson import context as ctx

    # The engine stores the model result as a JSON STRING (hooks.py:1641).
    class _Store:
        async def retrieve(self, mid, name):
            assert name == "product_name"
            return '{"product_name": "FlowState"}'

    monkeypatch.setattr(
        "src.workflows.engine.hooks.get_artifact_store", lambda: _Store(),
    )
    assert await ctx._load_product_name(42) == "FlowState"


class _Profile:
    name = "analyst"
    allowed_tools = []


async def _ctx_for(tmp_path, monkeypatch, task_context: dict) -> str:
    """build_user_context on a fresh temp DB with a pinned store name."""
    import json
    db_path = str(tmp_path / "test.db")
    monkeypatch.setenv("DB_PATH", db_path)
    import dabidabi as _db_mod
    monkeypatch.setattr(_db_mod, "DB_PATH", db_path)
    if _db_mod._db_connection is not None:
        await _db_mod._db_connection.close()
        _db_mod._db_connection = None
    from dabidabi import init_db, get_db
    await init_db()
    db = await get_db()
    await db.execute("INSERT INTO missions (id, title, status, workflow) VALUES (1,'t','active','')")
    await db.commit()

    from coulson import context as ctx

    async def _pinned(_mid):
        return "PINNED-NAME"
    monkeypatch.setattr(ctx, "_load_product_name", _pinned)
    task = {"id": 999, "title": "[x] step", "agent_type": "analyst",
            "mission_id": 1, "context": json.dumps(task_context)}
    out, _ = await ctx.build_user_context(_Profile(), task, model_ctx=8192)
    return out


@pytest.mark.asyncio
async def test_canonical_block_not_injected_into_the_producer_step(tmp_path, monkeypatch):
    """The step that DECIDES the name (i2p 0.0y, output_artifacts=[product_name])
    must not be told a 'canonical' name — m91: intake seeded the raw idea as the
    name, the block told 0.0y to use it EXACTLY, and the model obeyed."""
    out = await _ctx_for(tmp_path, monkeypatch, {
        "is_workflow_step": True, "workflow_step_id": "0.0y",
        "output_artifacts": ["product_name"]})
    assert "PINNED-NAME" not in out
    assert "Product Name (canonical)" not in out


@pytest.mark.asyncio
async def test_canonical_block_injected_into_consumer_steps(tmp_path, monkeypatch):
    out = await _ctx_for(tmp_path, monkeypatch, {
        "is_workflow_step": True, "workflow_step_id": "0.0z",
        "output_artifacts": ["reverse_pitch"]})
    assert "Product Name (canonical)" in out
    assert "PINNED-NAME" in out


@pytest.mark.asyncio
async def test_load_product_name_missing_returns_none(monkeypatch):
    from coulson import context as ctx

    class _Store:
        async def retrieve(self, mid, name):
            return None

    monkeypatch.setattr(
        "src.workflows.engine.hooks.get_artifact_store", lambda: _Store(),
    )
    assert await ctx._load_product_name(42) is None
    assert await ctx._load_product_name(None) is None
