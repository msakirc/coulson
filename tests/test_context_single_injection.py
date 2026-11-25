# packages/coulson/tests/test_context_single_injection.py
"""P2a — a captured exemplar surfaces EXACTLY ONCE via the envelope (no double inject)."""
from __future__ import annotations
import pytest


class _Profile:
    name = "executor"
    allowed_tools = []


@pytest.mark.asyncio
async def test_experience_surfaces_once_via_envelope(tmp_path, monkeypatch):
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

    # capture_exemplar -> _tool_recipe_for_task SELECTs audit_log + task_traces,
    # which init_db does NOT create (kara_kutu makes them lazily). Ensure them or
    # the seed below raises "no such table" (mirrors test_experience_roundtrip.py).
    from kara_kutu.audit import _ensure_table as _ensure_audit
    from kara_kutu.tracing import _ensure_table as _ensure_trace
    await _ensure_audit(db)
    await _ensure_trace(db)

    # Seed the SAME store the OLD context.py block reads (lookup_exemplars) with the
    # identical marker so this test goes RED (count==2) on double-inject.
    from kara_kutu.workflow_exemplars import capture_exemplar
    await capture_exemplar(workflow="", step_id="7.4a", agent_type="coder",
                           result="MARKER-ONCE", quality_score=0.9, task_id=1)

    from coulson.context import build_user_context
    # the envelope carries the experience item (as flash would attach it)
    exp_item = {"artifact_id": -1, "name": "prior [7.4a] output",
                "exposure_class": "inject", "applies_to": "execution",
                "render": "experience", "source": "experience",
                "payload": {"kind": "step_success", "text": "MARKER-ONCE",
                            "tool_recipe": [], "step_id": "7.4a"}, "confidence": 0.9}
    task = {"id": 999, "title": "[7.4a] db_schema_author", "agent_type": "coder",
            "mission_id": 1, "context": "{}", "skills": [exp_item]}

    ctx_str, _tools = await build_user_context(_Profile(), task, model_ctx=8192)
    assert ctx_str.count("MARKER-ONCE") == 1
