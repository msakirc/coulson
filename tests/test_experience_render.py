# packages/coulson/tests/test_experience_render.py
"""P2a — experience items render separately; capability skills byte-unchanged."""
from __future__ import annotations


def _cap_item(name="deploy_helper", body="do the deploy"):
    return {"artifact_id": 5, "name": name, "exposure_class": "inject",
            "applies_to": "execution", "render": "prose",
            "payload": {"body": body, "kind": "prompt_skill"}, "confidence": 0.7}


def _exp_item(step_id="7.4a", text="MARKER prior output"):
    return {"artifact_id": -1, "name": f"prior [{step_id}] output",
            "exposure_class": "inject", "applies_to": "execution",
            "render": "experience", "source": "experience",
            "payload": {"kind": "step_success", "text": text, "tool_recipe": [],
                        "step_id": step_id}, "confidence": 0.9}


def test_render_skill_envelope_ignores_experience_items():
    from coulson.skill_render import render_skill_envelope
    cap_only = render_skill_envelope([_cap_item()])
    mixed = render_skill_envelope([_cap_item(), _exp_item()])
    # capability render is byte-identical whether or not an experience item rides along
    assert mixed == cap_only
    assert "MARKER prior output" not in mixed


def test_render_experience_envelope_renders_marker():
    from coulson.skill_render import render_experience_envelope
    block = render_experience_envelope([_exp_item(), _cap_item()])
    assert "MARKER prior output" in block
    assert "7.4a" in block
    # capability item is NOT rendered here
    assert "deploy_helper" not in block


def test_render_experience_envelope_empty():
    from coulson.skill_render import render_experience_envelope
    assert render_experience_envelope([_cap_item()]) == ""
    assert render_experience_envelope([]) == ""
