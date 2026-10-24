"""Runs last. Every shader source file must have been dispatched by some test in this session."""
import pytest

from little_vk import MANIFEST


def test_every_shader_source_ran(ctx, request):
    if len(request.session.items) < 150:
        pytest.skip("partial test run")
    used = {name for name, _ in ctx._pipes}
    sources = {m["src"] for m in MANIFEST.values()}
    ran = {MANIFEST[n]["src"] for n in used}
    assert ran == sources, sorted(sources - ran)
    # Informational floor: most variants run in some test.
    assert len(used) >= 0.6 * len(MANIFEST), (len(used), len(MANIFEST))
