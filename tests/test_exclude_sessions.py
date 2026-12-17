"""cfg.exclude_sessions: (session, position) pairs left out of every
combine."""

import pickle
from types import SimpleNamespace

from ohreduce import combine


def _cache(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    for sess in ("s03", "s25"):
        for name in ("M31-3", "M31-5"):
            with open(cache / f"{sess}_{name}_if1_pl0.pkl", "wb") as f:
                pickle.dump(dict(session=sess, name=name, ifnum=1, plnum=0), f)
    return cache


def test_load_cache_skips_excluded_session_position(tmp_path, capsys):
    cache = _cache(tmp_path)
    cfg = SimpleNamespace(
        cache_dir=cache, exclude_sessions=(("s25", "M31-3"),)
    )
    assert [
        p["session"] for p in combine.load_cache(cfg, "M31-3", [1], 0)
    ] == ["s03"]
    assert "s25 if1_pl0 excluded" in capsys.readouterr().out
    # the same session stays in for another position
    assert [
        p["session"] for p in combine.load_cache(cfg, "M31-5", [1], 0)
    ] == ["s03", "s25"]


def test_load_cache_default_excludes_nothing(tmp_path):
    cache = _cache(tmp_path)
    for cfg in (
        SimpleNamespace(cache_dir=cache, exclude_sessions=()),
        SimpleNamespace(cache_dir=cache),
    ):  # configs without the field
        assert len(combine.load_cache(cfg, "M31-3", [1], 0)) == 2
