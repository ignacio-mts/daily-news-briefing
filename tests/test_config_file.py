"""Config resolution (config.yaml -> config.example.yaml) and the shipped template."""

import os
from pathlib import Path

import yaml

from src.core.config_file import (
    CONFIG_ENV_VAR,
    load_config_file,
    resolve_config_path,
)

ROOT = Path(__file__).resolve().parent.parent


def test_resolve_prefers_env_override(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(CONFIG_ENV_VAR, "custom.yaml")
    assert resolve_config_path() == "custom.yaml"


def test_resolve_ignores_empty_env_override(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(CONFIG_ENV_VAR, "  ")
    (tmp_path / "config.example.yaml").write_text("a: 1\n")
    assert resolve_config_path() == "config.example.yaml"


def test_resolve_prefers_config_yaml_over_example(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
    (tmp_path / "config.yaml").write_text("who: mine\n")
    (tmp_path / "config.example.yaml").write_text("who: example\n")
    assert resolve_config_path() == "config.yaml"
    assert load_config_file() == {"who": "mine"}


def test_resolve_falls_back_to_example(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
    (tmp_path / "config.example.yaml").write_text("who: example\n")
    assert load_config_file() == {"who": "example"}


def test_shipped_example_is_a_complete_config():
    cfg = yaml.safe_load((ROOT / "config.example.yaml").read_text(encoding="utf-8"))
    for key in ("project", "tts", "weather", "selection", "categories"):
        assert key in cfg
    order = cfg["project"]["category_order"]
    assert set(order) == set(cfg["categories"])
    feeds = [f for c in cfg["categories"].values() for f in c["feeds"]]
    assert len(feeds) == 64
    assert all(f.get("rss") or f.get("web") for f in feeds)
    assert all(c.get("interests") for c in cfg["categories"].values())
    assert cfg["tts"]["backend"] == "openrouter"


def test_workflow_defaults_to_openrouter_and_has_schedule():
    wf = yaml.safe_load((ROOT / ".github/workflows/news-briefing.yml").read_text(encoding="utf-8"))
    triggers = wf.get("on", wf.get(True))
    assert triggers["schedule"][0]["cron"]
    assert "workflow_dispatch" in triggers
    text = (ROOT / ".github/workflows/news-briefing.yml").read_text(encoding="utf-8")
    assert "vars.LLM_BACKEND || 'openrouter'" in text
    assert "vars.TTS_BACKEND || 'openrouter'" in text
    assert "needs.preflight.outputs.ready == 'true'" in text

