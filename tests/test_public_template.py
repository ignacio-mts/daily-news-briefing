"""La plantilla pública no depende del repo privado ni publica en el sitio del autor."""

from pathlib import Path

from src.stages.publish_web import (
    AUTHOR_PAGES_REPO,
    is_author_pages_target,
    resolve_pages_target,
    run_publish_web,
)

ROOT = Path(__file__).resolve().parent.parent


def test_readme_clone_points_at_public_template_or_your_copy():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "ignacio-mts/news-briefing" not in readme
    assert "https://github.com/ignacio-mts/daily-news-briefing.git" in readme
    assert "https://github.com/<tu-usuario>/<tu-repo>.git" in readme
    assert "https://ignacio-mts.github.io/estado-de-las-cosas/" in readme
    assert "LICENSE" in readme
    assert "Bedrock + OpenRouter" not in readme


def test_deploy_script_does_not_clone_the_private_repo():
    text = (ROOT / "scripts/deploy_nas.sh").read_text(encoding="utf-8")
    assert "ignacio-mts/news-briefing" not in text
    assert "daily-news-briefing.git" in text


def test_actions_workflow_does_not_publish_pages():
    text = (ROOT / ".github/workflows/news-briefing.yml").read_text(encoding="utf-8")
    assert "estado-de-las-cosas" not in text
    assert "PAGES_PAT" not in text
    assert "publish_web" not in text
    assert "OPENROUTER_API_KEY" in text
    assert "GMAIL_APP_PASSWORD" in text


def test_pipeline_does_not_call_publish_web():
    text = (ROOT / "getnews.py").read_text(encoding="utf-8")
    assert "run_publish_web" not in text


def test_makefile_targets_real_stage_modules():
    text = (ROOT / "Makefile").read_text(encoding="utf-8")
    harvest = next(line for line in text.splitlines() if "src.stages.harvest" in line)
    select = next(line for line in text.splitlines() if "select_stories" in line)
    getnews = next(line for line in text.splitlines() if line.startswith("\tuv run python getnews.py"))
    assert "--sources" in harvest
    assert "src.stages.select_stories" in select
    assert "--source" not in getnews
    assert "src.harvest " not in text
    assert "src.cluster " not in text


def test_resolve_pages_target_refuses_author_site():
    cases = [
        ("github.com/ignacio-mts/estado-de-las-cosas.git", "https://example.com/briefing"),
        ("https://github.com/ignacio-mts/estado-de-las-cosas", "https://example.com/briefing"),
        ("git@github.com:Ignacio-MTS/estado-de-las-cosas.git", "https://example.com/briefing"),
        ("https://github.com/ignacio-mts/estado-de-las-cosas.git/", "https://example.com/briefing"),
        ("https://github.com/alguien/mi-briefing.git", "https://ignacio-mts.github.io/estado-de-las-cosas"),
        ("alguien/mi-briefing", "https://ignacio-mts.github.io/estado-de-las-cosas/editions/2026-01-01.html"),
    ]
    for repo, base in cases:
        assert is_author_pages_target(repo, base)
        assert resolve_pages_target(repo, base) == "author"


def test_resolve_pages_target_requires_your_own_repo():
    assert resolve_pages_target("", "https://alguien.github.io/mi-briefing") == "missing"
    assert resolve_pages_target("alguien/mi-briefing", "") == "missing"
    assert resolve_pages_target("no-es-un-repo", "https://alguien.github.io/x") == "invalid"
    assert resolve_pages_target("alguien/mi-briefing", "http://inseguro.example") == "invalid"
    assert resolve_pages_target(
        "https://github.com/Alguien/mi-briefing.git",
        "https://alguien.github.io/mi-briefing/",
    ) == ("github.com/alguien/mi-briefing.git", "https://alguien.github.io/mi-briefing")


def test_run_publish_web_does_not_clone_author_site(tmp_path, monkeypatch):
    monkeypatch.setenv("PAGES_PAT", "not-a-real-token")
    monkeypatch.setenv("PAGES_REPO", f"https://github.com/{AUTHOR_PAGES_REPO}.git")
    monkeypatch.setenv("PAGES_BASE_URL", "https://ignacio-mts.github.io/estado-de-las-cosas")

    def boom(*_args, **_kwargs):
        raise AssertionError("no hay que clonar ni pushear")

    monkeypatch.setattr("src.stages.publish_web.subprocess.run", boom)
    assert run_publish_web(str(tmp_path)) is None


def test_run_publish_web_does_nothing_without_a_pages_repo(tmp_path, monkeypatch):
    monkeypatch.setenv("PAGES_PAT", "not-a-real-token")
    monkeypatch.delenv("PAGES_REPO", raising=False)
    monkeypatch.delenv("PAGES_BASE_URL", raising=False)

    def boom(*_args, **_kwargs):
        raise AssertionError("sin PAGES_REPO no hay que clonar")

    monkeypatch.setattr("src.stages.publish_web.subprocess.run", boom)
    assert run_publish_web(str(tmp_path)) is None
