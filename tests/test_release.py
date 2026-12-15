"""Consistência da release: versão alinhada, estrutura do CHANGELOG e checklist de publicação.

Offline e determinístico: lê os arquivos do repositório e compara com o pacote importado. Bump de
versão pela metade (só no `pyproject.toml`, sem `uv.lock` ou CHANGELOG) quebra aqui.
"""

import re
import tomllib
from datetime import date
from importlib.metadata import version
from pathlib import Path

import pytest

import app
from app.api import create_app
from app.mcp.server import FastMCPServer

ROOT = Path(__file__).resolve().parents[1]
CHANGELOG = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
NOTES = ROOT / "docs" / f"release-v{app.__version__}.md"
REPO = "https://github.com/Educacao-Solidaria/brain-router-py"
SEMVER = re.compile(r"(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)")
HEADING = re.compile(r"^## \[(?P<v>[^\]]+)\] - (?P<d>\d{4}-\d{2}-\d{2})$", re.M)
SECTIONS = {"Adicionado", "Alterado", "Descontinuado", "Removido", "Corrigido", "Segurança"}


def _semver(text: str) -> tuple[int, int, int]:
    match = SEMVER.fullmatch(text)
    assert match is not None, f"versão fora do SemVer: {text!r}"
    major, minor, patch = (int(g) for g in match.groups())
    return major, minor, patch


def _releases() -> list[tuple[str, date]]:
    return [(m["v"], date.fromisoformat(m["d"])) for m in HEADING.finditer(CHANGELOG)]


def test_version_is_stable_semver() -> None:
    assert _semver(app.__version__) >= (1, 0, 0)


def test_version_is_aligned_everywhere() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    (locked,) = [p["version"] for p in lock["package"] if p["name"] == "brain-router-py"]
    assert pyproject["project"]["version"] == app.__version__
    assert version("brain-router-py") == app.__version__
    assert locked == app.__version__
    assert FastMCPServer().version == app.__version__
    api = create_app()
    assert api.version == app.__version__
    assert api.openapi()["info"]["version"] == app.__version__


def test_no_stale_version_literal_in_the_package() -> None:
    previous = _releases()[1][0]
    stale = [
        path.relative_to(ROOT).as_posix()
        for path in (ROOT / "app").rglob("*.py")
        if f'"{previous}"' in path.read_text(encoding="utf-8")
    ]
    assert stale == []


def test_changelog_latest_release_is_the_package_version() -> None:
    assert CHANGELOG.startswith("# Changelog\n")
    releases = _releases()
    assert releases[0][0] == app.__version__
    assert "## [Não publicado]" not in CHANGELOG  # a release fecha a seção aberta


def test_changelog_releases_are_ordered_and_unique() -> None:
    releases = _releases()
    versions = [_semver(v) for v, _ in releases]
    dates = [d for _, d in releases]
    assert len(set(versions)) == len(versions)
    assert versions == sorted(versions, reverse=True)
    assert dates == sorted(dates, reverse=True)


def test_changelog_sections_follow_keep_a_changelog() -> None:
    blocks = HEADING.split(CHANGELOG)[1:]  # (versão, data, corpo) em sequência
    for ver, body in zip(blocks[0::3], blocks[2::3], strict=True):
        sections = re.findall(r"^### (.+)$", body, re.M)
        assert sections, ver
        assert set(sections) <= SECTIONS, ver
        assert len(sections) == len(set(sections)), ver
        for section in re.split(r"^### .+$", body, flags=re.M)[1:]:
            assert re.search(r"^- \S", section, re.M), f"{ver}: seção vazia"


def test_changelog_has_a_link_for_every_release() -> None:
    links = dict(re.findall(r"^\[([^\]]+)\]: (\S+)$", CHANGELOG, re.M))
    releases = [v for v, _ in _releases()]
    assert list(links) == releases
    assert links[app.__version__].startswith(f"{REPO}/compare/")
    assert links[app.__version__].endswith(f"...v{app.__version__}")
    for ver, url in links.items():
        assert url.startswith(REPO), ver


def test_release_notes_exist_and_point_to_the_changelog() -> None:
    text = NOTES.read_text(encoding="utf-8")
    ver, day = _releases()[0]
    assert text.startswith(f"# brain-router-py v{ver} ")
    anchor = f"CHANGELOG.md#{ver.replace('.', '')}---{day.isoformat()}"
    assert anchor in text
    for target in re.findall(r"\]\(([\w./-]+\.md)", text):
        assert (NOTES.parent / target).resolve().is_file(), target


def test_publish_checklist_uses_the_right_tag() -> None:
    text = NOTES.read_text(encoding="utf-8")
    tag = f"v{app.__version__}"
    assert f'git tag -a {tag} -m "brain-router-py {tag}"' in text
    assert f"git push origin {tag}" in text
    assert f"gh release create {tag} " in text
    assert f"--notes-file docs/{NOTES.name}" in text
    assert re.findall(r"git tag -a (\S+)", text) == [tag]


@pytest.mark.parametrize(
    "row",
    [
        line
        for line in NOTES.read_text(encoding="utf-8").split("verificada em CI:")[1].splitlines()
        if line.startswith("| ") and not line.startswith("| workflow")
    ],
)
def test_checklist_workflows_exist_with_that_name(row: str) -> None:
    name, file = (cell.strip().strip("`") for cell in row.strip("|").split("|"))
    workflow = (ROOT / ".github" / "workflows" / file).read_text(encoding="utf-8")
    assert re.search(rf"^name: {re.escape(name)}$", workflow, re.M), file
    assert re.search(r"^  push:\n    branches: \[main\]", workflow, re.M), (
        f"{file} não roda na main"
    )
