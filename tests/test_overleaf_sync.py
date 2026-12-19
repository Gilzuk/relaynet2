"""The published repository owns a few top-level folders; a publish must keep them.

seminar/, submission/ and supplements/ are written in Gilzuk/relaynet2-thesis
itself and have no source in thesis/. publish() used to clear the whole tree
before staging the thesis, so a fresh clone -- which adopts the published
branch and rebuilds on top of it -- deleted them in an ordinary fast-forward
push, without --force. These tests pin the three parts of the fix: the folders
are carried over, the README sections that link to them are kept, and
published commits that touch nothing else are adopted instead of refused.
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import pytest

import overleaf_sync
from overleaf_project import README as TEMPLATE
from overleaf_sync import PRESERVED, preserved_path, readme_with_preserved


# ---------------------------------------------------------------- pure helpers
def test_preserved_path_matches_whole_top_level_names():
    assert preserved_path("supplements/dfe_paper/paper.pdf")
    assert preserved_path("seminar/README.md")
    assert preserved_path("submission/email.md")
    assert not preserved_path("supplements_old/x.pdf")
    assert not preserved_path("chapters/supplements/x.tex")
    assert not preserved_path("README.md")
    assert not preserved_path("main.tex")


GENERATED = """# Title

Generated intro.

## Scope

Generated scope.

## Structure

Generated structure.
"""

SEMINAR = """## Seminar presentation

[Deck](seminar/deck.pptx) and [notes](./seminar/README.md).

"""

SUPPLEMENTS = """## Post-submission supplements

- [Paper](supplements/paper/paper.pdf): after submission.

"""


def published(*extra, intro="Generated intro.\n\n", tail=""):
    head, rest = GENERATED.split("## Scope", 1)
    head = head.replace("Generated intro.\n\n", intro)
    return head + "".join(extra) + "## Scope" + rest + tail


def test_sections_on_preserved_folders_are_kept_in_place():
    pub = published(SEMINAR, SUPPLEMENTS)
    assert readme_with_preserved(GENERATED, pub) == pub


def test_other_hand_edits_are_regenerated_away():
    notes = "## Notes\n\nA hand edit with [a link](chapters/ch1.tex).\n\n"
    pub = published(SUPPLEMENTS, notes, intro="Edited intro.\n\n")
    out = readme_with_preserved(GENERATED, pub)
    assert "## Post-submission supplements" in out
    assert "## Notes" not in out and "Edited intro" not in out
    assert out.startswith("# Title\n\nGenerated intro.\n\n## Post-submission")


def test_a_generated_heading_wins_over_a_published_one():
    """If the template gains a section of the same name, the template's text is used."""
    pub = published(tail="\n## Structure\n\n[old](supplements/x.pdf)\n")
    assert readme_with_preserved(GENERATED, pub) == GENERATED


def test_a_section_at_the_end_of_the_published_readme_is_kept():
    pub = GENERATED + "\n" + SUPPLEMENTS.rstrip("\n") + "\n"
    out = readme_with_preserved(GENERATED, pub)
    assert out.index("## Post-submission") < out.index("## Scope")
    assert out.endswith("Generated structure.\n")


def test_nothing_published_means_the_generated_readme():
    assert readme_with_preserved(GENERATED, "") == GENERATED
    assert readme_with_preserved(GENERATED, GENERATED) == GENERATED


def test_the_real_template_takes_the_inserted_sections_back_verbatim():
    """The published README is the template plus sections inserted after its intro."""
    head, rest = TEMPLATE.split("\n## ", 1)
    pub = head + "\n" + SEMINAR + SUPPLEMENTS + "## " + rest
    assert readme_with_preserved(TEMPLATE, pub) == pub


# ---------------------------------------------------------------- against a git repository
def _git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], check=True,
                          capture_output=True, text=True).stdout.strip()


def _commit(repo, branch, files, parent=None, delete=()):
    """Commit `files` (path -> text) onto `branch`, starting from `parent` or an empty tree."""
    _git(repo, "checkout", "-q", "--orphan" if parent is None else "-B", branch,
         *([] if parent is None else [parent]))
    if parent is None:
        _git(repo, "rm", "-rfq", "--ignore-unmatch", ".")
    for path in delete:
        _git(repo, "rm", "-q", path)
    for path, text in files.items():
        full = os.path.join(repo, path)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w", encoding="utf-8") as fh:
            fh.write(text)
        _git(repo, "add", path)
    _git(repo, "commit", "-qm", f"commit on {branch}")
    sha = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "main")
    return sha


@pytest.fixture
def repo(tmp_path, monkeypatch):
    r = tmp_path / "source"
    r.mkdir()
    _git(r, "init", "-q", "-b", "main")
    _git(r, "config", "user.name", "test")
    _git(r, "config", "user.email", "test@localhost")
    (r / "source.txt").write_text("the source repository\n")
    _git(r, "add", "source.txt")
    _git(r, "commit", "-qm", "init")
    monkeypatch.setattr(overleaf_sync, "ROOT", str(r))
    return r


def _tree(repo, ref):
    return set(_git(repo, "ls-tree", "-r", "--name-only", ref).splitlines())


PUBLISHED_FILES = {
    "supplements/paper/paper.pdf": "%PDF paper\n",
    "seminar/README.md": "# Seminar\n",
    "submission/email.md": "archived email\n",
    "chapters/stale.tex": "a chapter main.tex no longer includes\n",
    "README.md": published(SUPPLEMENTS, "## Notes\n\nhand edit\n\n"),
}


def test_publish_keeps_preserved_folders_and_drops_stale_generated_files(repo):
    _commit(repo, "dist", PUBLISHED_FILES)
    changed, sha, _ = overleaf_sync.publish("dist", "clean")
    files = _tree(repo, "dist")
    assert changed
    assert {"supplements/paper/paper.pdf", "seminar/README.md", "submission/email.md"} <= files
    assert _git(repo, "show", "dist:supplements/paper/paper.pdf") == "%PDF paper"
    assert "chapters/stale.tex" not in files
    assert "main.tex" in files
    readme = _git(repo, "show", "dist:README.md")
    assert "## Post-submission supplements" in readme and "## Notes" not in readme
    assert readme.startswith(TEMPLATE.splitlines()[0])


def test_publish_takes_the_folders_from_the_published_head(repo):
    """A stale local branch must not roll back what was added in the published repository."""
    _commit(repo, "dist", {"README.md": GENERATED})
    head = _commit(repo, "published", PUBLISHED_FILES)
    overleaf_sync.publish("dist", "clean", keep_from=head)
    assert "supplements/paper/paper.pdf" in _tree(repo, "dist")


def test_publish_is_a_no_op_when_nothing_changed(repo):
    _commit(repo, "dist", PUBLISHED_FILES)
    overleaf_sync.publish("dist", "clean")
    changed, _, _ = overleaf_sync.publish("dist", "clean")
    assert not changed


def test_preserved_only_commits_are_adopted(repo):
    base = _commit(repo, "dist", {"main.tex": "a\n"})
    head = _commit(repo, "published", {"supplements/x.pdf": "x\n", "README.md": "r\n"}, parent=base)
    assert overleaf_sync.adopt_preserved_only("dist", head)
    assert _git(repo, "rev-parse", "dist") == head


def test_a_thesis_edit_is_left_to_the_overwrite_guard(repo):
    base = _commit(repo, "dist", {"main.tex": "a\n"})
    head = _commit(repo, "published", {"main.tex": "edited in Overleaf\n",
                                       "supplements/x.pdf": "x\n"}, parent=base)
    assert not overleaf_sync.adopt_preserved_only("dist", head)
    assert _git(repo, "rev-parse", "dist") == base


def test_a_rename_out_of_the_thesis_is_not_a_preserved_change(repo):
    base = _commit(repo, "dist", {"chapters/a.tex": "chapter\n"})
    head = _commit(repo, "published", {"supplements/a.tex": "chapter\n"}, parent=base,
                   delete=["chapters/a.tex"])
    assert not overleaf_sync.adopt_preserved_only("dist", head)


def test_a_diverged_published_branch_is_not_adopted(repo):
    base = _commit(repo, "dist", {"main.tex": "a\n"})
    _commit(repo, "dist", {"main.tex": "b\n"}, parent=base)
    head = _commit(repo, "published", {"supplements/x.pdf": "x\n"}, parent=base)
    assert not overleaf_sync.adopt_preserved_only("dist", head)


def test_the_preserved_list_is_what_the_mirror_holds():
    """Changing it changes what every publish keeps; do it deliberately."""
    assert PRESERVED == ("seminar", "submission", "supplements")
