#!/usr/bin/env python3
r"""Publish the thesis to Overleaf as a git branch whose root *is* the project.

Overleaf wants main.tex at the root of its project. This repository keeps the
thesis in thesis/, next to the simulation code -- and thesis/ additionally
carries the working trail: superseded chapter drafts (chapters/_*.tex), the
review-response appendices main.tex no longer includes, LaTeX build artefacts,
CHANGELOG.md, RERUN_CHANGELOG.md, ak_comments.json, submission/. Pushing
thesis/ wholesale, as `git subtree push --prefix=thesis` did, put all of that
into the authoring surface.

This publishes the *document* instead: the transitive closure of main.tex, with
the \REV{...} fix records stripped, on a dedicated branch (default
`overleaf-dist`) whose root is the project root. Overleaf's remote then gets a
clean thesis and nothing else.

    python3 scripts/overleaf_sync.py            # rebuild + commit the branch
    python3 scripts/overleaf_sync.py --push     # ... and push it to Overleaf
    python3 scripts/overleaf_sync.py --show     # what the branch would contain

The sync is ONE-WAY by construction. Stripping annotations is lossy, so an
Overleaf-side edit cannot be replayed into thesis/ automatically. To keep that
from silently destroying anyone's work, --push refuses when the remote carries
commits this branch does not, and prints them; port those edits into thesis/ by
hand, re-run, and push again. --force overrides, discarding them.

One exception to "regenerated in full": the top-level folders in PRESERVED
(seminar/, submission/, supplements/) are written in the published repository
itself -- a seminar deck, archived correspondence, post-submission documents --
and have no source in thesis/. Every publish carries them over unchanged from
the published head, together with the README sections that link to them, and
published commits that touch nothing else are adopted rather than refused.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from overleaf_project import ROOT, manifest, stage

EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"
DEFAULT_BRANCH = "overleaf-dist"
DEFAULT_REMOTE = "overleaf"
REPO_REMOTE = "thesis-repo"
REPO_BRANCH = "main"
REPO_HINT = ("git remote add thesis-repo "
             "https://github.com/<you>/relaynet2-thesis")

# Top-level folders that the published repository owns. They are authored there,
# not generated from thesis/, so regenerating the tree must not delete them: a
# fresh clone adopts the published branch and then rebuilds it, which used to
# drop these folders in an ordinary fast-forward push, without --force.
PRESERVED = ("seminar", "submission", "supplements")


def preserved_path(path):
    """True for a repository path inside one of the PRESERVED folders."""
    return path.split("/", 1)[0] in PRESERVED


def _sections(text):
    """Split markdown into (text before the first '## ' heading, [sections])."""
    head, sections, cur = [], [], None
    for line in text.splitlines(keepends=True):
        if line.startswith("## "):
            cur = [line]
            sections.append(cur)
        elif cur is None:
            head.append(line)
        else:
            cur.append(line)
    return "".join(head), ["".join(sec) for sec in sections]


_LINK = re.compile(r"\]\(\s*(?:\./)?([^)\s]+)")


def readme_with_preserved(generated, published):
    """The generated README plus the published README's sections on preserved folders.

    A '## ' section of `published` is kept when the generated README has no
    section of that heading and the section links into a PRESERVED folder. Kept
    sections go before the generated README's first '## ' heading, in their
    published order. Every other edit to the published README is regenerated
    away, as the README itself warns.
    """
    if not published:
        return generated
    head, gen = _sections(generated)
    titles = {sec.splitlines()[0].strip() for sec in gen}
    keep = [sec for sec in _sections(published)[1]
            if sec.splitlines()[0].strip() not in titles
            and any(preserved_path(m.group(1)) for m in _LINK.finditer(sec))]
    if not keep:
        return generated
    keep = "".join(sec.rstrip("\n") + "\n\n" for sec in keep)
    return (head.rstrip("\n") + "\n\n" + keep + "".join(gen)).rstrip("\n") + "\n"


def git(*args, check=True, capture=True):
    r = subprocess.run(["git", "-C", ROOT, *args],
                       capture_output=capture, text=True)
    if check and r.returncode:
        raise SystemExit(f"git {' '.join(args)} failed:\n{r.stderr or r.stdout}")
    return (r.stdout or "").strip()


def branch_exists(branch):
    return subprocess.run(["git", "-C", ROOT, "show-ref", "--verify", "--quiet",
                           f"refs/heads/{branch}"]).returncode == 0


def ensure_branch(branch, remotes=(REPO_REMOTE, DEFAULT_REMOTE)):
    """Make `branch` exist, continuing the published lineage where there is one.

    Adopt an already-published branch before creating anything. A fresh clone
    -- a new machine, a rebuilt container -- has no local `branch`, and simply
    starting a new orphan there produces a lineage unrelated to what is already
    published. Every later push then reports the entire remote history as
    "commits this branch does not have", so the overwrite guard fires forever
    and --force becomes the only way through. That is precisely the guard this
    module relies on to protect edits made in Overleaf, so silently arranging
    for it to be bypassed is worse than not having it.

    Only when nothing is published anywhere is an orphan root correct: commit
    -tree against the empty tree, then point a ref at it.
    """
    if branch_exists(branch):
        return False
    for remote, remote_branch in ((REPO_REMOTE, REPO_BRANCH),
                                  (DEFAULT_REMOTE, "master")):
        if remote not in remotes:
            continue
        if subprocess.run(["git", "-C", ROOT, "remote", "get-url", remote],
                          capture_output=True).returncode:
            continue
        if subprocess.run(["git", "-C", ROOT, "fetch", remote, remote_branch],
                          capture_output=True).returncode:
            continue
        head = git("rev-parse", "FETCH_HEAD")
        git("branch", branch, head)
        print(f"  adopted published {remote}/{remote_branch} ({head[:9]}) as "
              f"{branch}; regenerating on top of it")
        return True
    sha = git("-c", "user.name=relaynet2 automation",
                  "-c", "user.email=relaynet2-ci@localhost",
              "commit-tree", EMPTY_TREE, "-m",
              f"Initialise {branch}: generated Overleaf project root")
    git("branch", branch, sha)
    return True


def restore_preserved(wt, commit):
    """Carry the PRESERVED folders, and the README sections on them, over from `commit`."""
    present = [d for d in PRESERVED if git("ls-tree", "--name-only", commit, "--", d)]
    if present:
        subprocess.run(["git", "-C", wt, "checkout", "--quiet", commit, "--", *present],
                       check=True)
    shown = subprocess.run(["git", "-C", ROOT, "show", f"{commit}:README.md"],
                           capture_output=True, text=True, encoding="utf-8")
    if shown.returncode == 0:
        path = os.path.join(wt, "README.md")
        with open(path, encoding="utf-8") as fh:
            generated = fh.read()
        merged = readme_with_preserved(generated, shown.stdout)
        if merged != generated:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(merged)
    return present


def publish(branch, mode, keep_from=None):
    """Rebuild the branch's tree from thesis/. Returns (changed, sha, n_files).

    The PRESERVED folders are taken from `keep_from` (default: the branch tip),
    normally the published head, so that a stale local branch cannot remove or
    roll back what was added in the published repository.
    """
    man = manifest()
    wt = tempfile.mkdtemp(prefix="overleaf_wt_")
    os.rmdir(wt)                       # git worktree add wants a fresh path
    git("worktree", "add", "--quiet", wt, branch)
    try:
        for entry in os.listdir(wt):
            if entry == ".git":
                continue
            p = os.path.join(wt, entry)
            shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
        stage(wt, mode, man)
        restore_preserved(wt, keep_from or branch)

        subprocess.run(["git", "-C", wt, "add", "-A"], check=True)
        staged = subprocess.run(["git", "-C", wt, "diff", "--cached", "--quiet"])
        n_files = len(subprocess.run(
            ["git", "-C", wt, "ls-files"], capture_output=True, text=True,
            check=True).stdout.split())
        if staged.returncode == 0:
            return False, git("rev-parse", branch), n_files

        src = git("rev-parse", "--short", "HEAD")
        subject = git("log", "-1", "--format=%s", "HEAD")
        subprocess.run(
            ["git", "-C", wt, "commit", "--quiet", "-m",             f"Thesis at {src} ({mode})\n\n"
             f"Generated by scripts/overleaf_sync.py from thesis/ at {src}: "
             f"{subject}\n"
             f"{len(man['chapters'])} chapters, {len(man['figures'])} figures, "
             f"{len(man['styles'])} local style file(s).\n"
             f"Do not edit this branch by hand -- it is regenerated in full, "
             f"except {', '.join(d + '/' for d in PRESERVED)}, which are carried "
             f"over from the published head."],
            check=True)
        return True, git("rev-parse", branch), n_files
    finally:
        git("worktree", "remove", "--force", wt, check=False)


def published_head(remote, remote_branch):
    """The commit at remote/remote_branch, or None if it cannot be fetched."""
    if subprocess.run(["git", "-C", ROOT, "remote", "get-url", remote],
                      capture_output=True).returncode:
        return None
    if subprocess.run(["git", "-C", ROOT, "fetch", remote, remote_branch],
                      capture_output=True).returncode:
        return None
    return git("rev-parse", "FETCH_HEAD")


def adopt_preserved_only(branch, head):
    """Fast-forward `branch` to `head` if the commits it lacks touch only PRESERVED or README.md.

    Such commits are additions made in the published repository, not Overleaf
    edits of the thesis, and the next publish keeps them anyway. Adopting them
    keeps the push a fast-forward; refusing them would leave --force, the switch
    that discards real Overleaf edits, as the only way through. A head that has
    diverged from the branch, or that changes any other path, is left to the
    overwrite guard in push(). Returns True if the branch moved.
    """
    tip = git("rev-parse", branch)
    if tip == head:
        return False
    if subprocess.run(["git", "-C", ROOT, "merge-base", "--is-ancestor", tip, head]).returncode:
        return False
    # --no-renames: a rename out of chapters/ into supplements/ must count as a chapter change.
    paths = [p for p in git("diff", "--no-renames", "--name-only", tip, head).splitlines() if p]
    if not all(preserved_path(p) or p == "README.md" for p in paths):
        return False
    log = git("log", "--oneline", f"{tip}..{head}")
    git("update-ref", f"refs/heads/{branch}", head, tip)
    print(f"  adopted {len(log.splitlines())} published commit(s) that touch only "
          f"{', '.join(d + '/' for d in PRESERVED)} or README.md:\n{log}")
    return True


def push(branch, remote, force, remote_branch="master", hint=None):
    """Publish `branch` to `remote`'s `remote_branch`, refusing to clobber.

    Two publish targets share this path, because both can receive edits made in
    the Overleaf editor and both must refuse to overwrite them:

      overleaf     Overleaf's own git remote; its only branch is master.
      thesis-repo  a GitHub repository whose root is the project, linked to
                   Overleaf through Menu -> GitHub. Overleaf's GitHub
                   integration pushes editor changes *back* into that
                   repository, so the guard matters more here, not less.
    """
    if subprocess.run(["git", "-C", ROOT, "remote", "get-url", remote],
                      capture_output=True).returncode:
        raise SystemExit(
            f"ERROR: no '{remote}' remote. See thesis/OVERLEAF_SYNC.md:\n"
            f"  {hint or f'git remote add {remote} https://git.overleaf.com/<project-id>'}")

    ref = f"{remote}/{remote_branch}"
    fetched = subprocess.run(["git", "-C", ROOT, "fetch", remote, remote_branch],
                             capture_output=True, text=True)
    if fetched.returncode:
        # An empty repository has no branch to fetch yet; that is the normal
        # first publish, not a failure worth blocking on.
        print(f"  note: could not fetch {ref} (new or empty target?), "
              f"pushing without the overwrite check")
    else:
        head = git("rev-parse", "FETCH_HEAD")
        ahead = git("rev-list", f"{branch}..{head}")
        if ahead and not force:
            n = len(ahead.split())
            log = git("log", "--oneline", f"{branch}..{head}")
            raise SystemExit(
                f"REFUSING TO PUSH: {ref} has {n} commit(s) this branch does "
                f"not have -- edits made in Overleaf:\n{log}\n\n"
                f"This sync is one-way: annotations are stripped on the way "
                f"out, so those edits cannot be replayed into thesis/ "
                f"automatically. Port them into thesis/ by hand, re-run this "
                f"script, then push. To discard them instead: --force. "
                f"Either way, {', '.join(d + '/' for d in PRESERVED)} and the "
                f"README sections on them are kept from the published head.")

    print(f">> Pushing {branch} to {ref} ...")
    subprocess.run(["git", "-C", ROOT, "push", remote,
                    f"{branch}:{remote_branch}", *(["--force"] if force else [])],
                   check=True)


def push_origin(branch):
    """Mirror the generated branch to origin as well.

    Overleaf's remote is the publish target; origin is where the rest of the
    project lives, so keeping a copy there makes the published state visible
    (and recoverable) without Overleaf credentials. The branch is append-only,
    so this fast-forwards.
    """
    print(f">> Mirroring {branch} to origin ...")
    subprocess.run(["git", "-C", ROOT, "push", "origin", branch], check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--push", action="store_true", help="push the branch to Overleaf")
    ap.add_argument("--force", action="store_true",
                    help="push even if Overleaf has edits this branch lacks (discards them)")
    ap.add_argument("--branch", default=DEFAULT_BRANCH)
    ap.add_argument("--remote", default=DEFAULT_REMOTE)
    ap.add_argument("--mode", default="clean", choices=("clean", "annotated"),
                    help="clean (default) strips the \\REV fix records")
    ap.add_argument("--repo", action="store_true",
                    help=f"publish to the '{REPO_REMOTE}' remote's "
                         f"{REPO_BRANCH} branch -- a GitHub repository whose "
                         f"root is the project, for Overleaf's GitHub integration")
    ap.add_argument("--repo-remote", default=REPO_REMOTE)
    ap.add_argument("--repo-branch", default=REPO_BRANCH)
    ap.add_argument("--origin", action="store_true",
                    help="also mirror the branch to origin (visibility/backup copy)")
    ap.add_argument("--show", action="store_true",
                    help="list what the project resolves to and exit")
    a = ap.parse_args()

    if a.show:
        man = manifest()
        print(f"main.tex + {len(man['chapters'])} chapters + references.bib")
        for c in man["chapters"]:
            print(f"    chapters/{c}.tex")
        print(f"  {len(man['figures'])} figures, "
              f"styles: {', '.join(man['styles']) or 'none'}")
        return 0

    if ensure_branch(a.branch):
        print(f"  created branch {a.branch}")
    # The published head is where the PRESERVED folders live. --repo is this
    # project's route; with both --repo and --push, its folders travel to both.
    keep_from = None
    for wanted, remote, remote_branch in ((a.repo, a.repo_remote, a.repo_branch),
                                          (a.push, a.remote, "master")):
        if wanted and keep_from is None:
            keep_from = published_head(remote, remote_branch)
    if keep_from:
        adopt_preserved_only(a.branch, keep_from)
    changed, sha, n_files = publish(a.branch, a.mode, keep_from)
    print(f"  {a.branch} {'updated' if changed else 'already current'} "
          f"at {sha[:9]}: {n_files} files ({a.mode})")

    if a.origin:
        push_origin(a.branch)
    if a.repo:
        push(a.branch, a.repo_remote, a.force,
             remote_branch=a.repo_branch, hint=REPO_HINT)
    if a.push:
        push(a.branch, a.remote, a.force)
    elif not (a.origin or a.repo):
        print(f"  not pushed. To publish:  python3 scripts/overleaf_sync.py --push")
    return 0


if __name__ == "__main__":
    sys.exit(main())
