"""Tests for Git experiment provenance."""

import subprocess
from pathlib import Path

import pytest

from src.utils import get_git_info


def run_git(repository, *arguments):
    """Execute a Git command in an isolated test repository."""
    return subprocess.check_output(
        ["git", "-C", str(repository), *arguments],
        text=True,
        stderr=subprocess.PIPE,
    ).strip()


@pytest.fixture(name="repository")
def fixture_repository(tmp_path):
    """Create an isolated Git repository with an initial commit."""
    repo = tmp_path / "repository"
    repo.mkdir()

    run_git(repo, "init", "-b", "test-branch")
    run_git(repo, "config", "user.name", "Test User")
    run_git(repo, "config", "user.email", "test@example.com")
    run_git(repo, "config", "commit.gpgsign", "false")

    (repo / "tracked.txt").write_text("original\n")
    (repo / ".gitignore").write_text("ignored.txt\n")

    run_git(repo, "add", ".")
    run_git(repo, "commit", "-m", "Initial test commit")

    return repo


def assert_unavailable(info):
    """Verify unavailable provenance uses explicit null values."""
    assert info == {
        "available": False,
        "commit": None,
        "branch": None,
        "dirty": None,
    }


def test_clean_repository(repository):
    """Verify provenance for a clean Git repository."""
    info = get_git_info(repository)

    assert info == {
        "available": True,
        "commit": run_git(repository, "rev-parse", "HEAD"),
        "branch": "test-branch",
        "dirty": False,
    }


def test_modified_tracked_file(repository):
    """Detect modifications to tracked files."""
    (repository / "tracked.txt").write_text("modified\n")

    info = get_git_info(repository)

    assert info["available"] is True
    assert info["dirty"] is True


def test_untracked_file(repository):
    """Detect untracked files."""
    (repository / "untracked.txt").write_text("new file\n")

    assert get_git_info(repository)["dirty"] is True


def test_staged_changes(repository):
    """Detect staged but uncommitted changes."""
    (repository / "tracked.txt").write_text("staged\n")

    run_git(repository, "add", "tracked.txt")

    assert get_git_info(repository)["dirty"] is True


def test_ignored_file(repository):
    """Exclude ignored files from working-tree status."""
    (repository / "ignored.txt").write_text("ignored\n")

    assert get_git_info(repository)["dirty"] is False


def test_detached_head(repository):
    """Record a commit without an active branch."""
    commit = run_git(repository, "rev-parse", "HEAD")

    run_git(repository, "checkout", "--detach", commit)

    info = get_git_info(repository)

    assert info["available"] is True
    assert info["commit"] == commit
    assert info["branch"] is None
    assert info["dirty"] is False


def test_outside_repository(tmp_path, monkeypatch):
    """Handle execution outside a Git repository."""
    monkeypatch.setenv(
        "GIT_CEILING_DIRECTORIES",
        str(tmp_path.parent),
    )

    assert_unavailable(get_git_info(tmp_path))


@pytest.mark.parametrize(
    "error",
    [
        FileNotFoundError("Git executable unavailable"),
        PermissionError("Git execution denied"),
        subprocess.CalledProcessError(128, ["git"]),
        subprocess.TimeoutExpired(["git"], 5),
    ],
)
def test_git_command_failure(repository, monkeypatch, error):
    """Handle Git execution failures without stopping training."""

    def fail_command(*_args, **_kwargs):
        """Simulate an unsuccessful Git command."""
        raise error

    monkeypatch.setattr(subprocess, "run", fail_command)

    assert_unavailable(get_git_info(repository))


def test_default_repository_path(monkeypatch):
    """Resolve the source repository independently of cwd."""
    calls = []

    def mock_git(directory, *arguments):
        """Capture the resolved repository and return Git output."""
        calls.append((directory, arguments))

        responses = {
            ("rev-parse", "HEAD"): "a" * 40,
            ("branch", "--show-current"): "test-branch",
            (
                "status",
                "--porcelain",
                "--untracked-files=normal",
            ): "",
        }

        return responses[arguments]

    monkeypatch.setattr("src.utils._run_git", mock_git)

    info = get_git_info()

    expected_root = Path(__file__).resolve().parents[1]

    assert len(calls) == 3
    assert all(directory == expected_root for directory, _ in calls)
    assert info["available"] is True
    assert info["commit"] == "a" * 40
    assert info["branch"] == "test-branch"
    assert info["dirty"] is False
