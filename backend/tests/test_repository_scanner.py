import io
from pathlib import Path

import pytest

from app.services.repository_scanner import (
    LANGUAGE_EXTENSIONS,
    RepositoryScanner,
    ScanConfig,
)


def create_file(root: Path, relative_path: str, content: bytes) -> Path:
    file_path = root / relative_path
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_bytes(content)
    return file_path


def test_scan_discovers_supported_languages(tmp_path):
    extensions = {
        ".py": "python",
        ".js": "javascript",
        ".jsx": "javascript",
        ".ts": "typescript",
        ".tsx": "typescript",
        ".java": "java",
        ".cpp": "cpp",
        ".hpp": "cpp",
    }

    for extension in extensions:
        create_file(tmp_path, f"src/example{extension}", b"line one\n")

    result = RepositoryScanner().scan(tmp_path)

    discovered = {Path(item.path).suffix: item.language for item in result.files}

    assert discovered == extensions
    assert result.total_files == len(extensions)


def test_language_extension_mapping_is_complete():
    expected_extensions = {
        ".py",
        ".pyi",
        ".js",
        ".jsx",
        ".mjs",
        ".cjs",
        ".ts",
        ".tsx",
        ".mts",
        ".cts",
        ".java",
        ".cc",
        ".cpp",
        ".cxx",
        ".h",
        ".hh",
        ".hpp",
        ".hxx",
    }

    assert set(LANGUAGE_EXTENSIONS) == expected_extensions


def test_scan_discovers_nested_files(tmp_path):
    create_file(tmp_path, "src/api/handlers/user.py", b"def user():\n    pass\n")

    result = RepositoryScanner().scan(tmp_path)

    assert result.total_files == 1
    assert result.files[0].path == "src/api/handlers/user.py"


def test_scan_returns_relative_paths(tmp_path):
    create_file(tmp_path, "main.py", b"print('hello')\n")

    result = RepositoryScanner().scan(tmp_path)

    assert result.files[0].path == "main.py"
    assert str(tmp_path.resolve()) not in result.files[0].path


def test_scan_counts_lines_correctly(tmp_path):
    create_file(tmp_path, "one.py", b"")
    create_file(tmp_path, "two.py", b"one line")
    create_file(tmp_path, "three.py", b"one\n")
    create_file(tmp_path, "four.py", b"one\ntwo\n")
    create_file(tmp_path, "five.py", b"one\ntwo")

    result = RepositoryScanner().scan(tmp_path)

    line_counts = {item.path: item.line_count for item in result.files}

    assert line_counts == {
        "five.py": 2,
        "four.py": 2,
        "one.py": 0,
        "three.py": 1,
        "two.py": 1,
    }


def test_scan_extracts_file_metadata(tmp_path):
    content = b"print('hello')\n"
    create_file(tmp_path, "src/main.py", content)

    result = RepositoryScanner().scan(tmp_path)
    scanned_file = result.files[0]

    assert scanned_file.path == "src/main.py"
    assert scanned_file.language == "python"
    assert scanned_file.extension == ".py"
    assert scanned_file.size_bytes == len(content)
    assert scanned_file.line_count == 1


def test_scan_excludes_default_directories(tmp_path):
    create_file(tmp_path, "main.py", b"print('included')\n")
    create_file(tmp_path, ".git/hooks/hook.py", b"print('excluded')\n")
    create_file(tmp_path, "node_modules/pkg/index.js", b"console.log(1)\n")
    create_file(tmp_path, ".venv/lib/site.py", b"print('excluded')\n")
    create_file(tmp_path, "dist/generated.py", b"print('excluded')\n")

    result = RepositoryScanner().scan(tmp_path)

    assert [item.path for item in result.files] == ["main.py"]


def test_scan_ignores_unsupported_extensions(tmp_path):
    create_file(tmp_path, "README.md", b"# Project\n")
    create_file(tmp_path, "data.json", b'{"key": "value"}')
    create_file(tmp_path, "script.py", b"print('hello')\n")

    result = RepositoryScanner().scan(tmp_path)

    assert [item.path for item in result.files] == ["script.py"]


def test_scan_supports_custom_ignore_patterns(tmp_path):
    create_file(tmp_path, "src/main.py", b"print('included')\n")
    create_file(tmp_path, "src/generated.py", b"print('ignored')\n")
    create_file(tmp_path, "tests/fixture.py", b"print('ignored')\n")

    scanner = RepositoryScanner(
        ScanConfig(
            ignore_patterns=(
                "src/generated.py",
                "tests/",
            )
        )
    )

    result = scanner.scan(tmp_path)

    assert [item.path for item in result.files] == ["src/main.py"]


def test_scan_rejects_oversized_files(tmp_path):
    create_file(tmp_path, "large.py", b"x" * 20)
    create_file(tmp_path, "small.py", b"x\n")

    scanner = RepositoryScanner(ScanConfig(max_file_size_bytes=10))

    result = scanner.scan(tmp_path)

    assert [item.path for item in result.files] == ["small.py"]
    assert len(result.issues) == 1
    assert result.issues[0].path == "large.py"
    assert result.issues[0].reason == "file_too_large"


def test_scan_rejects_file_that_grows_after_initial_stat(tmp_path, monkeypatch):
    file_path = create_file(tmp_path, "growing.py", b"x")
    original_open = Path.open

    def fake_open(path, *args, **kwargs):
        if path == file_path:
            return io.BytesIO(b"x" * 20)
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", fake_open)

    scanner = RepositoryScanner(ScanConfig(max_file_size_bytes=10))
    result = scanner.scan(tmp_path)

    assert result.files == ()
    assert len(result.issues) == 1
    assert result.issues[0].path == "growing.py"
    assert result.issues[0].reason == "file_too_large"


def test_scan_skips_binary_files(tmp_path):
    create_file(tmp_path, "binary.py", b"print('hello')\x00")
    create_file(tmp_path, "valid.py", b"print('valid')\n")

    result = RepositoryScanner().scan(tmp_path)

    assert [item.path for item in result.files] == ["valid.py"]
    assert result.issues[0].reason == "binary_file"


def test_scan_skips_non_utf8_files(tmp_path):
    create_file(tmp_path, "invalid.py", b"\xff\xfe\xfa")
    create_file(tmp_path, "valid.py", b"print('valid')\n")

    result = RepositoryScanner().scan(tmp_path)

    assert [item.path for item in result.files] == ["valid.py"]
    assert result.issues[0].reason == "non_utf8_file"


def test_scan_supports_utf8_bom(tmp_path):
    create_file(tmp_path, "bom.py", b"\xef\xbb\xbfprint('hello')\n")

    result = RepositoryScanner().scan(tmp_path)

    assert result.total_files == 1
    assert result.files[0].line_count == 1


def test_scan_results_are_sorted(tmp_path):
    create_file(tmp_path, "zebra.py", b"pass\n")
    create_file(tmp_path, "alpha.py", b"pass\n")
    create_file(tmp_path, "middle.py", b"pass\n")

    result = RepositoryScanner().scan(tmp_path)

    assert [item.path for item in result.files] == [
        "alpha.py",
        "middle.py",
        "zebra.py",
    ]


def test_scan_language_counts(tmp_path):
    create_file(tmp_path, "one.py", b"pass\n")
    create_file(tmp_path, "two.py", b"pass\n")
    create_file(tmp_path, "three.js", b"console.log(1)\n")

    result = RepositoryScanner().scan(tmp_path)

    assert result.language_counts == {
        "javascript": 1,
        "python": 2,
    }


def test_scan_empty_repository(tmp_path):
    result = RepositoryScanner().scan(tmp_path)

    assert result.total_files == 0
    assert result.total_issues == 0
    assert result.files == ()
    assert result.issues == ()


def test_scan_rejects_missing_repository():
    with pytest.raises(FileNotFoundError):
        RepositoryScanner().scan("/path/that/does/not/exist/codesense")


def test_scan_rejects_file_instead_of_directory(tmp_path):
    file_path = tmp_path / "not-a-directory.py"
    file_path.write_text("pass\n", encoding="utf-8")

    with pytest.raises(NotADirectoryError):
        RepositoryScanner().scan(file_path)


def test_scan_config_rejects_non_positive_file_limit():
    with pytest.raises(ValueError):
        ScanConfig(max_file_size_bytes=0)


def test_scan_does_not_follow_file_symlinks_by_default(tmp_path):
    target = create_file(tmp_path, "target.py", b"print('target')\n")
    link = tmp_path / "linked.py"

    try:
        link.symlink_to(target)
    except (NotImplementedError, OSError):
        pytest.skip("Symbolic links are not available in this environment")

    result = RepositoryScanner().scan(tmp_path)

    assert [item.path for item in result.files] == ["target.py"]


def test_scan_directory_symlink_is_not_followed_by_default(tmp_path):
    external_directory = tmp_path / "external"
    external_directory.mkdir()
    create_file(external_directory, "external.py", b"pass\n")

    link = tmp_path / "linked-directory"

    try:
        link.symlink_to(external_directory, target_is_directory=True)
    except (NotImplementedError, OSError):
        pytest.skip("Directory symbolic links are not available")

    result = RepositoryScanner().scan(tmp_path)

    assert "linked-directory/external.py" not in {item.path for item in result.files}
