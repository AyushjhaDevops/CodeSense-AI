import hashlib
import io
from pathlib import Path

import pytest

from app.schemas.chunking import ChunkingIssue
from app.services.code_chunker import CodeChunker
from app.services.repository_scanner import (
    RepositoryScanner,
    ScannedFile,
    ScanResult,
)


def create_file(root: Path, relative_path: str, content: bytes) -> None:
    file_path = root / relative_path
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_bytes(content)


def test_chunker_extracts_declarations_from_repository(tmp_path):
    create_file(
        tmp_path,
        "src/calculator.py",
        b"def add(a, b):\n    return a + b\n",
    )
    create_file(
        tmp_path,
        "src/greeter.js",
        b"function greet(name) {\n    return name;\n}\n",
    )

    scan = RepositoryScanner().scan(tmp_path)
    result = CodeChunker().chunk(scan)

    assert result.scanned_file_count == 2
    assert result.parsed_file_count == 2
    assert result.total_chunks == 2
    assert result.total_issues == 0
    assert {chunk.symbol_name for chunk in result.chunks} == {
        "add",
        "greet",
    }


def test_chunker_preserves_relative_paths(tmp_path):
    create_file(
        tmp_path,
        "src/math.py",
        b"def add(a, b):\n    return a + b\n",
    )

    result = CodeChunker().chunk(RepositoryScanner().scan(tmp_path))

    assert result.chunks[0].file_path == "src/math.py"


def test_chunker_supports_utf8_bom_and_preserves_byte_offsets(tmp_path):
    source = b"\xef\xbb\xbfdef greet():\n    return 'hello'\n"
    create_file(tmp_path, "bom.py", source)

    scan = RepositoryScanner().scan(tmp_path)
    result = CodeChunker().chunk(scan)

    assert result.parsed_file_count == 1
    assert result.syntax_error_file_count == 0
    assert result.issues == ()
    assert len(result.chunks) == 1

    chunk = result.chunks[0]

    assert chunk.symbol_name == "greet"
    assert chunk.start_byte == 3
    assert chunk.content == "def greet():\n    return 'hello'"
    assert source[chunk.start_byte : chunk.end_byte] == chunk.content.encode()


def test_chunker_handles_empty_repository(tmp_path):
    result = CodeChunker().chunk(RepositoryScanner().scan(tmp_path))

    assert result.chunks == ()
    assert result.issues == ()
    assert result.scanned_file_count == 0
    assert result.parsed_file_count == 0


def test_chunker_preserves_scan_issues(tmp_path):
    create_file(tmp_path, "valid.py", b"def valid():\n    pass\n")
    create_file(tmp_path, "binary.py", b"print('bad')\x00")

    scan = RepositoryScanner().scan(tmp_path)
    result = CodeChunker().chunk(scan)

    assert result.parsed_file_count == 1
    assert len(result.scan_issues) == 1
    assert result.scan_issues[0].reason == "binary_file"


def test_chunker_reports_syntax_errors_and_preserves_chunks(tmp_path):
    create_file(
        tmp_path,
        "broken.py",
        b"def valid():\n    pass\n\ndef broken(:\n    pass\n",
    )

    result = CodeChunker().chunk(RepositoryScanner().scan(tmp_path))

    assert result.parsed_file_count == 1
    assert result.syntax_error_file_count == 1
    assert result.total_syntax_errors > 0
    assert any(chunk.symbol_name == "valid" for chunk in result.chunks)
    assert any(issue.reason == "syntax_errors" for issue in result.issues)


def test_chunker_reports_same_size_file_change_after_scan(tmp_path):
    original_content = b"def first():\n    pass\n"
    changed_content = b"def other():\n    pass\n"

    assert len(original_content) == len(changed_content)

    create_file(tmp_path, "example.py", original_content)

    scan = RepositoryScanner().scan(tmp_path)
    (tmp_path / "example.py").write_bytes(changed_content)

    result = CodeChunker().chunk(scan)

    assert result.parsed_file_count == 0
    assert result.chunks == ()
    assert result.issues == (ChunkingIssue("example.py", "file_changed_since_scan"),)


def test_chunker_reports_missing_file(tmp_path):
    create_file(tmp_path, "example.py", b"def example():\n    pass\n")
    scan = RepositoryScanner().scan(tmp_path)
    (tmp_path / "example.py").unlink()

    result = CodeChunker().chunk(scan)

    assert result.issues == (ChunkingIssue("example.py", "file_not_found"),)


def test_chunker_rejects_path_outside_repository(tmp_path):
    outside = tmp_path.parent / "outside.py"
    outside.write_text("def outside():\n    pass\n", encoding="utf-8")

    scanned_file = ScannedFile(
        path="../outside.py",
        language="python",
        extension=".py",
        size_bytes=outside.stat().st_size,
        line_count=2,
        content_hash=hashlib.sha256(outside.read_bytes()).hexdigest(),
    )
    scan = ScanResult(
        root_path=str(tmp_path),
        files=(scanned_file,),
        issues=(),
    )

    result = CodeChunker().chunk(scan)

    assert result.chunks == ()
    assert result.issues[0].reason == "invalid_relative_path"


def test_chunker_rejects_symlinked_source_file(tmp_path):
    target = tmp_path / "target.py"
    target.write_text("def target():\n    pass\n", encoding="utf-8")

    link = tmp_path / "linked.py"

    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("Symlinks are unavailable in this environment.")

    scanned_file = ScannedFile(
        path="linked.py",
        language="python",
        extension=".py",
        size_bytes=target.stat().st_size,
        line_count=2,
        content_hash=hashlib.sha256(target.read_bytes()).hexdigest(),
    )
    scan = ScanResult(
        root_path=str(tmp_path),
        files=(scanned_file,),
        issues=(),
    )

    result = CodeChunker().chunk(scan)

    assert result.chunks == ()
    assert result.issues[0].reason == "symlink_not_allowed"


def test_chunker_reports_language_mismatch(tmp_path):
    create_file(tmp_path, "example.py", b"def example():\n    pass\n")

    scanned_file = ScannedFile(
        path="example.py",
        language="javascript",
        extension=".py",
        size_bytes=(tmp_path / "example.py").stat().st_size,
        line_count=2,
        content_hash=hashlib.sha256((tmp_path / "example.py").read_bytes()).hexdigest(),
    )
    scan = ScanResult(
        root_path=str(tmp_path),
        files=(scanned_file,),
        issues=(),
    )

    result = CodeChunker().chunk(scan)

    assert result.chunks == ()
    assert result.issues[0].reason == "language_mismatch"


def test_chunker_sorts_chunks_deterministically(tmp_path):
    create_file(tmp_path, "z.py", b"def zebra():\n    pass\n")
    create_file(tmp_path, "a.py", b"def alpha():\n    pass\n")

    result = CodeChunker().chunk(RepositoryScanner().scan(tmp_path))

    assert [chunk.file_path for chunk in result.chunks] == ["a.py", "z.py"]


def test_chunker_counts_chunks_by_language(tmp_path):
    create_file(tmp_path, "one.py", b"def first():\n    pass\n")
    create_file(tmp_path, "two.py", b"def second():\n    pass\n")
    create_file(tmp_path, "three.js", b"function third() {}\n")

    result = CodeChunker().chunk(RepositoryScanner().scan(tmp_path))

    assert result.language_chunk_counts == {
        "javascript": 1,
        "python": 2,
    }


def test_chunker_bounds_read_when_file_grows_after_scan(tmp_path, monkeypatch):
    original_content = b"def example():\n    pass\n"
    create_file(tmp_path, "example.py", original_content)

    scan = RepositoryScanner().scan(tmp_path)
    file_path = tmp_path / "example.py"
    original_open = Path.open
    requested_read_sizes = []

    def fake_open(path, *args, **kwargs):
        if path == file_path:

            class GrowingFile(io.BytesIO):
                def read(self, size=-1):
                    requested_read_sizes.append(size)
                    return super().read(size)

            return GrowingFile(b"x" * 100_000)

        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", fake_open)

    result = CodeChunker().chunk(scan)

    expected_size = scan.files[0].size_bytes

    assert requested_read_sizes == [expected_size + 1]
    assert result.parsed_file_count == 0
    assert result.chunks == ()
    assert result.issues == (ChunkingIssue("example.py", "file_changed_since_scan"),)
