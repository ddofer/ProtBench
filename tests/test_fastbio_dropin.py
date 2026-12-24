"""Offline unit tests for fastbio binary resolution and CLI phmmer parsing."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import pytest

import hmmer_baseline
import mmseqs_baseline


def test_resolve_mmseqs_bin_priority(monkeypatch: pytest.MonkeyPatch) -> None:
    """$MMSEQS_BIN wins, then mmseqs-fast, then mmseqs, then bare 'mmseqs'."""
    monkeypatch.setenv("MMSEQS_BIN", "/custom/mmseqs")
    with patch("mmseqs_baseline.shutil.which", return_value="/usr/bin/mmseqs-fast"):
        assert mmseqs_baseline.resolve_mmseqs_bin() == Path("/custom/mmseqs")

    monkeypatch.delenv("MMSEQS_BIN", raising=False)
    with patch(
        "mmseqs_baseline.shutil.which",
        side_effect=lambda name: f"/opt/{name}" if name in ("mmseqs-fast", "mmseqs") else None,
    ):
        assert mmseqs_baseline.resolve_mmseqs_bin() == Path("/opt/mmseqs-fast")

    with patch(
        "mmseqs_baseline.shutil.which",
        side_effect=lambda name: "/opt/mmseqs" if name == "mmseqs" else None,
    ):
        assert mmseqs_baseline.resolve_mmseqs_bin() == Path("/opt/mmseqs")

    with patch("mmseqs_baseline.shutil.which", return_value=None):
        assert mmseqs_baseline.resolve_mmseqs_bin() == Path("mmseqs")


def test_resolve_phmmer_bin_priority(monkeypatch: pytest.MonkeyPatch) -> None:
    """$PHMMER_BIN wins, then jackhmmer-fast on PATH, else None."""
    monkeypatch.setenv("PHMMER_BIN", "/custom/phmmer")
    with patch("hmmer_baseline.shutil.which", return_value="/usr/bin/jackhmmer-fast"):
        assert hmmer_baseline.resolve_phmmer_bin() == Path("/custom/phmmer")

    monkeypatch.delenv("PHMMER_BIN", raising=False)
    with patch(
        "hmmer_baseline.shutil.which",
        side_effect=lambda name: "/usr/bin/jackhmmer-fast" if name == "jackhmmer-fast" else None,
    ):
        assert hmmer_baseline.resolve_phmmer_bin() == Path("/usr/bin/jackhmmer-fast")

    with patch("hmmer_baseline.shutil.which", return_value=None):
        assert hmmer_baseline.resolve_phmmer_bin() is None


def test_parse_phmmer_tblout_sorts_and_caps(tmp_path: Path) -> None:
    """Comments are skipped, hits sort by descending bitscore, and max_hits caps."""
    tbl = tmp_path / "hits.tbl"
    tbl.write_text(
        "# target_name accession query_name accession E-value score\n"
        "2 - 0 - 1e-5 30.5 0.0\n"
        "1 - 0 - 1e-20 90.0 0.0\n"
        "3 - 0 - 1e-10 55.0 0.0\n"
        "0 - 1 - 1e-15 70.0 0.0\n"
        "# footer\n"
    )
    hits = hmmer_baseline.parse_phmmer_tblout(tbl, max_hits=2)
    assert hits == {
        0: [(1, 90.0), (3, 55.0)],
        1: [(0, 70.0)],
    }


@pytest.mark.parametrize(
    ("binary_name", "expect_subcmd"),
    [
        ("jackhmmer-fast", True),
        ("phmmer", False),
    ],
)
def test_phmmer_hits_cli_command_and_sanitization(
    binary_name: str, expect_subcmd: bool
) -> None:
    """CLI backend prepends 'phmmer' for jackhmmer-fast and sanitizes FASTA."""
    captured: dict[str, object] = {}

    def fake_run(cmd: list[str], check: bool) -> None:
        assert check is True
        captured["cmd"] = cmd
        q_path = Path(cmd[-2])
        t_path = Path(cmd[-1])
        captured["q_fa"] = q_path.read_text()
        captured["t_fa"] = t_path.read_text()
        tbl_path = Path(cmd[cmd.index("--tblout") + 1])
        tbl_path.write_text("0 - 0 - 1e-10 42.0 0.0\n")

    with patch("hmmer_baseline.subprocess.run", side_effect=fake_run):
        hits = hmmer_baseline._phmmer_hits_cli(
            ["ac|d", ""],
            ["MKTA"],
            Path(f"/bin/{binary_name}"),
            cpus=4,
            E=10.0,
            max_hits=5,
        )

    assert hits == {0: [(0, 42.0)]}
    cmd = captured["cmd"]
    assert isinstance(cmd, list)
    expected_bin = str(Path(f"/bin/{binary_name}"))
    if expect_subcmd:
        assert cmd[:2] == [expected_bin, "phmmer"]
    else:
        assert cmd[0] == expected_bin
        assert cmd[1] != "phmmer"
    assert cmd[cmd.index("-o") + 1] == os.devnull
    assert captured["q_fa"] == ">0\nACXD\n>1\nX\n"
    assert captured["t_fa"] == ">0\nMKTA\n"


def test_phmmer_hits_auto_and_fastbio_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    """engine='auto' uses CLI when resolved; engine='fastbio' fails if missing."""
    fake_bin = Path("/bin/jackhmmer-fast")
    with (
        patch("hmmer_baseline.resolve_phmmer_bin", return_value=fake_bin),
        patch(
            "hmmer_baseline._phmmer_hits_cli", return_value={0: [(0, 12.3)]}
        ) as mock_cli,
    ):
        assert hmmer_baseline.phmmer_hits(["MK"], ["MK"], cpus=2, engine="auto") == {
            0: [(0, 12.3)]
        }
        mock_cli.assert_called_once()

    with (
        patch("hmmer_baseline.resolve_phmmer_bin", return_value=None),
        pytest.raises(FileNotFoundError, match="jackhmmer-fast"),
    ):
        hmmer_baseline.phmmer_hits(["MK"], ["MK"], cpus=2, engine="fastbio")
