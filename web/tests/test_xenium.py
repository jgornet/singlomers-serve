"""Tests for Xenium archive extraction, safety checks, and conversion (T2)."""

from __future__ import annotations

import io
import tarfile
import zipfile
from pathlib import Path

import httpx
import pytest

from singlomers_web.app import create_app
from singlomers_web.samples import BadSample, TooLarge
from singlomers_web.settings import Settings
from singlomers_web.xenium import members
from tests.xenium_fixture import pack_tar, pack_zip, write_xenium_dir


async def test_xenium_three_archive_formats_dedup_and_clean_tmp(tmp_path: Path) -> None:
    src = write_xenium_dir(tmp_path / "src", cells=16, genes=6, controls=2)
    zpath = pack_zip(src, tmp_path / "x.zip")
    tpath = pack_tar(src, tmp_path / "x.tar", gz=False)
    gpath = pack_tar(src, tmp_path / "x.tar.gz", gz=True)

    data = tmp_path / "data"
    app = create_app(Settings(data_dir=data))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client:
            r_zip = await client.put(
                "/api/samples?name=sec.zip&min_counts=20",
                content=zpath.read_bytes(),
                headers={"Content-Type": "application/zip"},
            )
            r_tar = await client.put(
                "/api/samples?name=sec.tar&min_counts=20",
                content=tpath.read_bytes(),
                headers={"Content-Type": "application/x-tar"},
            )
            r_gz = await client.put(
                "/api/samples?name=sec.tar.gz&min_counts=20",
                content=gpath.read_bytes(),
                headers={"Content-Type": "application/gzip"},
            )
            assert r_zip.status_code == 200
            assert r_tar.status_code == 200
            assert r_gz.status_code == 200
            s_zip, s_tar, s_gz = r_zip.json(), r_tar.json(), r_gz.json()
            assert s_zip["id"] == s_tar["id"] == s_gz["id"]
            assert s_zip["source"] == "xenium"
            assert s_zip["cells"] == 13
            assert s_zip["genes"] == 6
            assert s_zip["conversion"] == {
                "min_counts": 20,
                "cells_before": 16,
                "cells": 13,
                "features_left_out": 2,
            }
            assert s_zip["summary"]["detected_scale"] == "raw_counts"
            assert any(
                c["code"] == "normalization_scale" and c["action"] == "run_qc" for c in s_zip["summary"]["checks"]
            )
            assert list((data / "tmp").iterdir()) == []

            # Different min_counts produces a distinct sample ID
            r_low = await client.put(
                "/api/samples?name=sec.zip&min_counts=1",
                content=zpath.read_bytes(),
                headers={"Content-Type": "application/zip"},
            )
            assert r_low.status_code == 200
            assert r_low.json()["cells"] == 16
            assert r_low.json()["id"] != s_zip["id"]
            assert list((data / "tmp").iterdir()) == []


def test_archive_safety_errors(tmp_path: Path) -> None:
    src = write_xenium_dir(tmp_path / "src")
    # Missing member
    missing_zip = tmp_path / "missing.zip"
    with zipfile.ZipFile(missing_zip, "w") as zf:
        zf.write(src / "cells.csv.gz", "cells.csv.gz")
    out1 = tmp_path / "out1"
    out1.mkdir()
    with pytest.raises(BadSample, match="cell_feature_matrix.h5"):
        members(missing_zip, out1, 10_000_000)

    # Duplicate member name
    dup_zip = tmp_path / "dup.zip"
    with zipfile.ZipFile(dup_zip, "w") as zf:
        zf.write(src / "cell_feature_matrix.h5", "a/cell_feature_matrix.h5")
        zf.write(src / "cell_feature_matrix.h5", "b/cell_feature_matrix.h5")
        zf.write(src / "cells.csv.gz", "a/cells.csv.gz")
    out2 = tmp_path / "out2"
    out2.mkdir()
    with pytest.raises(BadSample, match="2 files with the name"):
        members(dup_zip, out2, 10_000_000)

    # Path traversal member (`..`) is written safely to flat target name inside out_dir
    trav_tar = tmp_path / "trav.tar"
    with tarfile.open(trav_tar, "w") as tf:
        tf.add(src / "cell_feature_matrix.h5", arcname="../../evil/cell_feature_matrix.h5")
        tf.add(src / "cells.csv.gz", arcname="../../evil/cells.csv.gz")
    out3 = tmp_path / "out3"
    out3.mkdir()
    found, _ = members(trav_tar, out3, 10_000_000)
    assert set(found.values()) == {out3 / "cell_feature_matrix.h5", out3 / "cells.csv.gz"}

    # Link member in tar is ignored (so missing real member fails with BadSample)
    link_tar = tmp_path / "link.tar"
    with tarfile.open(link_tar, "w") as tf:
        sym = tarfile.TarInfo("cells.csv.gz")
        sym.type = tarfile.SYMTYPE
        sym.linkname = "/etc/passwd"
        tf.addfile(sym)
        tf.add(src / "cell_feature_matrix.h5", arcname="cell_feature_matrix.h5")
    out4 = tmp_path / "out4"
    out4.mkdir()
    with pytest.raises(BadSample, match="cells.csv.gz"):
        members(link_tar, out4, 10_000_000)

    # Decompressed size limit triggers TooLarge
    big_zip = tmp_path / "big.zip"
    with zipfile.ZipFile(big_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("cell_feature_matrix.h5", b"0" * 50_000)
        zf.writestr("cells.csv.gz", io.BytesIO(b"x" * 100).getvalue())
    out5 = tmp_path / "out5"
    out5.mkdir()
    with pytest.raises(TooLarge):
        members(big_zip, out5, 1024)
