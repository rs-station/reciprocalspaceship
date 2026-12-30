"""Regression tests for path-like reflection and map filenames (GH#341)."""

from pathlib import Path

import gemmi
import msgpack
import numpy as np
import pytest
from pandas.testing import assert_frame_equal

import reciprocalspaceship as rs


class FspathOnly:
    """A path-like object whose str() is not its filesystem path."""

    def __init__(self, path):
        self.path = str(path)

    def __fspath__(self):
        return self.path


@pytest.fixture(params=[Path, FspathOnly])
def pathlike(request):
    return request.param


def assert_same_dataset(actual, expected):
    assert_frame_equal(actual, expected)
    assert actual.spacegroup == expected.spacegroup
    assert actual.cell == expected.cell
    assert actual.merged == expected.merged
    assert actual.wavelength == expected.wavelength


def test_mtz_read_pathlike(IOtest_mtz, pathlike):
    expected = rs.read_mtz(IOtest_mtz)
    assert_same_dataset(rs.read_mtz(pathlike(IOtest_mtz)), expected)


def test_mtz_write_pathlike(data_hewl, tmp_path, pathlike):
    expected_path = tmp_path / "str.mtz"
    actual_path = tmp_path / "path like.mtz"
    data_hewl.write_mtz(str(expected_path))
    data_hewl.write_mtz(pathlike(actual_path))
    assert actual_path.read_bytes() == expected_path.read_bytes()


def test_cif_read_pathlike(IOtest_cif, pathlike):
    expected = rs.read_cif(IOtest_cif)
    assert_same_dataset(rs.read_cif(pathlike(IOtest_cif)), expected)


def test_ccp4_write_pathlike(tmp_path, pathlike):
    sg = gemmi.SpaceGroup(1)
    cell = gemmi.UnitCell(10, 20, 30, 90, 90, 90)
    data = np.arange(10 * 20 * 30, dtype=np.float32).reshape(10, 20, 30)
    expected_path = tmp_path / "str.map"
    actual_path = tmp_path / "path like.map"
    rs.io.write_ccp4_map(data, str(expected_path), cell, sg)
    rs.io.write_ccp4_map(data, pathlike(actual_path), cell, sg)
    assert actual_path.read_bytes() == expected_path.read_bytes()
    restored = gemmi.read_ccp4_map(str(actual_path))
    assert restored.grid.unit_cell == cell
    assert restored.grid.spacegroup == sg


def test_precognition_read_pathlike(IOtest_ii, IOtest_log, pathlike):
    expected = rs.read_precognition(IOtest_ii, logfile=IOtest_log)
    actual = rs.read_precognition(pathlike(IOtest_ii), logfile=pathlike(IOtest_log))
    assert_same_dataset(actual, expected)


def test_precognition_pathlike_invalid_suffix(IOtest_mtz, pathlike):
    with pytest.raises(ValueError, match=r"only supports"):
        rs.read_precognition(pathlike(IOtest_mtz))


def test_crystfel_read_pathlike(pathlike):
    path = Path(__file__).parent / "../data/crystfel/crystfel.stream"
    expected = rs.read_crystfel(str(path), num_cpus=1)
    actual = rs.read_crystfel(pathlike(path), num_cpus=1)
    assert_same_dataset(actual, expected)


def test_crystfel_pathlike_invalid_suffix(IOtest_mtz, pathlike):
    with pytest.raises(ValueError, match=r"should end with .stream"):
        rs.read_crystfel(pathlike(IOtest_mtz))


def test_dials_read_pathlike(tmp_path, pathlike):
    # Two synthetic reflections with the standard DIALS msgpack layout.
    hkl = np.array([[1, 2, 3], [2, 3, 4]], dtype=np.int32)
    intensity = np.array([1.0, 2.0])
    ids = np.array([0, 0], dtype=np.int32)
    data = {
        "miller_index": ("cctbx::miller::index<>", (2, hkl.tobytes())),
        "intensity.sum.value": ("double", (2, intensity.tobytes())),
        "id": ("int", (2, ids.tobytes())),
    }
    path = tmp_path / "test.refl"
    path.write_bytes(
        msgpack.packb(
            ("dials::af::reflection_table", 1, {"data": data, "identifiers": {0: "e"}})
        )
    )
    expected = rs.io.read_dials_stills(str(path))
    assert_same_dataset(rs.io.read_dials_stills(pathlike(path)), expected)
    assert_same_dataset(rs.io.read_dials_stills([pathlike(path)]), expected)
