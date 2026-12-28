import numpy as np
import pytest

import reciprocalspaceship as rs


@pytest.mark.parametrize("fraction", [0.05, 0.10, 0.15])
@pytest.mark.parametrize("ccp4_convention", [False, True])
@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize("seed", [None, 2022])
def test_add_rfree(data_fmodel, fraction, ccp4_convention, inplace, seed):
    """
    Test rs.utils.add_rfree
    """
    data_copy = data_fmodel.copy()
    rfree = rs.utils.add_rfree(
        data_fmodel,
        fraction=fraction,
        ccp4_convention=ccp4_convention,
        inplace=inplace,
        seed=seed,
    )

    if ccp4_convention:
        label_name = "FreeR_flag"
        test_val = 0
    else:
        label_name = "R-free-flags"
        test_val = 1

    assert label_name in rfree.columns
    assert isinstance(rfree[label_name].dtype, rs.MTZIntDtype)
    assert np.sum(rfree.loc[:, label_name] == test_val) == int(
        np.round(fraction * len(rfree))
    )

    if inplace:
        assert id(data_fmodel) == id(rfree)
        assert label_name in data_fmodel.columns
        assert np.all(data_copy == rfree.loc[:, rfree.columns != label_name])
    else:
        assert id(data_fmodel) != id(rfree)
        assert label_name not in data_fmodel.columns
        assert np.all(data_fmodel == data_copy)
        assert np.all(data_fmodel == rfree.loc[:, rfree.columns != label_name])

    repeat_rfree = rs.utils.add_rfree(
        data_fmodel,
        fraction=fraction,
        ccp4_convention=ccp4_convention,
        inplace=False,
        seed=seed,
    )
    if seed is not None:
        assert np.all(rfree == repeat_rfree)
    else:
        assert not np.all(rfree == repeat_rfree)


@pytest.mark.parametrize("fraction", [0.0, 1.0])
@pytest.mark.parametrize("ccp4_convention", [False, True])
def test_add_rfree_boundary_fractions(data_fmodel, fraction, ccp4_convention):
    """
    Test rs.utils.add_rfree with exact boundary fractions 0.0 and 1.0.
    """
    rfree = rs.utils.add_rfree(
        data_fmodel, fraction=fraction, ccp4_convention=ccp4_convention, inplace=False
    )
    label_name = "FreeR_flag" if ccp4_convention else "R-free-flags"
    test_val = 0 if ccp4_convention else 1
    expected_count = 0 if fraction == 0.0 else len(rfree)
    assert isinstance(rfree[label_name].dtype, rs.MTZIntDtype)
    assert np.sum(rfree.loc[:, label_name] == test_val) == expected_count


@pytest.mark.parametrize("fraction", [-0.1, 1.1, np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("inplace", [False, True])
def test_add_rfree_invalid_fraction(data_fmodel, fraction, inplace):
    """
    Test rs.utils.add_rfree rejects out-of-range or non-finite fractions.
    """
    data_copy = data_fmodel.copy()
    with pytest.raises(ValueError):
        rs.utils.add_rfree(data_fmodel, fraction=fraction, inplace=inplace)
    assert np.all(data_fmodel == data_copy)
    assert "R-free-flags" not in data_fmodel.columns


@pytest.mark.parametrize("fraction", [0.0, 0.05, 1.0])
@pytest.mark.parametrize("ccp4_convention", [False, True])
def test_add_rfree_empty_dataset(data_fmodel, fraction, ccp4_convention):
    """
    Test rs.utils.add_rfree on an empty DataSet.
    """
    empty = data_fmodel.iloc[:0]
    rfree = rs.utils.add_rfree(
        empty, fraction=fraction, ccp4_convention=ccp4_convention, inplace=False
    )
    label_name = "FreeR_flag" if ccp4_convention else "R-free-flags"
    assert len(rfree) == 0
    assert label_name in rfree.columns
    assert isinstance(rfree[label_name].dtype, rs.MTZIntDtype)


def test_add_rfree_uniform_sampling(data_fmodel):
    """
    Test rs.utils.add_rfree selects reflections uniformly without replacement.
    """
    n = len(data_fmodel)
    fraction = 0.15
    expected_k = int(np.round(fraction * n))
    counts = np.zeros(n, dtype=int)
    n_trials = 2000
    rng = np.random.default_rng(2026)

    for _ in range(n_trials):
        rfree = rs.utils.add_rfree(data_fmodel, fraction=fraction, seed=rng)
        mask = (rfree["R-free-flags"] == 1).to_numpy()
        assert mask.sum() == expected_k
        counts += mask

    # Marginal selection probability for each reflection should be expected_k / n
    expected_p = expected_k / n
    se = np.sqrt(expected_p * (1.0 - expected_p) / n_trials)
    assert np.all(np.abs(counts / n_trials - expected_p) < 5 * se)


@pytest.mark.parametrize("ccp4_convention", [False, True])
@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize("rfree_key", [None, "custom-rfree-key"])
def test_copy_rfree(data_fmodel, ccp4_convention, inplace, rfree_key):
    """
    Test rs.utils.copy_rfree
    """
    data_copy = data_fmodel.copy()

    # create dataset with rfree flags from which to copy
    data_with_rfree = rs.utils.add_rfree(
        data_fmodel, inplace=False, ccp4_convention=ccp4_convention
    )

    # handle different possible column names for rfree flags
    if rfree_key is not None:
        if ccp4_convention:
            rename_dict = {"FreeR_flag": rfree_key}
        else:
            rename_dict = {"R-free-flags": rfree_key}

        data_with_rfree.rename(columns=rename_dict, inplace=True)
    else:
        if ccp4_convention:
            rfree_key = "FreeR_flag"
        else:
            rfree_key = "R-free-flags"

    data_with_copied_rfree = rs.utils.copy_rfree(
        data_fmodel, data_with_rfree, inplace=inplace, rfree_key=rfree_key
    )

    if inplace:
        assert id(data_with_copied_rfree) == id(data_fmodel)
        assert rfree_key in data_fmodel.columns
        assert np.array_equal(
            data_fmodel[rfree_key].values, data_with_rfree[rfree_key].values
        )
    else:
        assert id(data_with_copied_rfree) != id(data_fmodel)
        assert rfree_key not in data_fmodel.columns
        assert np.array_equal(
            data_with_copied_rfree[rfree_key].values, data_with_rfree[rfree_key].values
        )
        assert np.all(data_fmodel == data_copy)


def test_copy_rfree_errors(data_fmodel):
    """
    Test expected ValueErrors for rs.utils.copy_rfree
    """
    # Raise ValueError because "R-free-flags" and "FreeR_flag" are missing
    with pytest.raises(ValueError):
        rs.utils.copy_rfree(data_fmodel, data_fmodel)

    # Raise ValueError because "missing key" is missing,
    # even though "R-free-flags" exists
    data_with_standard_rfree = rs.utils.add_rfree(data_fmodel, inplace=False)
    with pytest.raises(ValueError):
        rs.utils.copy_rfree(
            data_fmodel, data_with_standard_rfree, rfree_key="missing key"
        )
