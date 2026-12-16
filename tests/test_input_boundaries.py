from __future__ import annotations

import warnings

import numpy as np
import pytest

from pgl.cli import _read_manifest
from pgl.context import ContextEmbedding, build_feature_matrix
from pgl.data import (
    ensure_unique_ids,
    load_features,
    load_labels,
    load_tokens,
    save_features,
    save_tokens,
)
from pgl.features import FEATURE_DIM
from pgl.operator import read_protein_heavy


def test_id_normalization_rejects_duplicates_and_blanks():
    with pytest.raises(ValueError, match="duplicated sample_id"):
        ensure_unique_ids(["x", "x"], source="fixture")
    with pytest.raises(ValueError, match="empty sample_id"):
        ensure_unique_ids(["x", " "], source="fixture")


def test_load_tokens_rejects_duplicate_archive_ids(tmp_path):
    path = tmp_path / "duplicate_tokens.npz"
    np.savez(path, ids=["x", "x"], tokens=np.zeros((2, FEATURE_DIM), dtype=np.float32))
    with pytest.raises(ValueError, match="duplicated sample_id"):
        load_tokens(path)


def test_save_tokens_rejects_duplicate_ids(tmp_path):
    with pytest.raises(ValueError, match="duplicated sample_id"):
        save_tokens(tmp_path / "tokens.npz", ["x", "x"], np.zeros((2, FEATURE_DIM)))


def test_load_features_rejects_duplicate_archive_ids(tmp_path):
    path = tmp_path / "duplicate_features.npz"
    np.savez(path, ids=["x", "x"], features=np.zeros((2, FEATURE_DIM), dtype=np.float32))
    with pytest.raises(ValueError, match="duplicated sample_id"):
        load_features(path)


def test_save_features_rejects_duplicate_ids(tmp_path):
    with pytest.raises(ValueError, match="duplicated sample_id"):
        save_features(tmp_path / "features.npz", ["x", "x"], np.zeros((2, FEATURE_DIM)))


def test_load_labels_rejects_duplicate_ids(tmp_path):
    path = tmp_path / "labels.csv"
    path.write_text("sample_id,label\nx,1.0\nx,2.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicated sample_id"):
        load_labels(path)


def test_feature_manifest_rejects_duplicate_ids_before_featurizing(tmp_path):
    path = tmp_path / "manifest.csv"
    path.write_text(
        "sample_id,protein_path,ligand_path\n"
        "x,missing1.pdb,missing1.sdf\n"
        "x,missing2.pdb,missing2.sdf\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicated sample_id"):
        _read_manifest(str(path))


def test_context_and_feature_matrix_reject_duplicate_ids():
    with pytest.raises(ValueError, match="duplicated sample_id"):
        ContextEmbedding("unimol", ["x", "x"], np.zeros((2, 512), dtype=np.float32))
    context = ContextEmbedding("unimol", ["x"], np.zeros((1, 512), dtype=np.float32))
    with pytest.raises(ValueError, match="duplicated sample_id"):
        context.lookup(["x", "x"])
    with pytest.raises(ValueError, match="duplicated sample_id"):
        build_feature_matrix(np.zeros((2, FEATURE_DIM)), ["x", "x"], {"unimol": context})


def _pdb_atom(serial: int, atom_name: str, element: str) -> str:
    return (
        f"ATOM  {serial:5d} {atom_name:>4s} ALA A{1:4d}    "
        f"{serial * 1.0:8.3f}{0.0:8.3f}{0.0:8.3f}{1.0:6.2f}{20.0:6.2f}"
        f"          {element:>2s}  \n"
    )


def test_heavy_atom_limit_warns_only_when_actual_truncation_occurs(tmp_path):
    pdb = tmp_path / "two_atoms.pdb"
    pdb.write_text(_pdb_atom(1, "N", "N") + _pdb_atom(2, "CA", "C"), encoding="ascii")
    with pytest.warns(UserWarning, match="more than 1 protein heavy atoms"):
        atoms = read_protein_heavy(pdb, max_atoms=1)
    assert len(atoms) == 1

    one_atom = tmp_path / "one_atom.pdb"
    one_atom.write_text(_pdb_atom(1, "N", "N"), encoding="ascii")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        atoms = read_protein_heavy(one_atom, max_atoms=1)
    assert len(atoms) == 1
    assert caught == []
@pytest.mark.parametrize(("distance", "expected"), [(4.25, 1.0), (4.75, 0.0)])
def test_legacy_hydrophobic_alias_uses_45_angstrom_cutoff(monkeypatch, distance, expected):
    from types import SimpleNamespace

    from pgl import contacts

    atom = SimpleNamespace(GetIdx=lambda: 0, GetAtomicNum=lambda: 6)
    ligand = SimpleNamespace(
        xyz=np.array([[0.0, 0.0, 0.0]]),
        elements=["C"],
        mol=SimpleNamespace(GetAtoms=lambda: [atom]),
    )
    protein_atom = SimpleNamespace(
        xyz=np.array([distance, 0.0, 0.0]), element="C", name="CB", resname="ALA"
    )
    monkeypatch.setattr(contacts, "read_ligand", lambda _: ligand)
    monkeypatch.setattr(contacts, "read_protein_heavy", lambda _: [protein_atom])
    monkeypatch.setattr(contacts, "_ligand_flags", lambda _: (set(), set(), set(), set(), set()))
    names = contacts.feature_names()
    values = contacts.contact_features("protein.pdb", "ligand.sdf")
    assert values[names.index("hydrophobic_c_c_4p0")] == expected
