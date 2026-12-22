"""Observe actual outgoing requests through a local transport, including ChEMBL fallback."""

from pathlib import Path
from unittest.mock import patch
from urllib.parse import unquote

import httpx
import pytest

from litmus_bio.audit import provenance as prov
from litmus_bio.cache import LitmusCache
from litmus_bio.cli import _read_triage_input_file

SMILES = "CC(=O)Oc1ccccc1C(=O)O"
LABEL = "SAMPLE-PRIVATE-42"


@pytest.mark.parametrize(
    ("kind", "column", "opt_in"),
    [
        ("csv", "id", False),
        ("csv", "compound_id", False),
        ("tsv", "mol_id", False),
        ("csv", "name", False),
        ("smi", "name", False),
        ("python", "id", False),
        ("csv", "name", True),
        ("smi", "name", True),
        ("python", "supplied_name", True),
    ],
)
def test_label_lookup(tmp_path: Path, kind: str, column: str, opt_in: bool) -> None:
    if kind == "python":
        rows = [{"compound": "smiles:" + SMILES, column: LABEL}]
    else:
        path = tmp_path / f"screen.{kind}"
        sep = "\t" if kind == "tsv" else ","
        body = f"smiles{sep}{column}\n{SMILES}{sep}{LABEL}\n"
        path.write_text(f"{SMILES} {LABEL}\n" if kind == "smi" else body)
        rows, _ = _read_triage_input_file(path, name_col=column if opt_in else None)

    requests = []

    def capture(request: httpx.Request) -> httpx.Response:
        requests.append(unquote(str(request.url)) + request.content.decode())
        return httpx.Response(404, json={"error": "fixture"})

    with (
        httpx.Client(transport=httpx.MockTransport(capture)) as client,
        patch.object(prov, "_resolve_target_metadata", return_value=("X", "X", [], [], 0, [], [])),
        patch.object(prov, "fetch_pdb_cocrystals_for_uniprot", return_value=([], 0, [])),
    ):
        report = prov.triage_compound_batch(
            "P12345", rows, client=client, cache=LitmusCache(tmp_path / "test.db"),
            include_interference=False, include_analogs=False,
        )

    item = report.items[0]
    assert item.supplied_name == item.extra_fields[column] == LABEL
    assert any("BSYNRYMUTXBXSQ" in url for url in requests), "structure lookup must still run"
    labels = [url for url in requests if LABEL in url]
    assert bool(labels) == opt_in, labels
    if opt_in:
        assert any("pubchem.ncbi.nlm.nih.gov" in url for url in labels)
        assert any("ebi.ac.uk" in url for url in labels)
