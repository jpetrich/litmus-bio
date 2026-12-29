"""RC4 readout and partial-coverage regressions.

Assay descriptions and selected DAT measurements from ChEMBL (EMBL-EBI, CC BY-SA 3.0).
The missing, damaged and mismatched responses below are simulated.
"""

from unittest.mock import patch

import httpx
import pytest

from litmus_bio.audit import provenance as prov
from litmus_bio.cache import LitmusCache

# ChEMBL activity 74997. The DNA synthesis tracer is called a radioligand.
MITOGENESIS = (
    "Agonist activation of human dopamine receptor stimulating mitogenesis in Dopamine "
    "receptor D4-transfected CHO pro-5 cells using [3H]thymidine as radioligand"
)


@pytest.mark.parametrize(
    "title, assay_type, endpoint, expected",
    [
        (MITOGENESIS, "F", "EC50", "functional_agonist_antagonist"),
        (
            "Agonist activity measured by incorporation of [3H]thymidine as radioligand",
            "F",
            "EC50",
            "functional_agonist_antagonist",
        ),
        # 74993, same compound and paper, separate binding experiment.
        (
            (
                "Binding affinity for human Dopamine receptor D4 expressed in CHO K1 "
                "transfected cells using [3H]spiperone as radioligand"
            ),
            "B",
            "Ki",
            "direct_biophysical_binding",
        ),
        # 1519340 also mentions thymidine but the record explicitly reports binding.
        (
            (
                "Binding affinity towards human dopamine receptor D4 expressed in CHO cells "
                "was determined by using [3H]thymidine as radioligand"
            ),
            "B",
            "Ki",
            "direct_biophysical_binding",
        ),
        (MITOGENESIS + " and displacement of spiperone", "F", "EC50", "direct_biophysical_binding"),
        (MITOGENESIS + " and cell viability", "F", "EC50", "counterscreen_viability_toxicity"),
    ],
)
def test_thymidine_readout(title, assay_type, endpoint, expected):
    modality, _, eligible, _ = prov.classify_assay_modality_and_eligibility(
        assay_title=title, assay_type=assay_type, standard_type=endpoint
    )
    assert modality == expected
    assert eligible == (expected != "counterscreen_viability_toxicity")


@pytest.mark.parametrize(
    "variant",
    [
        "normal",
        "recovered",
        "explicit_null",
        "missing",
        "unavailable",
        "wrong_id",
        "wrong_structure",
        "wrong_member",
        "bad_parent",
        "other_verified_row",
    ],
)
def test_partial_hierarchy_with_direct_evidence(tmp_path, variant):
    parent, salt = "CHEMBL796", "CHEMBL1722"
    smiles = "COC(=O)C(c1ccccc1)C1CCCCN1"
    molecule = {"molecule_chembl_id": parent, "molecule_structures": {"canonical_smiles": smiles}}
    link = {"molecule_chembl_id": parent, "parent_chembl_id": parent}
    full = {**molecule, "molecule_hierarchy": link}
    other = {
        "molecule_chembl_id": salt,
        "molecule_structures": {"canonical_smiles": smiles + ".Cl"},
        "molecule_hierarchy": {**link, "molecule_chembl_id": salt},
    }
    common = {
        "parent_molecule_chembl_id": parent,
        "target_chembl_id": "CHEMBL238",
        "target_organism": "Homo sapiens",
        "standard_units": "nM",
        "standard_relation": "=",
    }
    hits = [
        {
            **common,
            "activity_id": 1801932,
            "molecule_chembl_id": parent,
            "canonical_smiles": smiles,
            "assay_type": "F",
            "standard_type": "IC50",
            "standard_value": "79.0",
            "assay_description": "Inhibition of [3H]DA uptake at human DAT expressing HEK293 cells",
        },
        {
            **common,
            "activity_id": 1503258,
            "molecule_chembl_id": salt,
            "canonical_smiles": smiles + ".Cl",
            "assay_type": "B",
            "standard_type": "IC50",
            "standard_value": "121.7",
            "assay_description": "Displacement of [125I]-RTI-55 from Dopamine transporter expressed in HEK293 cells",
        },
    ]
    details = []
    restored = False

    def page(key, rows):
        return httpx.Response(
            200, json={key: rows, "page_meta": {"total_count": len(rows), "next": None}}
        )

    def reply(req):
        path = req.url.path
        if path.endswith("/molecule.json"):
            rows = [full if restored or variant == "normal" else molecule]
            if variant == "other_verified_row":
                rows.append(other)
            return page("molecules", rows)
        if path.endswith(f"/molecule/{parent}.json"):
            details.append(parent)
            if variant == "unavailable":
                return httpx.Response(404)
            data = {
                "missing": molecule,
                "explicit_null": {**molecule, "molecule_hierarchy": None},
                "wrong_id": {**full, "molecule_chembl_id": salt},
                "wrong_structure": {**full, "molecule_structures": {"canonical_smiles": "CCO"}},
                "wrong_member": {
                    **molecule,
                    "molecule_hierarchy": {**link, "molecule_chembl_id": salt},
                },
                "bad_parent": {
                    **molecule,
                    "molecule_hierarchy": {**link, "parent_chembl_id": "invalid"},
                },
                "other_verified_row": molecule,
            }.get(variant, full)
            return httpx.Response(200, json=data)
        if path.endswith("/activity.json"):
            for key in ("molecule_chembl_id", "parent_molecule_chembl_id"):
                ids = req.url.params.get(key) or req.url.params.get(key + "__in")
                if ids:
                    return page("activities", [h for h in hits if h[key] in ids.split(",")])
            raise AssertionError(req.url)
        return httpx.Response(
            404, json={"Fault": {"Code": "PUGREST.NotFound", "Message": "No CID found"}}
        )

    cache = LitmusCache(tmp_path / "db")
    with (
        httpx.Client(transport=httpx.MockTransport(reply)) as client,
        patch.object(
            prov,
            "_resolve_target_metadata",
            side_effect=lambda *args, **kwargs: ("DAT", "SLC6A3", ["CHEMBL238"], [], 0, [], []),
        ),
        patch.object(prov, "CURATED_TARGET_AIDS", {}),
        patch.object(prov, "fetch_pdb_cocrystals_for_uniprot", return_value=([], 0, [])),
    ):
        for restored in (False, True):
            result = prov.audit_compound_target(
                "Q01959",
                "smiles:" + smiles,
                client=client,
                cache=cache,
                include_interference=False,
                include_analogs=False,
                include_bindingdb=False,
            )
            verified = restored or variant in ("normal", "recovered", "explicit_null")
            ids = {int(e.substance_or_activity_id) for e in result.evidence_records}
            assert 1801932 in ids
            assert (1503258 in ids) == (verified or variant == "other_verified_row")
            assert result.coverage.direct_evidence_complete is verified
            assert result.coverage.complete is verified
            assert result.functional_activity_confirmed is verified
            assert result.biophysical_binding_confirmed is verified
            assert result.verdict == ("CONFIRMED_ACTIVE" if verified else "INCOMPLETE_COVERAGE")
            assert (
                any(q.source == "chembl_hierarchy" for q in result.coverage.failed_queries)
                != verified
            )
    assert details == ([] if variant == "normal" else [parent])
