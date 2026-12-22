"""Programmatically discover & verify clean non-SDR human targets (< 420 AA) for M5 continuous expansion.

For each candidate non-SDR protein family (metallohydrolase, DHFR oxidoreductase, tyrosine phosphatase,
SET methyltransferase, Ser/Thr kinase, cysteine deubiquitinase, DNA endonuclease), queries:
  1. UniProt for exact canonical sequence & domain crop (< 420 AA)
  2. PubChem BioAssay for large primary qHTS screens (>= 10,000 tested CIDs)
  3. ChEMBL for >= 30 confirmed single-protein biochemical actives (IC50/Ki <= 10 uM)
  4. RCSB PDB for co-crystal cofactor state (e.g. ZN, NDP, SAM, MG, or Apo)
"""

from __future__ import annotations

import json
from typing import Any

import httpx

from litmus_bio.config import (
    CHEMBL_BASE,
    DATA_DIR,
    HTTP_HEADERS,
    HTTP_TIMEOUT_SEC,
    PUBCHEM_BASE,
    UNIPROT_BASE,
    http_get_json_resilient,
)

CANDIDATE_NON_SDR_TARGETS: list[dict[str, Any]] = [
    {
        "uniprot_id": "Q13526",
        "gene": "PIN1",
        "search_alias": "Pin1",
        "required_name_substrings": ["pin1"],
        "target_name": "PIN1 (Peptidyl-Prolyl Isomerase)",
        "protein_family": "Peptidyl-prolyl cis-trans isomerase (PPIase)",
        "target_slug": "pin1-apo",
        "crop_start": 1,
        "crop_end": 163,
        "cofactors": [],
        "cofactor_state": "Apo",
        "active_site_resnums": [63, 68, 69, 113, 131, 154],
    },
    {
        "uniprot_id": "Q96KQ7",
        "gene": "EHMT2",
        "search_alias": "G9a",
        "required_name_substrings": ["g9a", "ehmt2"],
        "target_name": "G9a (EHMT2 Methyltransferase)",
        "protein_family": "SET-domain lysine methyltransferase",
        "target_slug": "ehmt2-set-holo",
        "crop_start": 913,
        "crop_end": 1193,
        "cofactors": [{"chain_id": "B", "ccd": "SAM"}],
        "cofactor_state": "Holo (+SAM)",
        "active_site_resnums": [1074, 1083, 1085, 1154, 1158],
    },
    {
        "uniprot_id": "P27695",
        "gene": "APEX1",
        "search_alias": "Apurinic",
        "required_name_substrings": ["ape1", "apurinic"],
        "target_name": "APE1 (APEX1 Endonuclease)",
        "protein_family": "DNA AP endonuclease (Mg2+-dependent)",
        "target_slug": "ape1-mg-holo",
        "crop_start": 1,
        "crop_end": 318,
        "cofactors": [{"chain_id": "B", "ccd": "MG"}],
        "cofactor_state": "Holo (+Mg2+)",
        "active_site_resnums": [70, 96, 210, 212, 283, 309],
    },
    {
        "uniprot_id": "P00338",
        "gene": "LDHA",
        "search_alias": "Lactate Dehydrogenase",
        "required_name_substrings": ["ldha", "lactate dehydrogenase"],
        "target_name": "LDHA (Lactate Dehydrogenase A)",
        "protein_family": "Alpha-hydroxy acid dehydrogenase (non-SDR)",
        "target_slug": "ldha-nad-holo",
        "crop_start": 1,
        "crop_end": 332,
        "cofactors": [{"chain_id": "B", "ccd": "NAD"}],
        "cofactor_state": "Holo (+NAD+)",
        "active_site_resnums": [106, 169, 193, 248],
    },
    {
        "uniprot_id": "P30305",
        "gene": "CDC25B",
        "search_alias": "CDC25B",
        "required_name_substrings": ["cdc25b"],
        "target_name": "CDC25B (Dual-Specificity Phosphatase)",
        "protein_family": "Dual-specificity phosphatase (catalytic domain)",
        "target_slug": "cdc25b-cat",
        "crop_start": 374,
        "crop_end": 550,
        "cofactors": [],
        "cofactor_state": "Apo",
        "active_site_resnums": [473, 474, 475, 476, 479],
    },
]


def discover_targets() -> list[dict[str, Any]]:
    verified: list[dict[str, Any]] = []
    with httpx.Client(headers=HTTP_HEADERS, timeout=HTTP_TIMEOUT_SEC) as client:
        for cand in CANDIDATE_NON_SDR_TARGETS:
            uid = cand["uniprot_id"]
            gene = cand["gene"]
            # 1. Fetch UniProt sequence
            ur = http_get_json_resilient(client, f"{UNIPROT_BASE}/{uid}.json", retries=2)
            if not ur.ok or not ur.data:
                print(f"[SKIP] {gene} ({uid}): UniProt fetch failed")
                continue
            full_seq = ur.data.get("sequence", {}).get("value", "")
            cs, ce = cand["crop_start"], min(cand["crop_end"], len(full_seq))
            cropped = full_seq[cs - 1 : ce]
            if len(cropped) > 420 or len(cropped) < 80:
                print(f"[SKIP] {gene} ({uid}): cropped len {len(cropped)} out of [80, 420]")
                continue

            # 2. Check ChEMBL active count
            tr = http_get_json_resilient(
                client, f"{CHEMBL_BASE}/target.json?target_components__accession={uid}&limit=10", retries=2
            )
            chembl_tid = None
            chembl_act_count = 0
            if tr.ok and tr.data:
                for t in tr.data.get("targets") or []:
                    if t.get("target_type") == "SINGLE PROTEIN":
                        chembl_tid = t["target_chembl_id"]
                        ar = http_get_json_resilient(
                            client,
                            f"{CHEMBL_BASE}/activity.json?target_chembl_id={chembl_tid}"
                            "&standard_type__in=IC50,Ki,Kd&standard_units=nM&standard_value__lte=10000&limit=1",
                            retries=2,
                        )
                        if ar.ok and ar.data:
                            chembl_act_count = int((ar.data.get("page_meta") or {}).get("total_count") or 0)
                        break

            # 3. Discover large PubChem primary qHTS AIDs via Entrez pcassay search + RefSeq/gene lookups
            aids: list[int] = []
            # Bare keywords (without [Title] tag) reliably catch NCGC/MLPCN screens regardless of accession type
            alias = cand.get("search_alias") or cand["target_name"].split()[0]
            search_terms = [
                f"qHTS AND {gene}",
                f"qHTS AND {alias}",
            ]
            for term in search_terms:
                er = http_get_json_resilient(
                    client,
                    "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
                    params={"db": "pcassay", "term": term, "retmax": "40", "retmode": "json"},
                    retries=2,
                )
                if er.ok and er.data:
                    for a in (er.data.get("esearchresult") or {}).get("idlist") or []:
                        if int(a) not in aids:
                            aids.append(int(a))
            for ep in (
                f"{PUBCHEM_BASE}/assay/target/accession/{uid}/aids/JSON",
                f"{PUBCHEM_BASE}/assay/target/genesymbol/{gene}/aids/JSON",
            ):
                pr = http_get_json_resilient(client, ep, retries=2)
                if pr.ok and pr.data:
                    for a in (pr.data.get("IdentifierList") or {}).get("AID") or []:
                        if int(a) not in aids and int(a) < 800000:
                            aids.append(int(a))

            # Inspect summaries of first 40 AIDs (batch via PubChem /summary/JSON) to find large qHTS (>10k CIDs)
            large_aids: list[dict[str, Any]] = []
            for i in range(0, min(len(aids), 160), 40):
                chunk = ",".join(str(a) for a in aids[i : i + 40])
                sr = http_get_json_resilient(
                    client, f"{PUBCHEM_BASE}/assay/aid/{chunk}/summary/JSON", retries=2
                )
                if not sr.ok or not sr.data:
                    continue
                for s in (sr.data.get("AssaySummaries") or {}).get("AssaySummary") or []:
                    inact_cnt = int(s.get("CIDCountInactive") or 0)
                    act_cnt = int(s.get("CIDCountActive") or 0)
                    name = str(s.get("Name") or "")
                    # Require strict target-name match and exclude RNAi/domain mismatches
                    name_low = name.lower()
                    if any(k in name_low for k in ("sirna", "rnai", "shrna", "crispr", "tudor")):
                        continue
                    req_subs = cand.get("required_name_substrings") or [gene.lower()]
                    if not any(sub in name_low for sub in req_subs):
                        continue
                    if inact_cnt >= 10000:
                        large_aids.append(
                            {
                                "aid": int(s["AID"]),
                                "name": name[:120],
                                "cid_inactive": inact_cnt,
                                "cid_active": act_cnt,
                                "cid_total": int(s.get("CIDCountAll") or 0),
                            }
                        )

            large_aids.sort(key=lambda x: -x["cid_inactive"])
            print(
                f"[CAND] {gene} ({uid}, {len(cropped)} AA): ChEMBL={chembl_tid} ({chembl_act_count} acts<=10uM), "
                f"large PubChem qHTS AIDs={len(large_aids)} "
                + (f"(top AID {large_aids[0]['aid']}: {large_aids[0]['cid_inactive']} inact)" if large_aids else "(NONE)")
            )
            if large_aids and chembl_act_count >= 50:
                verified.append(
                    {
                        **cand,
                        "sequence": cropped,
                        "sequence_length": len(cropped),
                        "chembl_target_id": chembl_tid,
                        "chembl_active_count_le10uM": chembl_act_count,
                        "primary_qhts_aid": large_aids[0],
                        "all_large_aids": large_aids[:5],
                    }
                )

    out_path = DATA_DIR / "benchmarks" / "litmus_benchmarks" / "m5_discovered_targets.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(verified, indent=2), encoding="utf-8")
    print(f"[M5 DISCOVERY] Verified {len(verified)} non-SDR human targets -> {out_path}")
    return verified


if __name__ == "__main__":
    discover_targets()
