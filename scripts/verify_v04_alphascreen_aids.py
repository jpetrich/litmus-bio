"""Programmatically verify NIH/NCGC/Broad/Scripps AlphaScreen/TruHits counter-screen AIDs.

Fetches live PubChem PUG-REST `/assay/aid/{aid}/summary/JSON` and `/description/JSON` for every
curated candidate AID, asserts verbatim protocol verification tokens, and writes the verified
snapshot to `data/counter_screens/alphascreen_verified_aids.json`.
"""

from __future__ import annotations

import json
import re
import time
from datetime import UTC, datetime
from typing import Any

import httpx

from litmus_bio.config import DATA_DIR, PUBCHEM_BASE, USER_AGENT, http_get_json_resilient

OUT_PATH = DATA_DIR / "counter_screens" / "alphascreen_verified_aids.json"

# Live-discovered public AlphaScreen / AlphaLISA TruHits, Biotin-mimetic, and His6/IgG tag-capture counter-screens
CANDIDATE_ALPHASCREEN_AIDS: list[dict[str, Any]] = [
    {
        "aid": 1159604,
        "mechanism": "alphascreen_truhits_singlet_oxygen_or_color_quench",
        "expected_token": "truhits",
        "reagent_configuration": "PerkinElmer AlphaScreen TruHits beads (streptavidin donor + biotinylated acceptor)",
        "wavelength_nm": "Ex 680 / Em 520-620 nm (AlphaScreen TruHits)",
    },
    {
        "aid": 1259339,
        "mechanism": "alphascreen_truhits_singlet_oxygen_or_color_quench",
        "expected_token": "truhit",
        "reagent_configuration": "PerkinElmer AlphaLISA TruHits kit (streptavidin donor + biotinylated acceptor)",
        "wavelength_nm": "Ex 680 / Em 615 nm (AlphaLISA TruHits)",
    },
    {
        "aid": 1259376,
        "mechanism": "alphascreen_truhits_singlet_oxygen_or_color_quench",
        "expected_token": "alphascreen",
        "reagent_configuration": "AlphaScreen optical interference counter-screen (4,653-compound Scripps panel)",
        "wavelength_nm": "Ex 680 / Em 615 nm (AlphaScreen Optical Interference)",
    },
    {
        "aid": 1053174,
        "mechanism": "alphascreen_biotin_mimetic",
        "expected_token": "biotinylated",
        "reagent_configuration": "Broad AlphaScreen artifact counter-screen (biotinylated H4 peptide + streptavidin donor/acceptor)",
        "wavelength_nm": "Ex 680 / Em 520-620 nm (AlphaScreen Biotin-Peptide)",
    },
    {
        "aid": 720494,
        "mechanism": "alphascreen_biotin_mimetic",
        "expected_token": "biotinylated",
        "reagent_configuration": "Broad AlphaScreen interference assay (dual-tagged biotinylated AF4 capture)",
        "wavelength_nm": "Ex 680 / Em 615 nm (AlphaScreen Biotin Capture)",
    },
    {
        "aid": 588346,
        "mechanism": "alphascreen_biotin_mimetic",
        "expected_token": "b-rigg",
        "reagent_configuration": "NCGC biotinylated rabbit-IgG (b-rIgG) + streptavidin donor / anti-rIgG acceptor (G9a counter-screen)",
        "wavelength_nm": "Ex 680 / Em 520-620 nm (AlphaScreen b-rIgG)",
    },
    {
        "aid": 602224,
        "mechanism": "alphascreen_tag_capture_gst_or_his",
        "expected_token": "hexahistidine",
        "reagent_configuration": "NCGC biotinylated hexahistidine (b-His6) + streptavidin donor / Ni-chelate acceptor",
        "wavelength_nm": "Ex 680 / Em 520-620 nm (AlphaScreen b-His6 / Ni-NTA)",
    },
    {
        "aid": 588859,
        "mechanism": "alphascreen_tag_capture_gst_or_his",
        "expected_token": "hexahistidine",
        "reagent_configuration": "NCGC biotinylated hexahistidine (b-His6) + streptavidin donor / Ni-chelate acceptor (BAZ2B counter-screen)",
        "wavelength_nm": "Ex 680 / Em 520-620 nm (AlphaScreen b-His6 / Ni-NTA)",
    },
]

_SNIP_RE = re.compile(
    r"[^\.\n]{0,100}(?:TruHits?|hexahistidine|b-His6|b-rIgG|biotinylated|streptavidin|singlet\s+oxygen|AlphaScreen|AlphaLISA|680\s*nm|615\s*nm)[^\.\n]{0,100}",
    flags=re.IGNORECASE,
)


def _extract_detergent(text: str) -> str:
    m = re.search(
        r"(\d+(?:\.\d+)?%\s*(?:Tween[- ]?20|Triton[- ]?X-?100|NP-?40|CHAPS|BSA|Brij[- ]?\d+))",
        text,
        flags=re.IGNORECASE,
    )
    return m.group(1) if m else "standard AlphaScreen buffer"


def _extract_snippet(proto_lines: list[Any], desc_lines: list[Any]) -> str | None:
    text = " ".join(str(x) for x in (proto_lines + desc_lines))
    m = _SNIP_RE.search(text)
    if not m:
        return " ".join(text.split())[:220] if text else None
    return " ".join(m.group(0).split())[:220]


def main() -> None:
    aids_csv = ",".join(str(c["aid"]) for c in CANDIDATE_ALPHASCREEN_AIDS)
    with httpx.Client(headers={"User-Agent": USER_AGENT}, follow_redirects=True) as client:
        sum_res = http_get_json_resilient(
            client, f"{PUBCHEM_BASE}/assay/aid/{aids_csv}/summary/JSON", timeout=30.0
        )
        if not sum_res.ok or not sum_res.data:
            raise RuntimeError(f"Failed to fetch PubChem summaries: {sum_res.error}")
        summaries = {
            int(it["AID"]): it
            for it in sum_res.data.get("AssaySummaries", {}).get("AssaySummary", [])
        }

        verified: list[dict[str, Any]] = []
        for spec in CANDIDATE_ALPHASCREEN_AIDS:
            aid = int(spec["aid"])
            res = http_get_json_resilient(
                client, f"{PUBCHEM_BASE}/assay/aid/{aid}/description/JSON", timeout=30.0
            )
            time.sleep(0.25)
            if not res.ok or not res.data:
                raise RuntimeError(f"Failed to verify AID {aid}: {res.error}")
            descr = res.data["PC_AssayContainer"][0]["assay"]["descr"]
            name = str(descr.get("name") or f"AID {aid}")
            desc_lines = list(descr.get("description") or [])
            proto_lines = list(descr.get("protocol") or [])
            full_text = name + " " + " ".join(str(x) for x in (desc_lines + proto_lines))
            tok = str(spec["expected_token"]).lower()
            if tok not in full_text.lower():
                raise RuntimeError(f"AID {aid} failed protocol token verification: missing {tok!r} in '{name}'")

            s = summaries.get(aid, {})
            verified.append(
                {
                    "aid": aid,
                    "name": name,
                    "source_name": str(s.get("SourceName") or ""),
                    "classification": "DIRECT_COUNTER_SCREEN",
                    "mechanism": spec["mechanism"],
                    "expected_token": spec["expected_token"],
                    "reagent_configuration": spec["reagent_configuration"],
                    "wavelength_nm": spec["wavelength_nm"],
                    "detergent": _extract_detergent(full_text),
                    "cid_count_all": int(s.get("CIDCountAll") or 0),
                    "cid_count_active": int(s.get("CIDCountActive") or 0),
                    "cid_count_inactive": int(s.get("CIDCountInactive") or 0),
                    "cid_count_inconclusive": int(s.get("CIDCountInconclusive") or 0),
                    "protocol_snippet": _extract_snippet(proto_lines, desc_lines),
                    "url": f"https://pubchem.ncbi.nlm.nih.gov/bioassay/{aid}",
                }
            )

        payload = {
            "version": "0.4.0a1",
            "verified_at_utc": datetime.now(UTC).isoformat(),
            "verification_method": "live_pubchem_pug_rest_summary_and_description",
            "count": len(verified),
            "assays": verified,
        }
        OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Verified and saved {len(verified)} AlphaScreen counter-screens to {OUT_PATH}")
        for v in verified:
            print(
                f"  AID {v['aid']:>7} | {v['mechanism']:<48} | CIDs={v['cid_count_all']:>5} "
                f"(Act={v['cid_count_active']:>3}) | {v['name'][:65]}"
            )


if __name__ == "__main__":
    main()
