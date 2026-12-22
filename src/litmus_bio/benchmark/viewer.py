"""Standalone WebGL 3D explorer (`viewer/litmus_explorer.html`) embedding key benchmark mmCIFs."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from litmus_bio.config import DATA_DIR, PROJECT_ROOT

BENCH_DIR = DATA_DIR / "benchmarks" / "litmus_benchmarks"
OUT_HTML = PROJECT_ROOT / "viewer" / "litmus_explorer.html"
_UNIPROT_STEM_RE = re.compile(r"^(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})$")


def _resolve_cif(path_str: str | None) -> Path | None:
    if not path_str:
        return None
    p = Path(path_str)
    if p.is_absolute():
        return p if p.exists() else None
    rp = PROJECT_ROOT / p
    return rp if rp.exists() else None


def _collect_viewer_entries(bench_dir: Path = BENCH_DIR) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for p in sorted(bench_dir.glob("*.json")):
        if not _UNIPROT_STEM_RE.fullmatch(p.stem):
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        tname = data["target_name"]
        uniprot = data["uniprot_id"]
        cofactors = [c["chain_id"] for c in data.get("cofactors", [])]
        default_lig_chain = "B" if "Apo" in str(data.get("cofactor_state") or "") else "C"
        ligand_chain = data.get("ligand_chain_id", default_lig_chain)

        # Pick highest-prob active, highest-prob false positive (inactive), and 1 activity cliff pair
        ra_rows = data.get("regime_a", {}).get("rows", [])
        actives = [r for r in ra_rows if r.get("label") == 1 and _resolve_cif(r.get("cif_path")) is not None]
        inactives = [r for r in ra_rows if r.get("label") == 0 and _resolve_cif(r.get("cif_path")) is not None]

        actives.sort(key=lambda r: float(r.get("affinity_probability") or -1.0), reverse=True)
        inactives.sort(key=lambda r: float(r.get("affinity_probability") or -1.0), reverse=True)

        picks: list[tuple[str, str, dict[str, Any]]] = []
        if actives:
            picks.append(("Top True Active", "Regime A", actives[0]))
        if len(actives) > 1:
            picks.append(("Missed/Low-Prob Active", "Regime A", actives[-1]))
        if inactives:
            picks.append(("Hardest False Positive (Curve-Class-4 Inactive)", "Regime A", inactives[0]))

        # Activity cliff exemplar
        rb_pairs = data.get("regime_b", {}).get("pairs", [])
        for pair in rb_pairs[:1]:
            act_r = pair.get("active")
            inact_r = pair.get("inactive")
            if act_r and _resolve_cif(act_r.get("cif_path")) is not None:
                picks.append((f"Activity Cliff Active (Tan={pair.get('tanimoto', 0):.2f})", "Regime B", act_r))
            if inact_r and _resolve_cif(inact_r.get("cif_path")) is not None:
                picks.append((f"Activity Cliff Inactive (Tan={pair.get('tanimoto', 0):.2f})", "Regime B", inact_r))

        for role, regime, row in picks:
            entry_id = f"{uniprot}_{regime}_{row.get('inchikey', '')}_{role[:12]}"
            if entry_id in seen_ids:
                continue
            seen_ids.add(entry_id)
            cif_p = _resolve_cif(row.get("cif_path"))
            if cif_p is None:
                continue
            cif_text = cif_p.read_text(encoding="utf-8", errors="ignore")
            entries.append(
                {
                    "id": entry_id,
                    "title": f"{tname} ({uniprot}) — {row.get('label_name') or row.get('cid') or row.get('inchikey', '')[:14]}",
                    "subtitle": f"{regime} | {role}",
                    "uniprot": uniprot,
                    "target_name": tname,
                    "ligand_chain": ligand_chain,
                    "cofactor_chains": cofactors,
                    "prob": row.get("affinity_probability"),
                    "log10_um": row.get("affinity_pred_value"),
                    "iptm": row.get("iptm"),
                    "plddt": row.get("plddt_ligand"),
                    "strain_glob": row.get("strain_global_kcal"),
                    "hbonds": row.get("active_site_hbonds"),
                    "true_label": "ACTIVE" if row.get("label") == 1 else "INACTIVE",
                    "cif": cif_text,
                }
            )
    return entries


def generate_litmus_explorer(
    bench_dir: Path = BENCH_DIR,
    out_html: Path = OUT_HTML,
) -> Path:
    """Build standalone 3Dmol.js WebGL HTML viewer for litmus-bio benchmark exemplars."""
    entries = _collect_viewer_entries(bench_dir)
    payload_json = json.dumps(entries)

    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>litmus-bio 3D Discrimination Explorer</title>
  <script src="https://3Dmol.org/build/3Dmol-min.js"></script>
  <style>
    :root {{ --bg: #0f141c; --panel: #171e29; --border: #263244; --text: #e6edf3; --muted: #8b9bb4; --accent: #58a6ff; --ok: #3fb950; --bad: #f85149; }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); display: grid; grid-template-columns: 340px 1fr; height: 100vh; }}
    aside {{ background: var(--panel); border-right: 1px solid var(--border); overflow-y: auto; padding: 16px; }}
    h1 {{ font-size: 16px; margin: 0 0 6px; }}
    .sub {{ font-size: 12px; color: var(--muted); margin-bottom: 14px; }}
    .item {{ border: 1px solid var(--border); border-radius: 8px; padding: 10px; margin-bottom: 8px; cursor: pointer; background: #121822; }}
    .item.active {{ border-color: var(--accent); background: #162235; }}
    .item-title {{ font-size: 13px; font-weight: 600; }}
    .item-sub {{ font-size: 11px; color: var(--muted); margin-top: 3px; }}
    .badge {{ display: inline-block; font-size: 10px; font-weight: 700; padding: 2px 6px; border-radius: 4px; margin-top: 5px; }}
    .badge.ACTIVE {{ background: rgba(63,185,80,0.2); color: var(--ok); }}
    .badge.INACTIVE {{ background: rgba(248,81,73,0.2); color: var(--bad); }}
    main {{ display: flex; flex-direction: column; height: 100vh; }}
    #hud {{ padding: 12px 18px; border-bottom: 1px solid var(--border); background: var(--panel); display: flex; flex-wrap: wrap; gap: 18px; font-size: 13px; }}
    #viewport {{ flex: 1; position: relative; }}
  </style>
</head>
<body>
  <aside>
    <h1>litmus-bio 3D Explorer</h1>
    <div class="sub">Embedded Boltz-2 mmCIF exemplars across property-matched actives, hard false positives, and experimental activity cliffs.</div>
    <div id="list"></div>
  </aside>
  <main>
    <div id="hud">Select a complex on the left to inspect its 3D binding pose.</div>
    <div id="viewport"></div>
  </main>
  <script>
    const ENTRIES = {payload_json};
    const viewer = $3Dmol.createViewer(document.getElementById("viewport"), {{ backgroundColor: "#0f141c" }});
    const listEl = document.getElementById("list");
    const hudEl = document.getElementById("hud");

    function renderEntry(idx) {{
      const e = ENTRIES[idx];
      document.querySelectorAll(".item").forEach((el, i) => el.classList.toggle("active", i === idx));
      viewer.clear();
      viewer.addModel(e.cif, "cif");
      viewer.setStyle({{ chain: "A" }}, {{ cartoon: {{ color: "spectrum", opacity: 0.85 }} }});
      (e.cofactor_chains || []).forEach(ch => {{
        viewer.setStyle({{ chain: ch }}, {{ stick: {{ colorscheme: "yellowCarbon", radius: 0.18 }} }});
      }});
      viewer.setStyle({{ chain: e.ligand_chain }}, {{ stick: {{ colorscheme: "greenCarbon", radius: 0.25 }} }});
      viewer.zoomTo({{ chain: e.ligand_chain }});
      viewer.render();

      const ic50 = e.log10_um !== null && e.log10_um !== undefined ? Math.pow(10, e.log10_um).toFixed(2) + " µM" : "—";
      hudEl.innerHTML = `
        <div><strong>${{e.title}}</strong> (${{e.subtitle}})</div>
        <div>Label: <span class="badge ${{e.true_label}}">${{e.true_label}}</span></div>
        <div>Boltz prob: <strong>${{e.prob ?? "—"}}</strong></div>
        <div>Pred IC50: <strong>${{ic50}}</strong></div>
        <div>Ligand pLDDT: <strong>${{e.plddt ?? "—"}}</strong></div>
        <div>MMFF94s Strain: <strong>${{e.strain_glob ?? "—"}} kcal/mol</strong></div>
        <div>Active-Site H-Bonds: <strong>${{e.hbonds ?? "—"}}</strong></div>
      `;
    }}

    ENTRIES.forEach((e, idx) => {{
      const div = document.createElement("div");
      div.className = "item";
      div.innerHTML = `<div class="item-title">${{e.title}}</div><div class="item-sub">${{e.subtitle}}</div><span class="badge ${{e.true_label}}">${{e.true_label}}</span> <span style="font-size:11px;color:#8b9bb4">prob=${{e.prob ?? "—"}}</span>`;
      div.onclick = () => renderEntry(idx);
      listEl.appendChild(div);
    }});

    if (ENTRIES.length > 0) renderEntry(0);
  </script>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")
    return out_html
