"""Self-contained, zero-CDN, XSS-safe interactive HTML triage report with embedded RDKit 2D SVGs.

Designed for offline/air-gapped medicinal-chemistry hit-review meetings:
- Zero external script, stylesheet, font, or image URLs (100% self-contained single HTML file).
- Embeds RDKit `MolDraw2DSVG` 2D chemical structures with soft amber/coral atom highlights for
  targeted covalent warheads and indiscriminate reactive electrophiles.
- Interactive client-side filter pills (Verdict, Reactivity Tier, Interference / AlphaScreen Risk),
  numeric score sorting (auto-detects user score columns like `boltz_prob`, `CNNscore`, `minimizedAffinity`),
  and instant search.
- Strictly escapes all untrusted `.sdf`/`.csv` fields (`html.escape` + safe `<script>` JSON escaping).
"""

from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any

from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D

from litmus_bio.audit.models import (
    AssayEvidenceItem,
    BatchTriageResult,
    PdbCoCrystalHit,
    TriageItemResult,
)
from litmus_bio.chem.reactivity import profile_chemical_reactivity

_AMBER_RGB = (0.98, 0.78, 0.28)
_CORAL_RGB = (0.95, 0.44, 0.44)


def _extract_item_smiles(item: TriageItemResult) -> str | None:
    if item.audit is not None and item.audit.identity.parent_canonical_smiles:
        return item.audit.identity.parent_canonical_smiles
    for key in ("smiles", "SMILES", "canonical_smiles", "isomeric_smiles"):
        val = str(item.extra_fields.get(key) or "").strip()
        if val:
            return val
    q = str(item.input_query or "").strip()
    if q.lower().startswith("smiles:"):
        return q.split(":", 1)[1].strip()
    if q and Chem.MolFromSmiles(q) is not None:
        return q
    return None


def _render_mol_svg(smiles: str | None, width: int = 230, height: int = 140) -> str:
    if not smiles:
        return '<div class="svg-placeholder">No 2D structure</div>'
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return '<div class="svg-placeholder">Invalid SMILES</div>'

    highlight_atoms: list[int] = []
    highlight_colors: dict[int, tuple[float, float, float]] = {}
    try:
        rprof = profile_chemical_reactivity(smiles)
        for alert in rprof.alerts:
            col = _CORAL_RGB if alert.category == "INDISCRIMINATE_ELECTROPHILE_OR_REACTIVE_NUISANCE" else _AMBER_RGB
            for idx in alert.matched_atom_indices:
                if idx < mol.GetNumAtoms():
                    highlight_atoms.append(idx)
                    # Coral takes precedence if an atom triggers both
                    if idx not in highlight_colors or col == _CORAL_RGB:
                        highlight_colors[idx] = col
    except ValueError:
        pass

    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    opts = drawer.drawOptions()
    opts.clearBackground = False
    rdMolDraw2D.PrepareAndDrawMolecule(
        drawer,
        mol,
        highlightAtoms=sorted(set(highlight_atoms)),
        highlightAtomColors=highlight_colors,
    )
    drawer.FinishDrawing()
    svg = drawer.GetDrawingText()
    # Strip XML header so SVG embeds cleanly in HTML5
    if svg.startswith("<?xml"):
        svg = svg.split("?>", 1)[-1].strip()
    return svg


def _detect_numeric_score_columns(items: list[TriageItemResult]) -> list[str]:
    counts: dict[str, int] = {}
    skip_cols = {"smiles", "SMILES", "name", "_Name", "id", "compound", "query", "inchikey", "cid"}
    for it in items:
        for k, v in it.extra_fields.items():
            if k in skip_cols or not v:
                continue
            try:
                f = float(v)
                if math.isfinite(f):
                    counts[k] = counts.get(k, 0) + 1
            except (TypeError, ValueError):
                pass
    return sorted(k for k, c in counts.items() if c >= max(1, len(items) // 2))


def _safe_json_for_script(obj: Any) -> str:
    raw = json.dumps(obj, ensure_ascii=True)
    return raw.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026").replace("</", "<\\/")


def _verdict_group(verdict: str) -> str:
    if verdict in ("CONFLICTING_EXPERIMENTAL_EVIDENCE", "AMBIGUOUS_TARGET_ATTRIBUTION"):
        return "CONFLICTING"
    return verdict


def _safe_link(label: str, url: str | None) -> str:
    esc_lbl = html.escape(str(label or ""), quote=True)
    if url and str(url).strip().startswith(("https://", "http://")):
        return f'<a href="{html.escape(str(url).strip(), quote=True)}" target="_blank" rel="noopener noreferrer">{esc_lbl}</a>'
    return esc_lbl


def _format_endpoint_value(rec: AssayEvidenceItem) -> str:
    ep = (rec.endpoint_type or "").strip()
    rel = (rec.standard_relation or "").strip()
    if rec.ac50_um is not None and not isinstance(rec.ac50_um, bool) and math.isfinite(rec.ac50_um):
        if rec.ac50_um < 0.001:
            val_s = f"{rec.ac50_um * 1000.0:.3g} nM"
        elif rec.ac50_um < 1.0:
            val_s = f"{rec.ac50_um * 1000.0:.1f} nM"
        else:
            val_s = f"{rec.ac50_um:.3g} µM"
        parts = [p for p in (ep, rel, val_s) if p]
        return " ".join(parts)
    return f"{ep} ({rec.outcome})".strip() if ep else rec.outcome


def _describe_assay_vote_role(rec: AssayEvidenceItem, *, is_stereo: bool = False) -> str:
    if is_stereo or rec.relationship == "STEREOISOMER_OR_RACEMATE":
        return f"Opposite-enantiomer / racemate context only ({rec.outcome})"
    if rec.is_mirror_duplicate:
        return f"Excluded: mirror of {rec.mirror_of_assay_id or 'primary record'}"
    if not rec.eligible_for_target_activity:
        return f"Excluded: {rec.ineligibility_reason or 'ineligible assay'}"
    if rec.assay_modality == "direct_biophysical_binding":
        return f"Biophysical binding only ({rec.outcome})"
    if rec.assay_role == "primary_qhts":
        return f"Primary qHTS screen ({rec.outcome})"
    if rec.assay_modality == "unspecified":
        return f"Protocol-unspecified literature ({rec.outcome})"
    return f"Counted functional ({rec.outcome})"


def _describe_pdb_vote_role(hit: PdbCoCrystalHit, *, is_stereo: bool = False) -> str:
    if is_stereo or hit.relationship == "STEREOISOMER_OR_RACEMATE":
        return "Opposite-enantiomer / racemate PDB context only"
    if hit.contact_classification == "DIRECT_CHAIN_CONTACT" and hit.eligible_for_target_activity:
        chains = ",".join(hit.contacting_chains) or "?"
        dist_s = f"{hit.min_heavy_atom_dist_angstrom:.2f} Å" if hit.min_heavy_atom_dist_angstrom is not None else "<=5 Å"
        return f"Direct chain contact ({dist_s}, chains {chains})"
    if hit.contact_classification == "COMPLEX_CO_OCCURRENCE_REMOTE_CHAIN":
        dist_s = f"{hit.min_heavy_atom_dist_angstrom:.2f} Å" if hit.min_heavy_atom_dist_angstrom is not None else ">5 Å"
        return f"Excluded: remote complex chain ({dist_s})"
    return f"Excluded: {hit.ineligibility_reason or hit.contact_classification}"


def _render_evidence_drawer(item: TriageItemResult) -> str:
    def esc(s: Any) -> str:
        return html.escape(str(s or ""), quote=True)
    audit = item.audit
    if audit is None:
        return (
            '<details class="evidence-drawer">'
            f'<summary>Inspect Experimental Evidence &amp; Vote Ledger (Act={item.active_records}, '
            f'Inact={item.inactive_records}, Inc={item.inconclusive_records}, Interf={item.direct_counter_screen_hits})</summary>'
            '<div class="drawer-body">'
            f'<p class="drawer-note"><strong>Verdict rationale:</strong> {esc(item.verdict_rationale)}</p>'
            '<p class="drawer-muted">Run with full audit enabled (`litmus triage --html` or `include_full_audit=True`) to embed per-assay vote rows and links.</p>'
            '</div></details>'
        )

    n_assays = len(audit.evidence_records) + len(audit.stereoisomer_or_racemate_records)
    n_pdb = len(audit.pdb_cocrystals) + len(audit.stereoisomer_or_racemate_pdb_cocrystals)
    n_cs = (
        len(audit.interference.active_interference_hits)
        + len(audit.interference.inconclusive_interference_hits)
        + len(audit.interference.tested_clean_inactive)
        if audit.interference is not None
        else 0
    )

    advisory_items: list[str] = []
    if audit.readout_interference_advisory and audit.readout_interference_advisory.message:
        adv = audit.readout_interference_advisory
        advisory_items.append(f"<li><strong>Readout advisory ({esc(adv.status)}):</strong> {esc(adv.message)}</li>")
    if audit.reactivity and audit.reactivity.advisories:
        for msg in audit.reactivity.advisories:
            advisory_items.append(f"<li><strong>Reactivity:</strong> {esc(msg)}</li>")
    for tc in audit.target_annotation_conflicts:
        advisory_items.append(f"<li><strong>Target conflict ({esc(tc.severity)}, {esc(tc.assay_id)}):</strong> {esc(tc.message)}</li>")
    advisory_html = f'<ul class="drawer-list">{"".join(advisory_items)}</ul>' if advisory_items else ""

    rows_html: list[str] = []
    for rec in audit.evidence_records:
        rows_html.append(
            "<tr>"
            f"<td>{esc(rec.source)}</td>"
            f"<td>{_safe_link(rec.assay_id, rec.url)}</td>"
            f"<td>{esc(_format_endpoint_value(rec))}</td>"
            f"<td>{esc(rec.readout_technology)}</td>"
            f"<td>{esc(rec.relationship)}</td>"
            f"<td>{esc(_describe_assay_vote_role(rec))}</td>"
            "</tr>"
        )
    for rec in audit.stereoisomer_or_racemate_records:
        rows_html.append(
            '<tr class="row-muted">'
            f"<td>{esc(rec.source)}</td>"
            f"<td>{_safe_link(rec.assay_id, rec.url)}</td>"
            f"<td>{esc(_format_endpoint_value(rec))}</td>"
            f"<td>{esc(rec.readout_technology)}</td>"
            f"<td>{esc(rec.relationship)}</td>"
            f"<td>{esc(_describe_assay_vote_role(rec, is_stereo=True))}</td>"
            "</tr>"
        )
    for hit in audit.pdb_cocrystals:
        dist_txt = f"{hit.min_heavy_atom_dist_angstrom:.2f} Å" if hit.min_heavy_atom_dist_angstrom is not None else "n/a"
        rows_html.append(
            "<tr>"
            "<td>rcsb_pdb</td>"
            f"<td>{_safe_link(f'{hit.pdb_id}:{hit.ligand_comp_id}', hit.url)}</td>"
            f"<td>{esc(dist_txt)}</td>"
            "<td>3D_STRUCTURE</td>"
            f"<td>{esc(hit.relationship)}</td>"
            f"<td>{esc(_describe_pdb_vote_role(hit))}</td>"
            "</tr>"
        )
    for hit in audit.stereoisomer_or_racemate_pdb_cocrystals:
        dist_txt = f"{hit.min_heavy_atom_dist_angstrom:.2f} Å" if hit.min_heavy_atom_dist_angstrom is not None else "n/a"
        rows_html.append(
            '<tr class="row-muted">'
            "<td>rcsb_pdb</td>"
            f"<td>{_safe_link(f'{hit.pdb_id}:{hit.ligand_comp_id}', hit.url)}</td>"
            f"<td>{esc(dist_txt)}</td>"
            "<td>3D_STRUCTURE</td>"
            f"<td>{esc(hit.relationship)}</td>"
            f"<td>{esc(_describe_pdb_vote_role(hit, is_stereo=True))}</td>"
            "</tr>"
        )

    if rows_html:
        ev_table_html = (
            '<table class="ev-table">'
            "<thead><tr><th>Source</th><th>Assay / PDB</th><th>Endpoint &amp; Value</th>"
            "<th>Readout</th><th>Relationship</th><th>Vote Role</th></tr></thead>"
            f"<tbody>{''.join(rows_html)}</tbody></table>"
        )
    else:
        ev_table_html = '<p class="drawer-muted">No target assay or PDB co-crystal records located in checked sources.</p>'

    cs_html = ""
    if audit.interference is not None:
        inf = audit.interference
        flagged = list(inf.active_interference_hits) + list(inf.inconclusive_interference_hits)
        cs_bits: list[str] = []
        if flagged:
            items_s = "; ".join(
                f"{_safe_link(f'AID:{h.assay_aid}', h.url)} ({esc(h.mechanism)}, {esc(h.outcome)}"
                + (f", {h.ac50_um:.2f} µM" if h.ac50_um is not None else "")
                + ")"
                for h in flagged[:12]
            )
            cs_bits.append(f"<div><strong>Flagged counter-screens ({len(flagged)}):</strong> {items_s}</div>")
        if inf.tested_clean_inactive:
            clean_s = ", ".join(
                f"{_safe_link(f'AID:{h.assay_aid}', h.url)} ({esc(h.mechanism)})"
                for h in inf.tested_clean_inactive[:12]
            )
            cs_bits.append(f"<div><strong>Tested-clean counter-screens ({len(inf.tested_clean_inactive)}):</strong> {clean_s}</div>")
        if audit.readout_interference_advisory:
            adv = audit.readout_interference_advisory
            cs_bits.append(
                f'<div class="drawer-muted">AlphaScreen counter-screen coverage: '
                f"{adv.alphascreen_counter_screens_tested}/{adv.alphascreen_counter_screens_total} AIDs tested for exact compound.</div>"
            )
        if cs_bits:
            cs_html = f'<div class="cs-summary">{"".join(cs_bits)}</div>'

    cov = audit.coverage
    overall_note = (
        f"item_complete={item.coverage_complete} | " if item.coverage_complete != cov.complete else ""
    )
    cov_line = (
        f'<div class="drawer-muted">Coverage: {overall_note}complete={cov.complete} | direct_complete={cov.direct_evidence_complete} | '
        f"sources={esc(', '.join(cov.sources_searched) or 'none')} | failed={len(cov.failed_queries)}</div>"
    )
    cov_warn_html = "".join(
        f'<div class="drawer-note"><strong>Coverage warning:</strong> {esc(w)}</div>'
        for w in cov.warnings
    )
    return (
        '<details class="evidence-drawer">'
        f"<summary>Inspect Experimental Evidence &amp; Vote Ledger ({n_assays} assay record(s), {n_pdb} PDB, {n_cs} counter-screen record(s))</summary>"
        '<div class="drawer-body">'
        f'<p class="drawer-note"><strong>Verdict rationale:</strong> {esc(audit.verdict_rationale)}</p>'
        f"{advisory_html}"
        f"{ev_table_html}"
        f"{cs_html}"
        f"{cov_line}"
        f"{cov_warn_html}"
        "</div></details>"
    )


def render_triage_html_report(
    report: BatchTriageResult,
    *,
    output_path: Path | None = None,
) -> str:
    """Render a standalone zero-CDN interactive HTML hit-review report for a `BatchTriageResult`."""
    score_cols = _detect_numeric_score_columns(report.items)
    has_cns_mpo = any(it.cns_mpo is not None for it in report.items)
    if has_cns_mpo and "litmus_cns_mpo" not in score_cols:
        score_cols = [*score_cols, "litmus_cns_mpo"]
    rollup = report.rollup
    def esc(s: Any) -> str:
        return html.escape(str(s or ""), quote=True)

    cards_html: list[str] = []
    client_rows: list[dict[str, Any]] = []

    for item in report.items:
        smi = _extract_item_smiles(item)
        svg = _render_mol_svg(smi)
        title_str = item.supplied_name or item.display_name or item.input_query[:36]
        v_group = _verdict_group(item.verdict)
        interf_flag = (item.direct_counter_screen_hits + item.suspected_functional_cross_hits) > 0
        alpha_flag = item.alphascreen_risk != "NONE"

        numeric_scores: dict[str, float | None] = {}
        score_badges: list[str] = []
        for col in score_cols:
            if col == "litmus_cns_mpo":
                numeric_scores[col] = item.cns_mpo
                continue
            raw_v = item.extra_fields.get(col)
            try:
                fv = float(raw_v) if raw_v not in (None, "") else None
                if fv is not None and not math.isfinite(fv):
                    fv = None
            except (TypeError, ValueError):
                fv = None
            numeric_scores[col] = fv
            if fv is not None:
                score_badges.append(f'<span class="badge score-badge">{esc(col)}: {fv:.4g}</span>')

        cns_mpo_badge = ""
        if item.cns_mpo is not None:
            mpo_cls = {
                "FAVORABLE": "badge-ok",
                "MODERATE": "badge-amber",
                "LIABILITY": "badge-coral",
            }.get(str(item.bbb_tier or ""), "badge-muted")
            tier_txt = f" ({esc(item.bbb_tier)})" if item.bbb_tier else ""
            cns_mpo_badge = f'<span class="badge {mpo_cls}">CNS MPO: {item.cns_mpo:.2f}{tier_txt}</span>'

        sa_badge = (
            f'<span class="badge badge-muted">SA: {esc(item.sa_score)}</span>'
            if item.sa_score is not None
            else ""
        )
        buyability_badge = ""
        if item.buyability_class:
            buy_cls = {
                "IN_STOCK_COMMERCIAL": "badge-ok",
                "MAKE_ON_DEMAND_VIRTUAL": "badge-info",
                "CUSTOM_SYNTHESIS_LIKELY": "badge-amber",
                "UNKNOWN_AVAILABILITY": "badge-danger",
            }.get(item.buyability_class, "badge-muted")
            buyability_badge = f'<span class="badge {buy_cls}">Buyability: {esc(item.buyability_class)}</span>'

        patent_badge = ""
        if item.patent_status or item.patent_hits_count is not None:
            if item.patent_status == "INCOMPLETE_COVERAGE":
                pat_cls = "badge-danger"
            elif item.patent_status == "PATENT_CROSS_REFERENCE_ONLY":
                pat_cls = "badge-muted"
            elif (item.patent_hits_count or 0) > 0 or (
                item.patent_status
                and (
                    item.patent_status.startswith("PRIOR_PATENT")
                    or item.patent_status == "EXACT_STRUCTURE_PATENT_MENTIONED"
                )
            ):
                pat_cls = "badge-amber"
            else:
                pat_cls = "badge-ok"
            if item.patent_status and item.patent_hits_count is not None:
                pat_txt = f"{item.patent_status} ({item.patent_hits_count})"
            elif item.patent_status:
                pat_txt = item.patent_status
            else:
                pat_txt = str(item.patent_hits_count)
            patent_badge = f'<span class="badge {pat_cls}">Patents: {esc(pat_txt)}</span>'

        off_target_badge = ""
        if item.off_target_actives is not None:
            ot_cls = "badge-coral" if item.off_target_actives > 0 else "badge-ok"
            off_target_badge = f'<span class="badge {ot_cls}">Off-targets: {item.off_target_actives}</span>'
        elif item.audit is not None and item.audit.selectivity_profile is not None:
            off_target_badge = '<span class="badge badge-danger">Off-targets: N/A</span>'

        warhead_html = (
            f'<div class="warheads">Alerts: {esc(", ".join(item.warheads))}</div>'
            if item.warheads
            else ""
        )
        warn_html = "".join(
            f'<div class="syn-warn">{esc(w.code)}: {esc(w.message)}</div>'
            for w in item.synonym_warnings
        ) + "".join(
            f'<div class="syn-warn">STRUCTURE_TAG_DISAGREEMENT: {esc(sw)}</div>'
            for sw in item.structure_warnings
        )
        hyg_label = "N/A" if item.hygiene_passed is None else ("PASS" if item.hygiene_passed else "FAIL")
        hyg_cls = "badge-muted" if item.hygiene_passed is None else ("badge-ok" if item.hygiene_passed else "badge-danger")
        react_cls = {
            "NO_ALERT_MATCHED": "badge-ok",
            "TARGETED_COVALENT_WARHEAD": "badge-amber",
            "INDISCRIMINATE_ELECTROPHILE_OR_REACTIVE_NUISANCE": "badge-coral",
            "NOT_EVALUATED": "badge-muted",
        }.get(item.reactivity_tier, "badge-muted")
        drawer_html = _render_evidence_drawer(item)

        search_blob = " ".join(
            [
                str(title_str),
                str(item.display_name or ""),
                str(item.parent_inchikey or ""),
                str(item.verdict),
                str(item.verdict_rationale),
                str(item.buyability_class or ""),
                str(item.patent_status or ""),
                " ".join(item.warheads),
            ]
        ).lower()

        client_rows.append(
            {
                "idx": item.row_index,
                "verdict": item.verdict,
                "vgroup": v_group,
                "reactivity": item.reactivity_tier,
                "interf": interf_flag,
                "alpha": alpha_flag,
                "search": search_blob,
                "scores": numeric_scores,
            }
        )

        cards_html.append(
            f"""
            <article class="card" data-idx="{item.row_index}" data-vgroup="{esc(v_group)}" data-reactivity="{esc(item.reactivity_tier)}" data-interf="{1 if interf_flag else 0}" data-alpha="{1 if alpha_flag else 0}">
              <div class="svg-box">{svg}</div>
              <div class="card-body">
                <div class="card-head">
                  <span class="row-num">#{item.row_index + 1}</span>
                  <h3 class="cmpd-title">{esc(title_str)}</h3>
                  <span class="badge verdict-badge verdict-{esc(v_group)}">{esc(item.verdict)}</span>
                </div>
                <div class="meta-line">
                  <span>InChIKey: <code>{esc(item.parent_inchikey or "unresolved")}</code></span>
                  <span>Display: {esc(item.display_name or "-")}</span>
                </div>
                <div class="badge-row">
                  <span class="badge {hyg_cls}">Hygiene: {hyg_label}</span>
                  <span class="badge {react_cls}">{esc(item.reactivity_tier)}</span>
                  <span class="badge badge-info">Act/Inact/Inc: {item.active_records}/{item.inactive_records}/{item.inconclusive_records}</span>
                  <span class="badge {'badge-coral' if interf_flag else 'badge-muted'}">Interf: {item.direct_counter_screen_hits}</span>
                  <span class="badge {'badge-amber' if alpha_flag else 'badge-muted'}">AlphaScreen: {esc(item.alphascreen_risk)}</span>
                  <span class="badge {'badge-ok' if item.coverage_complete else 'badge-danger'}">Complete: {'yes' if item.coverage_complete else 'NO'}</span>
                  {cns_mpo_badge}
                  {sa_badge}
                  {buyability_badge}
                  {patent_badge}
                  {off_target_badge}
                  {''.join(score_badges)}
                </div>
                {warhead_html}
                {warn_html}
                <p class="rationale">{esc(item.verdict_rationale)}</p>
                {drawer_html}
              </div>
            </article>
            """
        )

    sort_options = ['<option value="idx_asc">Sort: Row Order (#)</option>', '<option value="verdict_asc">Sort: Verdict</option>']
    for col in score_cols:
        sort_options.append(f'<option value="score_desc:{esc(col)}">Sort: {esc(col)} (High → Low)</option>')
        sort_options.append(f'<option value="score_asc:{esc(col)}">Sort: {esc(col)} (Low → High)</option>')

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>litmus-bio Triage Report — {esc(report.uniprot_id)}</title>
<style>
  :root {{
    --bg: #f8fafc; --surface: #ffffff; --border: #e2e8f0; --text: #0f172a; --muted: #475569;
    --accent: #0f766e; --ok: #15803d; --amber: #b45309; --coral: #be123c; --danger: #b91c1c;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); }}
  header {{ background: #0f172a; color: #f8fafc; padding: 20px 28px; }}
  header h1 {{ margin: 0 0 6px 0; font-size: 20px; }}
  header p {{ margin: 0; font-size: 13px; color: #cbd5e1; }}
  main {{ max-width: 1260px; margin: 20px auto; padding: 0 20px 40px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(135px, 1fr)); gap: 10px; margin-bottom: 18px; }}
  .kpi {{ background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; }}
  .kpi .k-val {{ font-size: 20px; font-weight: 700; }}
  .kpi .k-lbl {{ font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
  .controls {{ background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 14px; margin-bottom: 16px; display: flex; flex-direction: column; gap: 10px; }}
  .ctrl-row {{ display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }}
  .ctrl-lbl {{ font-size: 12px; font-weight: 600; color: var(--muted); margin-right: 4px; }}
  .pill {{ border: 1px solid var(--border); background: #f1f5f9; color: var(--text); padding: 4px 10px; border-radius: 999px; font-size: 12px; cursor: pointer; }}
  .pill.active {{ background: #0f172a; color: #fff; border-color: #0f172a; }}
  input[type="search"], select {{ padding: 6px 10px; border: 1px solid var(--border); border-radius: 6px; font-size: 13px; background: #fff; }}
  input[type="search"] {{ min-width: 240px; flex: 1; }}
  #cards {{ display: flex; flex-direction: column; gap: 12px; }}
  .card {{ display: grid; grid-template-columns: 240px 1fr; gap: 16px; background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 14px; }}
  @media (max-width: 720px) {{ .card {{ grid-template-columns: 1fr; }} }}
  .svg-box {{ display: flex; align-items: center; justify-content: center; background: #fcfcfd; border: 1px solid #eef2f6; border-radius: 8px; min-height: 142px; overflow: hidden; }}
  .svg-placeholder {{ font-size: 12px; color: var(--muted); }}
  .card-head {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-bottom: 6px; }}
  .row-num {{ font-size: 12px; font-weight: 700; color: var(--muted); }}
  .cmpd-title {{ margin: 0; font-size: 16px; }}
  .meta-line {{ display: flex; flex-wrap: wrap; gap: 14px; font-size: 12px; color: var(--muted); margin-bottom: 8px; }}
  .badge-row {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 8px; }}
  .badge {{ display: inline-block; font-size: 11px; font-weight: 600; padding: 2px 8px; border-radius: 6px; }}
  .badge-ok {{ background: #dcfce7; color: #166534; }}
  .badge-amber {{ background: #fef3c7; color: #92400e; }}
  .badge-coral {{ background: #ffe4e6; color: #9f1239; }}
  .badge-danger {{ background: #fee2e2; color: #991b1b; }}
  .badge-info {{ background: #e0f2fe; color: #075985; }}
  .badge-muted {{ background: #f1f5f9; color: #475569; }}
  .score-badge {{ background: #ede9fe; color: #5b21b6; }}
  .verdict-CONFIRMED_ACTIVE {{ background: #dcfce7; color: #166534; }}
  .verdict-KNOWN_INACTIVE {{ background: #fee2e2; color: #991b1b; }}
  .verdict-GENUINELY_UNTESTED_IN_SEARCHED_SOURCES {{ background: #e0f2fe; color: #075985; }}
  .verdict-CONFLICTING {{ background: #ffedd5; color: #9a3412; }}
  .verdict-INCOMPLETE_COVERAGE {{ background: #fae8ff; color: #86198f; }}
  .verdict-HYGIENE_FAILED {{ background: #fecdd3; color: #881337; }}
  .warheads {{ font-size: 12px; font-weight: 600; color: #92400e; margin-bottom: 4px; }}
  .syn-warn {{ font-size: 12px; font-weight: 600; color: #991b1b; margin-bottom: 4px; }}
  .rationale {{ margin: 4px 0 0; font-size: 13px; color: #334155; line-height: 1.45; }}
  .evidence-drawer {{ margin-top: 8px; border-top: 1px solid var(--border); padding-top: 6px; font-size: 12px; }}
  .evidence-drawer summary {{ cursor: pointer; font-weight: 600; color: var(--accent); user-select: none; }}
  .drawer-body {{ margin-top: 8px; display: flex; flex-direction: column; gap: 6px; }}
  .drawer-note {{ margin: 0; color: #1e293b; }}
  .drawer-muted {{ margin: 0; font-size: 11px; color: var(--muted); }}
  .drawer-list {{ margin: 0; padding-left: 18px; color: #334155; }}
  .ev-table {{ width: 100%; border-collapse: collapse; font-size: 11.5px; margin-top: 4px; }}
  .ev-table th, .ev-table td {{ text-align: left; padding: 4px 6px; border-bottom: 1px solid #e2e8f0; vertical-align: top; }}
  .ev-table th {{ background: #f8fafc; color: #475569; font-weight: 600; }}
  .ev-table tr.row-muted td {{ color: #64748b; background: #fafafa; }}
  .ev-table a, .cs-summary a {{ color: #0f766e; text-decoration: none; }}
  .ev-table a:hover, .cs-summary a:hover {{ text-decoration: underline; }}
  .cs-summary {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 6px; padding: 6px 8px; display: flex; flex-direction: column; gap: 4px; }}
  .legend {{ font-size: 11px; color: var(--muted); margin-top: 4px; }}
  .hidden {{ display: none !important; }}
</style>
</head>
<body>
<header>
  <h1>litmus-bio Triage Report — {esc(report.uniprot_id)} ({esc(report.target_name or "unlabeled")})</h1>
  <p>Offline self-contained report (zero external CDN requests). Amber highlight = targeted covalent warhead; Coral highlight = indiscriminate electrophile / reactive alert.</p>
</header>
<main>
  <section class="kpis">
    <div class="kpi"><div class="k-val">{rollup.get("total", len(report.items))}</div><div class="k-lbl">Total</div></div>
    <div class="kpi"><div class="k-val">{rollup.get("untested_in_checked_sources", 0)}</div><div class="k-lbl">Untested</div></div>
    <div class="kpi"><div class="k-val">{rollup.get("known_inactive", 0)}</div><div class="k-lbl">Known Inactive</div></div>
    <div class="kpi"><div class="k-val">{rollup.get("confirmed_active", 0)}</div><div class="k-lbl">Confirmed Active</div></div>
    <div class="kpi"><div class="k-val">{rollup.get("conflicting_or_ambiguous", 0)}</div><div class="k-lbl">Conflicting</div></div>
    <div class="kpi"><div class="k-val">{rollup.get("incomplete_coverage", 0)}</div><div class="k-lbl">Incomplete</div></div>
    <div class="kpi"><div class="k-val">{rollup.get("covalent_warhead_flagged", 0)}</div><div class="k-lbl">Covalent Warhead</div></div>
    <div class="kpi"><div class="k-val">{rollup.get("alphascreen_flagged", 0)}</div><div class="k-lbl">AlphaScreen Risk</div></div>
  </section>

  <section class="controls">
    <div class="ctrl-row" id="verdict-pills">
      <span class="ctrl-lbl">Verdict:</span>
      <button class="pill active" data-filter="verdict" data-val="ALL">All</button>
      <button class="pill" data-filter="verdict" data-val="GENUINELY_UNTESTED_IN_SEARCHED_SOURCES">Untested</button>
      <button class="pill" data-filter="verdict" data-val="KNOWN_INACTIVE">Known Inactive</button>
      <button class="pill" data-filter="verdict" data-val="CONFIRMED_ACTIVE">Confirmed Active</button>
      <button class="pill" data-filter="verdict" data-val="CONFLICTING">Conflicting</button>
      <button class="pill" data-filter="verdict" data-val="INCOMPLETE_COVERAGE">Incomplete</button>
      <button class="pill" data-filter="verdict" data-val="HYGIENE_FAILED">Hygiene Failed</button>
    </div>
    <div class="ctrl-row" id="react-pills">
      <span class="ctrl-lbl">Reactivity:</span>
      <button class="pill active" data-filter="reactivity" data-val="ALL">All</button>
      <button class="pill" data-filter="reactivity" data-val="NO_ALERT_MATCHED">No Alert Matched</button>
      <button class="pill" data-filter="reactivity" data-val="TARGETED_COVALENT_WARHEAD">Targeted Warhead</button>
      <button class="pill" data-filter="reactivity" data-val="INDISCRIMINATE_ELECTROPHILE_OR_REACTIVE_NUISANCE">Indiscriminate Electrophile</button>
      <button class="pill" data-filter="reactivity" data-val="NOT_EVALUATED">Not Evaluated</button>
      <span class="ctrl-lbl" style="margin-left:10px;">Interference:</span>
      <button class="pill active" data-filter="risk" data-val="ALL">All</button>
      <button class="pill" data-filter="risk" data-val="INTERF">Interference Hit</button>
      <button class="pill" data-filter="risk" data-val="ALPHA">AlphaScreen Risk</button>
    </div>
    <div class="ctrl-row">
      <input type="search" id="search-box" placeholder="Filter by compound name, InChIKey, warhead, or rationale..." />
      <select id="sort-select">{''.join(sort_options)}</select>
      <span id="visible-count" class="ctrl-lbl">Showing {len(report.items)} / {len(report.items)}</span>
    </div>
  </section>

  <section id="cards">
    {''.join(cards_html)}
  </section>
</main>
<script>
(function() {{
  const ROWS = {_safe_json_for_script(client_rows)};
  const rowMap = new Map(ROWS.map(r => [String(r.idx), r]));
  const state = {{ verdict: "ALL", reactivity: "ALL", risk: "ALL", search: "", sort: "idx_asc" }};
  const container = document.getElementById("cards");
  const countEl = document.getElementById("visible-count");

  function apply() {{
    const cards = Array.from(container.querySelectorAll(".card"));
    let visible = 0;
    for (const c of cards) {{
      const r = rowMap.get(c.dataset.idx);
      const okV = state.verdict === "ALL" || r.vgroup === state.verdict;
      const okR = state.reactivity === "ALL" || r.reactivity === state.reactivity;
      const okK = state.risk === "ALL" || (state.risk === "INTERF" && r.interf) || (state.risk === "ALPHA" && r.alpha);
      const okS = !state.search || r.search.includes(state.search);
      const show = okV && okR && okK && okS;
      c.classList.toggle("hidden", !show);
      if (show) visible += 1;
    }}
    cards.sort((a, b) => {{
      const ra = rowMap.get(a.dataset.idx), rb = rowMap.get(b.dataset.idx);
      if (state.sort === "verdict_asc") return ra.verdict.localeCompare(rb.verdict) || (ra.idx - rb.idx);
      if (state.sort.startsWith("score_")) {{
        const dir = state.sort.startsWith("score_desc:") ? -1 : 1;
        const col = state.sort.split(":").slice(1).join(":");
        const va = ra.scores[col], vb = rb.scores[col];
        if (va == null && vb == null) return ra.idx - rb.idx;
        if (va == null) return 1;
        if (vb == null) return -1;
        return dir * (va - vb) || (ra.idx - rb.idx);
      }}
      return ra.idx - rb.idx;
    }});
    for (const c of cards) container.appendChild(c);
    countEl.textContent = "Showing " + visible + " / " + cards.length;
  }}

  document.querySelectorAll(".pill").forEach(btn => {{
    btn.addEventListener("click", () => {{
      const f = btn.dataset.filter;
      state[f] = btn.dataset.val;
      document.querySelectorAll('.pill[data-filter="' + f + '"]').forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      apply();
    }});
  }});
  document.getElementById("search-box").addEventListener("input", e => {{
    state.search = (e.target.value || "").trim().toLowerCase();
    apply();
  }});
  document.getElementById("sort-select").addEventListener("change", e => {{
    state.sort = e.target.value;
    apply();
  }});
}})();
</script>
</body>
</html>
"""
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(page, encoding="utf-8")
    return page
