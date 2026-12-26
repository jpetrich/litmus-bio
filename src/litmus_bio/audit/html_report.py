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

from litmus_bio.audit.models import BatchTriageResult, TriageItemResult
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

        warhead_html = (
            f'<div class="warheads">Alerts: {esc(", ".join(item.warheads))}</div>'
            if item.warheads
            else ""
        )
        warn_html = "".join(
            f'<div class="syn-warn">{esc(w.code)}: {esc(w.message)}</div>'
            for w in item.synonym_warnings
        )
        hyg_label = "N/A" if item.hygiene_passed is None else ("PASS" if item.hygiene_passed else "FAIL")
        hyg_cls = "badge-muted" if item.hygiene_passed is None else ("badge-ok" if item.hygiene_passed else "badge-danger")
        react_cls = {
            "NON_COVALENT_CLEAN": "badge-ok",
            "TARGETED_COVALENT_WARHEAD": "badge-amber",
            "INDISCRIMINATE_ELECTROPHILE_OR_REACTIVE_NUISANCE": "badge-coral",
        }.get(item.reactivity_tier, "badge-muted")

        search_blob = " ".join(
            [
                str(title_str),
                str(item.display_name or ""),
                str(item.parent_inchikey or ""),
                str(item.verdict),
                str(item.verdict_rationale),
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
                  {''.join(score_badges)}
                </div>
                {warhead_html}
                {warn_html}
                <p class="rationale">{esc(item.verdict_rationale)}</p>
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
      <button class="pill" data-filter="reactivity" data-val="NON_COVALENT_CLEAN">Clean</button>
      <button class="pill" data-filter="reactivity" data-val="TARGETED_COVALENT_WARHEAD">Targeted Warhead</button>
      <button class="pill" data-filter="reactivity" data-val="INDISCRIMINATE_ELECTROPHILE_OR_REACTIVE_NUISANCE">Indiscriminate Electrophile</button>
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
