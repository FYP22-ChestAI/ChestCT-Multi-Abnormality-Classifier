"""Start page: what the project does, where each phase got to, the best model, and where to go next."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from app import charts, names, ui
from app.phase3 import MILESTONES

st.markdown("# ChestAI")
st.markdown("##### Resource-efficient multi-abnormality classification of chest CT")
st.caption("A CT foundation model (DALE-CT-2S, fine-tuned with LoRA in Phase 2) encodes axial slices; an "
           "attention-based multiple-instance classifier reads the stack and scores 18 findings at once. Phase 3 "
           "(LASS) chooses which slices to encode, so the expensive encoder runs on about a tenth of them. The "
           "clinical report turns each score into **present**, **uncertain** (a person should look) or **absent**. "
           "Phase 4 analysed the errors finding by finding and kept an ensemble of aggregators. Phase 5 made LASS more "
           "accurate with 5,000 more training patients and a stronger aggregation head (query MIL), and compared every "
           "aggregator with its full-slice twin.")

r = ui.results()
models = ui.models()
if r is None or not models:
    st.stop()
by_hash = {m.hash8: m for m in models}
p3 = ui.phase3()
p4 = ui.phase4()
P4_KEPT = "P2 + p4_qmil_tf_q4 + p4_cmm_abmil + p4_cmm_qmil_tf_q4  vs  P2 10 seeds"
p4k = next((r for r in p4["control_test"] if r["tag"] == P4_KEPT), None) if p4 else None
p5 = ui.phase5()
P5M, P5P2, P5C = ("Phase-5 LASS (12.8k, 4-head ensemble)", "Phase 2 (6.8k train, all slices)",
                  "Phase 2 control (12.8k train, all slices)")
p5t = {r["model"]: r for r in p5["final_models"] if r["split"] == "test"} if p5 else {}
p5d = {r["model"]: r for r in p5["final_pairs"] if r["split"] == "test"} if p5 else {}
p5g = {r["key"]: r for r in p5.get("grid_models", []) if r["split"] == "test"} if p5 else {}
p5gp = {(r["new"], r["old"]): r for r in p5.get("grid_pairs", []) if r["split"] == "test"} if p5 else {}
data = ui.dataset()

best = models[0]
m = st.columns(5)
m[0].metric("Trained configurations", len(models), border=True)
m[1].metric("Training runs (seeds)", int((r.runs["status"] == "finished").sum()), border=True)
m[2].metric("Slice-selection configurations", len(p3.rows) if p3 else "–", border=True,
            help="Phase 3: every method and budget, heads retrained on the chosen slices (5 seeds each).")
if data is not None:
    scans, findings, _ = data
    counts = scans["split"].value_counts()
    m[3].metric("CT scans (train / val / test)", f"{len(scans):,}", border=True,
                help=" · ".join(f"{s}: {int(counts.get(s, 0)):,}" for s in ("train", "val", "test")))
    m[4].metric("Findings per scan", len(findings), border=True)

left, right = st.columns([2, 3], gap="large")
with left:
    with st.container(border=True):
        st.markdown("**Best single model on the test set**")
        st.markdown(f"### {best.label}")
        a, b = st.columns(2)
        a.metric("Macro AUROC", f"{best.score:.4f}" if best.score is not None else "–",
                 help="Seed ensemble (the seeds' probabilities averaged), as in the progress reports.")
        b.metric("Macro AUPRC", f"{best.ensemble_auprc:.4f}" if best.ensemble_auprc is not None else "–")
        card = ui.ensemble_reports(r)
        if best.config_hash in card.index:
            c = card.loc[best.config_hash]
            a, b = st.columns(2)
            a.metric("False alarms / scan", f"{c['report_fp_per_scan']:.2f}",
                     help="Findings called present that the report does not mention, per scan.")
            b.metric("Findings passing the clinical gate",
                     f"{int(c['labels_supported'])} of {len(data[1]) if data is not None else 18}",
                     help="Every rule of the per-finding clinical gate met (see Evaluation criteria).")
        st.caption(f"{'Reads every slice' if not best.lass else 'Reads the LASS slices'} · {len(best.seeds)} seeds · "
                   f"experiment `{best.name}`, config `{best.hash8}`")

    if p3 is not None:
        pick = p3.row(p3.pick)
        with st.container(border=True):
            st.markdown("**Phase 3: LASS slice selection**")
            a, b, c = st.columns(3)
            a.metric("Encoder compute", f"{pick['flops']:.1f} %", help="Of Phase 2, which encodes every slice.")
            b.metric("Slices encoded", f"{pick['slices']:.1f}", help="Per scan on average, of ~226.")
            c.metric("Macro AUROC", f"{pick['auroc']:.4f}", delta=f"{pick['d_au']:+.4f} vs Phase 2",
                     delta_color="off", delta_arrow="off")
            st.caption(f"{pick['method']}, budget {int(pick['k'])}. {pick['exit_rate']:.0%} of scans stop after the "
                       "first half of the budget.")

    if p4k is not None:
        with st.container(border=True):
            st.markdown("**Phase 4: error analysis (kept: aggregator ensemble)**")
            a, b, c = st.columns(3)
            a.metric("Macro AUROC", f"{p4k['auroc']:.4f}", help="Test, Phase 2 + three Phase-4 aggregator heads.")
            b.metric("vs 10-seed Phase 2", f"{p4k['d']:+.4f}",
                     help=f"Test, 95% CI {p4k['lo']:+.4f} to {p4k['hi']:+.4f} (seed-matched control).")
            c.metric("7 weak findings", f"{p4k['weak7']:+.3f}", help="Mean test change; limited by the slice encoder.")
            st.caption("Labels, aggregator, CT measurements, HU window and resolution were each tested as the cause of "
                       "the weak findings; none moves them.")

    if "lass_qmil" in p5g:
        with st.container(border=True):
            st.markdown("**Phase 5: a more accurate LASS model (current method)**")
            pm, vb, ve = p5g["lass_qmil"], p5gp[("lass_qmil", "full_abmil")], p5gp[("lass_ens", "lass_qmil")]
            a, b, c = st.columns(3)
            a.metric("Macro AUROC", f"{pm['auroc']:.4f}", help="Test; LASS + query MIL (one aggregator, 5 seeds) on "
                     "LASS's ~22 slices, trained on 12,775 scans.")
            b.metric("vs full slices, same data", f"{vb['auroc']:+.4f}",
                     help=f"Test, 95% CI {vb['auroc_lo']:+.4f} to {vb['auroc_hi']:+.4f}, against reading every slice "
                          f"with the Phase-2 head on the same 12,775 scans. AUPRC {vb['auprc']:+.4f} "
                          f"({vb['auprc_lo']:+.4f} to {vb['auprc_hi']:+.4f}).")
            c.metric("4-head ensemble", f"{p5g['lass_ens']['auroc']:.4f}", f"{ve['auroc']:+.4f}",
                     help=f"A separate, performance-oriented result (20 networks). Test, 95% CI of the gain over the "
                          f"primary {ve['auroc_lo']:+.4f} to {ve['auroc_hi']:+.4f}.")
            st.caption(f"Same LASS selection as Phase 3, so {pick['flops'] if p3 is not None else 10:.1f} % of the encoder "
                       "compute; the head is negligible next to the encoder.")
    elif P5M in p5t:
        with st.container(border=True):
            st.markdown("**Phase 5: a more accurate LASS model (current best)**")
            vp2, vc = p5d[f"{P5M} vs {P5P2}"], p5d[f"{P5M} vs {P5C}"]
            a, b, c = st.columns(3)
            a.metric("Macro AUROC", f"{p5t[P5M]['auroc']:.4f}", help="Test; 4 aggregator heads on LASS's ~22 slices, "
                     "trained on 12,775 scans.")
            b.metric("vs Phase 2", f"{vp2['auroc']:+.4f}", help=f"Test, 95% CI {vp2['lo']:+.4f} to {vp2['hi']:+.4f}.")
            c.metric("vs Phase 2, same data", f"{vc['auroc']:+.4f}",
                     help=f"Test, 95% CI {vc['lo']:+.4f} to {vc['hi']:+.4f} (a tie); weak findings {vc['weak7']:+.4f}. "
                          f"AUPRC {vc['auprc']:+.4f} ({vc['aplo']:+.4f} to {vc['aphi']:+.4f}).")
            st.caption(f"Same LASS selection as Phase 3, so {pick['flops'] if p3 is not None else 10:.1f} % of the encoder "
                       "compute. Matches Phase 2 retrained on the same data, and is better on the weak findings.")

    rad = ui.rad_chestct()
    if rad is not None:
        with st.container(border=True):
            st.markdown("**External test: RAD-ChestCT (another hospital)**")
            zm, gap = rad["zero_shot"]["summary"]["models"], rad["zero_shot"]["summary"]["lass_minus_full"]["auroc"]
            a, b, c = st.columns(3)
            a.metric("LASS, no adaptation", f"{zm['lass']['macro_auroc']['value']:.3f}",
                     help="RAD test (360 scans), macro AUROC over the 14 findings that map from one label set to the other.")
            b.metric("vs full slices", f"{gap['value']:+.3f}", help=f"Paired 95% CI {gap['lo']:+.4f} to {gap['hi']:+.4f}.")
            if rad["test"]:
                rec = rad["test"]["summary"]["recommended"]["strategy"]
                g = next(x for x in rad["test"]["gains"] if x["run"] == f"a6_lass_{rec}_f100d0")
                c.metric("LASS, adapted", f"{g['auroc']:.3f}", f"{g['gain_auroc']:+.3f}",
                         help=f"Strategy {rec}, 2,286 RAD training scans. 95% CI of the gain {g['gain_auroc_lo']:+.4f} to "
                              f"{g['gain_auroc_hi']:+.4f}.")
            else:
                c.metric("LASS, adapted", "running", help="RAD test is read once, when every adaptation run is finished.")
            st.caption("14 findings, so not comparable with the 18-finding scores above.")

    for page, label, icon in [("views/dataset.py", "Dataset", ":material/database:"),
                              ("views/compare.py", "Compare models", ":material/leaderboard:"),
                              ("views/selection.py", "Slice selection (Phase 3)", ":material/filter_list:"),
                              ("views/phase4.py", "Error analysis (Phase 4)", ":material/troubleshoot:"),
                              ("views/phase5.py", "Better LASS (Phase 5)", ":material/trending_up:"),
                              ("views/external.py", "External test (RAD-ChestCT)", ":material/public:"),
                              ("views/criteria.py", "Evaluation criteria", ":material/rule:"),
                              ("views/predict.py", "Predict a scan", ":material/radiology:")]:
        st.page_link(page, label=f"**{label} →**", icon=icon)

with right:
    steps = [{"step": f"{phase}|{what}", "phase": phase, "auroc": by_hash[h].score, "compute": "100 % compute"}
             for phase, what, h in MILESTONES if h in by_hash and by_hash[h].score is not None]
    if p3 is not None:
        pick = p3.row(p3.pick)
        steps.append({"step": "Phase 3|LASS · ABMIL", "phase": "Phase 3", "auroc": float(pick["auroc"]),
                      "compute": f"{pick['flops']:.1f} % compute"})
    if p4k is not None:
        steps.append({"step": "Phase 4|Full · 4-head ensemble", "phase": "Phase 4", "auroc": float(p4k["auroc"]),
                      "compute": "100 % compute, 4 heads"})
    if "lass_qmil" in p5g:
        steps.append({"step": "Phase 5|LASS · QMIL ★", "phase": "Phase 5", "auroc": float(p5g["lass_qmil"]["auroc"]),
                      "compute": f"{pick['flops'] if p3 is not None else 10:.1f} % compute"})
    elif P5M in p5t:
        steps.append({"step": "Phase 5|LASS + 4 heads + data", "phase": "Phase 5", "auroc": float(p5t[P5M]["auroc"]),
                      "compute": f"{pick['flops'] if p3 is not None else 10:.1f} % compute"})
    if steps:
        st.markdown("**Where the project stands**")
        st.altair_chart(charts.phase_progress(pd.DataFrame(steps)), width="stretch")
        st.caption("Test macro AUROC of each phase's main model (5-seed ensemble, 3,037 test scans). Phase 3 keeps "
                   "most of the Phase-2 accuracy at about a tenth of the encoder compute; Phase 4's aggregator "
                   "ensemble adds a small, replicated gain over Phase 2; Phase 5's primary LASS model (one query-MIL head) "
                   "matches reading every slice on the same, larger training set at the same tenth of the compute.")
    tested = [mm for mm in models if mm.score is not None]
    if tested:
        frame = pd.DataFrame([{"model": mm.label, "mean": mm.score, "std": float("nan"), "seeds": len(mm.seeds)}
                              for mm in tested])
        st.markdown("**Test macro AUROC by model**")
        st.altair_chart(charts.metric_bars(frame, "macro_auroc", "Macro AUROC (test, seed ensemble)"),
                        width="stretch")
        st.caption(names.LEGEND)
