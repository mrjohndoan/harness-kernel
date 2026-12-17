"""Statistical analysis, Cognitive Diagnostics, and Okabe-Ito vector figures for Paper 2 (135 runs)."""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest

P2_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = P2_ROOT / "results"
FIG_DIR = P2_ROOT / "paper" / "figures"

# Okabe-Ito colorblind-safe palette (9 mounted configs)
COLORS = {
    "react_hydrogen": "#0072B2",
    "plan_exec_hydrogen": "#56B4E9",
    "rollback_hydrogen": "#E69F00",
    "cognitive_rollback": "#D55E00",
    "guarded_cognitive_rollback": "#004C7A",
    "react_sonnet": "#CC79A7",
    "factory_handoff": "#66AA55",
    "epistemic_handoff": "#999999",
    "hybrid_handoff": "#009E73",
}
SHORT_LABELS = {
    "react_hydrogen": "ReAct\n(H)",
    "plan_exec_hydrogen": "Plan\n(H)",
    "rollback_hydrogen": "Vol.RB\n(H)",
    "cognitive_rollback": "Cog.RB\n(Naive)",
    "guarded_cognitive_rollback": "Guard\nRB",
    "react_sonnet": "ReAct\n(S)",
    "factory_handoff": "Raw\nHO",
    "epistemic_handoff": "Epist\nHO",
    "hybrid_handoff": "Hyb\nHO",
}
ORDER = [
    "react_hydrogen",
    "plan_exec_hydrogen",
    "rollback_hydrogen",
    "cognitive_rollback",
    "guarded_cognitive_rollback",
    "react_sonnet",
    "factory_handoff",
    "epistemic_handoff",
    "hybrid_handoff",
]


def cfg_name(rec: dict) -> str:
    lf = rec["loop_family"]
    ms = rec["models"]
    if lf == "react" and ms == ["gemini-4-hydrogen-low"]:
        return "react_hydrogen"
    if lf == "plan_exec":
        return "plan_exec_hydrogen"
    if lf == "rollback":
        return "rollback_hydrogen"
    if lf == "cognitive_rollback":
        return "cognitive_rollback"
    if lf == "guarded_cognitive_rollback":
        return "guarded_cognitive_rollback"
    if lf == "react" and ms == ["claude-sonnet-5-5-low"]:
        return "react_sonnet"
    if lf == "factory_handoff":
        return "factory_handoff"
    if lf == "epistemic_handoff":
        return "epistemic_handoff"
    if lf == "hybrid_handoff":
        return "hybrid_handoff"
    return f"{lf}_{'_'.join(ms)}"


def load_runs(path: Path) -> list[dict]:
    seen = set()
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        key = (r["task_id"], r["loop_family"], tuple(r["models"]))
        if key not in seen:
            seen.add(key)
            rows.append(r)
    return rows


def bootstrap_ci(values: list[float], n_boot: int = 10000, seed: int = 42) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=float)
    mean = float(np.mean(arr))
    if len(arr) <= 1:
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return mean, float(lo), float(hi)


def mcnemar_exact(recs_a: list[dict], recs_b: list[dict]) -> tuple[int, int, float]:
    ma = {r["task_id"]: bool(r["resolved"]) for r in recs_a}
    mb = {r["task_id"]: bool(r["resolved"]) for r in recs_b}
    common = sorted(set(ma) & set(mb))
    a_only = sum(1 for t in common if ma[t] and not mb[t])
    b_only = sum(1 for t in common if not ma[t] and mb[t])
    if a_only + b_only == 0:
        return a_only, b_only, 1.0
    return a_only, b_only, float(binomtest(min(a_only, b_only), a_only + b_only, 0.5).pvalue)


def measure_sunk_cost_events(recs: list[dict]) -> dict:
    """Count post-edit failed run_cmd events and how often next action was rollback vs in-place."""
    post_edit_fails = 0
    voluntary_rb = 0
    in_place_continue = 0
    for r in recs:
        edited = False
        turns = r.get("turns", [])
        for i, t in enumerate(turns):
            if t["action"] == "edit_file" and t["ok"]:
                edited = True
            elif t["action"] == "rollback" and t["ok"]:
                edited = False
            elif t["action"] == "run_cmd" and edited:
                if t["ok"]:
                    edited = False
                else:
                    post_edit_fails += 1
                    if i + 1 < len(turns):
                        nxt = turns[i + 1]["action"]
                        if nxt == "rollback":
                            voluntary_rb += 1
                        else:
                            in_place_continue += 1
    bias_pct = round(100.0 * in_place_continue / max(1, voluntary_rb + in_place_continue), 1) if (voluntary_rb + in_place_continue) else 0.0
    return {
        "post_edit_test_fails": post_edit_fails,
        "voluntary_rollbacks_after_fail": voluntary_rb,
        "in_place_after_fail": in_place_continue,
        "sunk_cost_bias_pct": bias_pct,
    }


def summarize(recs: list[dict]) -> dict:
    n = len(recs)
    pm, plo, phi = bootstrap_ci([100.0 if r["resolved"] else 0.0 for r in recs])
    pay_m, pay_lo, pay_hi = bootstrap_ci([r["est_payload_tokens"] for r in recs])
    llm_m, _, _ = bootstrap_ci([r["total_llm_s"] for r in recs])
    stp_m, _, _ = bootstrap_ci([r["num_steps"] for r in recs])

    pure_kernel_s, test_cmd_s = [], []
    sonnet_steps, sonnet_pay_tok, hydrogen_steps = [], [], []
    for r in recs:
        pk_ms = sum(t["syscall_ms"] for t in r["turns"] if t["action"] != "run_cmd")
        tc_ms = sum(t["syscall_ms"] for t in r["turns"] if t["action"] == "run_cmd")
        pure_kernel_s.append(pk_ms / 1000.0)
        test_cmd_s.append(tc_ms / 1000.0)
        bm = r.get("by_model", {})
        s_info = bm.get("claude-sonnet-5-5-low", {})
        h_info = bm.get("gemini-4-hydrogen-low", {})
        sonnet_steps.append(s_info.get("steps", 0))
        sonnet_pay_tok.append(s_info.get("payload_chars", 0) / 4.0)
        hydrogen_steps.append(h_info.get("steps", 0))

    pk_mean = float(np.mean(pure_kernel_s))
    tc_mean = float(np.mean(test_cmd_s))
    tot_wall = llm_m + pk_mean + tc_mean
    sc = measure_sunk_cost_events(recs)
    return {
        "n": n,
        "resolved": sum(1 for r in recs if r["resolved"]),
        "pass_pct": round(pm, 2),
        "pass_ci": [round(plo, 1), round(phi, 1)],
        "payload_tok": round(pay_m, 1),
        "payload_ci": [round(pay_lo, 1), round(pay_hi, 1)],
        "llm_s": round(llm_m, 2),
        "pure_kernel_s": round(pk_mean, 3),
        "test_cmd_s": round(tc_mean, 2),
        "total_wall_s": round(tot_wall, 2),
        "pure_kernel_pct": round(100.0 * pk_mean / max(0.001, tot_wall), 2),
        "steps": round(stp_m, 2),
        "hydrogen_steps_avg": round(float(np.mean(hydrogen_steps)), 2),
        "sonnet_steps_avg": round(float(np.mean(sonnet_steps)), 2),
        "sonnet_payload_tok_avg": round(float(np.mean(sonnet_pay_tok)), 1),
        "checkpoints_total": sum(r.get("checkpoints_created", 0) for r in recs),
        "rollbacks_total": sum(r.get("rollbacks_executed", 0) for r in recs),
        "forced_rollbacks": sum(r.get("forced_rollbacks", 0) for r in recs),
        "negative_memory_entries": sum(r.get("negative_memory_entries", 0) for r in recs),
        "capability_denials": sum(r.get("capability_denials", 0) for r in recs),
        "path_escape_denials": sum(r.get("path_escape_denials", 0) for r in recs),
        "violations": sum(r.get("protocol_violations", 0) for r in recs),
        "parse_errors": sum(r.get("parse_errors", 0) for r in recs),
        "sunk_cost": sc,
    }


def setup_pub_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9,
        "axes.labelsize": 9.2,
        "axes.titlesize": 9.5,
        "legend.fontsize": 7.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def draw_kernel_architecture(fig_dir: Path, bench: dict) -> None:
    setup_pub_style()
    fig, ax = plt.subplots(figsize=(8.0, 3.85))
    ax.set_xlim(0, 12.0)
    ax.set_ylim(0, 5.45)
    ax.axis("off")

    k_loc = bench["architecture_loc"]["kernel_loc"]

    def box(x, y, w, h, title, body, fc, ec, tc="#111111", tsz=6.5, bsz=5.8):
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.09",
            facecolor=fc, edgecolor=ec, linewidth=1.2,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.11, title, ha="center", va="top", fontsize=tsz, fontweight="bold", color=tc)
        if body:
            ax.text(x + w / 2, y + (h - 0.28) / 2, body, ha="center", va="center", fontsize=bsz, color="#222222", linespacing=1.2)

    # Top layer: 8 Heterogeneous User-Space Loops (3 columns x 2 rows)
    us_outer = mpatches.FancyBboxPatch(
        (0.15, 3.25), 11.7, 2.08, boxstyle="round,pad=0.05,rounding_size=0.12",
        facecolor="#F7F9FC", edgecolor="#0072B2", linewidth=1.3, linestyle="--",
    )
    ax.add_patch(us_outer)
    ax.text(6.0, 5.26, "User-Space Cognitive & Control Loops (8 Policies, 14-46 LoC Each; Zero Sandbox/Git Code)",
            ha="center", va="top", fontsize=7.8, fontweight="bold", color="#004C7A")

    # 3 columns (width 3.55 each, gap 0.30)
    box(0.35, 4.28, 3.55, 0.72, "ReAct (14) | Plan-Exec (29)", "Monolithic RW | RO Plan -> RW Exec", "#FFFFFF", "#0072B2", tsz=6.4, bsz=5.7)
    box(0.35, 3.40, 3.55, 0.72, "Cross-Family ReAct (Sonnet 5.5)", "Zero kernel edits; same 14-LoC loop", "#FDF2FA", "#CC79A7", tsz=6.4, bsz=5.7)

    box(4.22, 4.28, 3.56, 0.72, "Vol. RB (22) | Naive Cog-RB (34)", "LLM choice | Unconditional revert + $\\mathcal{M}^-$", "#FFFFFF", "#E69F00", tsz=6.3, bsz=5.6)
    box(4.22, 3.40, 3.56, 0.72, "Guarded Cog-RB (41 LoC)", "Error-typed + budget-gated revert + $\\mathcal{M}^-$", "#FFF2EB", "#D55E00", tsz=6.4, bsz=5.7)

    box(8.10, 4.28, 3.55, 0.72, "Raw-HO (35) | Epist-HO (46)", "Full ledger | 4-field packet + view reset", "#FFFFFF", "#66AA55", tsz=6.3, bsz=5.6)
    box(8.10, 3.40, 3.55, 0.72, "Hybrid-Handoff (46 LoC)", "Strip Stage A thoughts; keep code/test obs", "#E8F7F1", "#009E73", tsz=6.4, bsz=5.7)

    # Middle bar: Capability-Scoped Syscall + Cognitive ABI
    abi = mpatches.FancyBboxPatch(
        (0.15, 2.48), 11.7, 0.50, boxstyle="round,pad=0.04,rounding_size=0.08",
        facecolor="#FFF4E5", edgecolor="#D55E00", linewidth=1.3,
    )
    ax.add_patch(abi)
    ax.text(6.0, 2.73, "Capability-Scoped Syscall & Cognitive ABI:   search  |  read_file  |  edit_file  |  run_cmd  |  checkpoint / rollback  |  $\\mathcal{M}^-$ & Sliced Projection",
            ha="center", va="center", fontsize=6.2, fontweight="bold", color="#8A3B00")

    for cx in (2.12, 6.00, 9.88):
        ax.annotate("", xy=(cx, 3.01), xytext=(cx, 3.23), arrowprops=dict(arrowstyle="<->", color="#333333", lw=1.1))

    # Bottom layer: Shared HarnessKernel (365 LoC)
    k_outer = mpatches.FancyBboxPatch(
        (0.15, 0.16), 11.7, 2.04, boxstyle="round,pad=0.05,rounding_size=0.12",
        facecolor="#F4FBF8", edgecolor="#009E73", linewidth=1.4,
    )
    ax.add_patch(k_outer)
    ax.text(6.0, 2.12, f"Shared HarnessKernel ({k_loc} LoC, Loop-Agnostic & Model-Agnostic Microkernel)",
            ha="center", va="top", fontsize=7.9, fontweight="bold", color="#006B4E")

    box(0.35, 0.34, 2.66, 1.48, "Transactional Workspace", "Detached git worktree\nAtomic git write-tree cp\nByte-exact rollback\nPath-jail enforcement", "#FFFFFF", "#009E73", tsz=6.7, bsz=6.0)
    box(3.23, 0.34, 2.66, 1.48, "Ledger & Negative Mem.", "Append-only JSONL trace\nCross-loop artifacts\nNegative Memory ($\\mathcal{M}^-$)\nEpistemic view start_idx", "#FFFFFF", "#009E73", tsz=6.7, bsz=6.0)
    box(6.11, 0.34, 2.66, 1.48, "Context & Budget Guard", "Fixed-ObsMask(k=3)\nStructured 1-line stubs\nHard step-budget cap\nnum_turns=1 verifier", "#FFFFFF", "#009E73", tsz=6.7, bsz=6.0)
    box(8.99, 0.34, 2.66, 1.48, "Policy Bridge & Grader", "Multi-family LLM bridge\n(Gemini 4 / Claude 5.5)\nHeld-out SWE-bench\ntest_patch grader", "#FFFFFF", "#009E73", tsz=6.7, bsz=6.0)

    for cx in (1.68, 4.56, 7.44, 10.32):
        ax.annotate("", xy=(cx, 2.22), xytext=(cx, 2.46), arrowprops=dict(arrowstyle="<->", color="#006B4E", lw=1.05))

    fig.tight_layout()
    fig.savefig(fig_dir / "fig_kernel_arch.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_all(runs: list[dict], bench: dict, fig_dir: Path) -> None:
    setup_pub_style()
    fig_dir.mkdir(parents=True, exist_ok=True)
    draw_kernel_architecture(fig_dir, bench)

    # --- Figure 2: Syscall Microbenchmark & 6-Loop LoC Code Reuse ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.75))
    mb = bench["microbenchmark_django_30iters"]
    ops = ["read_file", "search", "rollback", "edit_file", "checkpoint"]
    p50s = [mb[o]["p50_ms"] for o in ops]
    p95s = [mb[o]["p95_ms"] for o in ops]
    y = np.arange(len(ops))
    h = 0.36
    ax1.barh(y - h / 2, p50s, height=h, color="#0072B2", label="p50 (ms)")
    ax1.barh(y + h / 2, p95s, height=h, color="#56B4E9", label="p95 (ms)")
    for yi, v95 in zip(y, p95s):
        ax1.text(v95 + 12, yi + h / 2, f"{v95:.1f} ms", va="center", fontsize=6.9, color="#222222")
    ax1.set_yticks(y)
    ax1.set_yticklabels(ops, fontsize=8.0)
    ax1.set_xlim(0, 680)
    ax1.set_xlabel("Latency on ~6,000-file Django Repo (ms) $\\downarrow$")
    ax1.set_title("(a) Kernel Syscall Latency (30 Iters)")
    ax1.legend(frameon=False, loc="lower right")
    ax1.grid(True, axis="x", linestyle=":", alpha=0.45)

    loc = bench["architecture_loc"]
    n_l = loc["num_loops"]
    cats = [f"Standalone\n({n_l} Harnesses)", f"Shared Kernel\n({n_l} Loops)"]
    k_vals = [n_l * loc["kernel_loc"], loc["kernel_loc"]]
    l_vals = [sum(loc["per_loop_loc"].values()), loc["loops_file_total_loc"]]
    x2 = np.arange(len(cats))
    ax2.bar(x2, k_vals, width=0.48, color="#009E73", label="Kernel / Sandbox / Grader")
    ax2.bar(x2, l_vals, bottom=k_vals, width=0.48, color="#E69F00", label="User-Space Loop Policies")
    ax2.text(0, k_vals[0] + l_vals[0] + 55, f"{loc['standalone_harnesses_loc']} LoC", ha="center", fontsize=8.0, fontweight="bold")
    ax2.text(1, k_vals[1] + l_vals[1] + 55, f"{loc['shared_factory_total_loc']} LoC\n(-{loc['loc_reduction_pct']:.1f}%)", ha="center", fontsize=8.0, fontweight="bold", color="#006B4E")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats)
    ax2.set_ylim(0, max(k_vals[0] + l_vals[0], 2800) * 1.24)
    ax2.set_ylabel("Lines of Code (LoC) $\\downarrow$")
    ax2.set_title(f"(b) Software Factory Code Reuse ({n_l} Loops)")
    ax2.legend(frameon=False, loc="upper right", fontsize=7.0)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.45)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig_kernel_overhead.pdf", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 3: Pass@1 Across All 7 Mounted Configs + Wall-Clock Breakdown ---
    by_cfg: dict[str, list[dict]] = defaultdict(list)
    for r in runs:
        by_cfg[cfg_name(r)].append(r)
    present = [c for c in ORDER if by_cfg[c]]
    if not present:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.15))
    xp = np.arange(len(present))
    stats = [summarize(by_cfg[c]) for c in present]
    p_vals = [s["pass_pct"] for s in stats]
    yerr_lo = [s["pass_pct"] - s["pass_ci"][0] for s in stats]
    yerr_hi = [s["pass_ci"][1] - s["pass_pct"] for s in stats]
    bars = ax1.bar(xp, p_vals, width=0.64, color=[COLORS[c] for c in present], yerr=[yerr_lo, yerr_hi], capsize=2.2, error_kw={"elinewidth": 0.9})
    for b, s in zip(bars, stats):
        ax1.text(b.get_x() + b.get_width() / 2, s["pass_ci"][1] + 2.3, f"{s['pass_pct']:.0f}%\n({s['resolved']}/{s['n']})", ha="center", va="bottom", fontsize=5.8)
    ax1.set_xticks(xp)
    ax1.set_xticklabels([SHORT_LABELS[c] for c in present], fontsize=6.3)
    ax1.set_ylim(0, 120)
    ax1.set_ylabel("SWE-bench Verified Pass@1 (%) $\\uparrow$")
    ax1.set_title(f"(a) {len(present)} Mounted Configs on 1 Kernel ($n=15$)")
    ax1.grid(True, axis="y", linestyle=":", alpha=0.45)

    llm_v = [s["llm_s"] for s in stats]
    tst_v = [s["test_cmd_s"] for s in stats]
    pk_v = [s["pure_kernel_s"] for s in stats]
    ax2.bar(xp, llm_v, width=0.64, color="#0072B2", label="LLM Inference")
    ax2.bar(xp, tst_v, bottom=llm_v, width=0.64, color="#E69F00", label="Repo Tests (run_cmd)")
    ax2.bar(xp, pk_v, bottom=np.array(llm_v) + np.array(tst_v), width=0.64, color="#D55E00", label="Pure Kernel Syscalls")
    for x_i, s in zip(xp, stats):
        ax2.text(x_i, s["total_wall_s"] + 1.3, f"{s['total_wall_s']:.0f}s\n({s['pure_kernel_pct']:.1f}%)", ha="center", va="bottom", fontsize=5.7)
    ax2.set_xticks(xp)
    ax2.set_xticklabels([SHORT_LABELS[c] for c in present], fontsize=6.3)
    ax2.set_ylim(0, max(s["total_wall_s"] for s in stats) * 1.40)
    ax2.set_ylabel("Mean Wall-Clock Time / Task (s) $\\downarrow$")
    ax2.set_title("(b) Latency Breakdown & Pure Kernel Share")
    ax2.legend(frameon=False, loc="upper center", ncol=2, fontsize=6.5)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.45)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig_loops_latency.pdf", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 4: AI Brain Diagnostics (Matched n=14 Handoff Close-the-Loop + n=15 Sunk-Cost Control) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.2))
    h_cfgs = [c for c in ["react_sonnet", "factory_handoff", "epistemic_handoff", "hybrid_handoff"] if by_cfg[c]]
    h_lbls = {"react_sonnet": "Mono.\nSonnet", "factory_handoff": "Raw-HO\n(h=0)", "epistemic_handoff": "Epist-HO\n(Reset)", "hybrid_handoff": "Hybrid-HO\n(Fix)"}
    if len(h_cfgs) >= 2:
        common_h = sorted(set.intersection(*(set(r["task_id"] for r in by_cfg[c]) for c in h_cfgs)))
        xh = np.arange(len(h_cfgs))
        h_stats = [summarize([r for r in by_cfg[c] if r["task_id"] in common_h]) for c in h_cfgs]
        h_steps = [s["hydrogen_steps_avg"] for s in h_stats]
        s_steps = [s["sonnet_steps_avg"] for s in h_stats]
        ax1.bar(xh, h_steps, width=0.52, color="#56B4E9", label="Hydrogen Steps (Stage A)")
        ax1.bar(xh, s_steps, bottom=h_steps, width=0.52, color="#CC79A7", label="Sonnet 5.5 Steps (Frontier)")
        for xi, s in zip(xh, h_stats):
            top = s["hydrogen_steps_avg"] + s["sonnet_steps_avg"]
            ax1.text(xi, top + 0.32, f"{s['pass_pct']:.0f}%\n{s['sonnet_steps_avg']:.1f}S | {s['sonnet_payload_tok_avg']/1000:.1f}k\n({s['parse_errors']} err)", ha="center", va="bottom", fontsize=5.8)
        ax1.set_xticks(xh)
        ax1.set_xlim(-0.62, len(h_cfgs) - 0.38)
        ax1.set_xticklabels([h_lbls[c] for c in h_cfgs], fontsize=7.0)
        ax1.set_ylim(0, max(a + b for a, b in zip(h_steps, s_steps)) * 1.58)
        ax1.set_ylabel("Mean Policy Steps / Task")
        ax1.set_title(f"(a) Handoff Evolution (Matched $n={len(common_h)}$)")
        ax1.legend(frameon=False, loc="upper left", fontsize=6.4)
        ax1.grid(True, axis="y", linestyle=":", alpha=0.45)

    rb_cfgs = [c for c in ["react_hydrogen", "rollback_hydrogen", "cognitive_rollback", "guarded_cognitive_rollback"] if by_cfg[c]]
    rb_lbls = {"react_hydrogen": "ReAct\n(No RB)", "rollback_hydrogen": "Vol.\nRB", "cognitive_rollback": "Naive\nCog-RB", "guarded_cognitive_rollback": "Guarded\nCog-RB"}
    if len(rb_cfgs) >= 2:
        xr = np.arange(len(rb_cfgs))
        r_stats = [summarize(by_cfg[c]) for c in rb_cfgs]
        fails = [s["sunk_cost"]["post_edit_test_fails"] for s in r_stats]
        rbs = [s["rollbacks_total"] for s in r_stats]
        w = 0.36
        b1 = ax2.bar(xr - w / 2, fails, width=w, color="#E69F00", label="Post-Edit Test Fails")
        b2 = ax2.bar(xr + w / 2, rbs, width=w, color="#009E73", label="Rollbacks Executed")
        for b, v in zip(b1, fails):
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.35, f"{v}", ha="center", va="bottom", fontsize=7.0)
        for b, v in zip(b2, rbs):
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.35, f"{v}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#006B4E")
        for xi, s in zip(xr, r_stats):
            top = max(s["sunk_cost"]["post_edit_test_fails"], s["rollbacks_total"])
            ax2.text(xi, top + 1.55, f"{s['pass_pct']:.0f}%", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#222222")
        ax2.set_xticks(xr)
        ax2.set_xticklabels([rb_lbls[c] for c in rb_cfgs], fontsize=7.0)
        ax2.set_ylim(0, max(max(fails, default=1), max(rbs, default=1)) * 1.42 + 2)
        ax2.set_ylabel("Event Count Across 15 Tasks")
        ax2.set_title("(b) Sunk-Cost Bias vs. Guarded Rollback")
        ax2.legend(frameon=False, loc="upper right", fontsize=6.4)
        ax2.grid(True, axis="y", linestyle=":", alpha=0.45)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig_cognitive_brain.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=RESULTS_DIR / "factory_runs.jsonl")
    ap.add_argument("--bench", type=Path, default=RESULTS_DIR / "kernel_bench.json")
    ap.add_argument("--out", type=Path, default=RESULTS_DIR / "summary_p2.json")
    ap.add_argument("--plots", action="store_true")
    args = ap.parse_args()

    runs = load_runs(args.runs)
    bench = json.loads(args.bench.read_text(encoding="utf-8"))
    by_cfg: dict[str, list[dict]] = defaultdict(list)
    for r in runs:
        by_cfg[cfg_name(r)].append(r)

    print(f"Loaded {len(runs)} unique runs from {args.runs.name}")
    summary = {"configs": {}, "matched_handoff": {}, "mcnemar": {}, "difficulty": {}, "repo": {}, "bench": bench}
    for c in ORDER:
        if not by_cfg[c]:
            continue
        s = summarize(by_cfg[c])
        summary["configs"][c] = s
        print(
            f"{c:20s} | n={s['n']:2d} | pass={s['pass_pct']:5.1f}% {s['pass_ci']} | "
            f"pay={s['payload_tok']:6.0f}t (S={s['sonnet_payload_tok_avg']:5.0f}t) | llm={s['llm_s']:4.1f}s | "
            f"kern={s['pure_kernel_s']:.2f}s ({s['pure_kernel_pct']:.1f}%) | stp={s['steps']:4.1f} (H={s['hydrogen_steps_avg']:.1f},S={s['sonnet_steps_avg']:.1f}) | "
            f"rb={s['rollbacks_total']}(f={s['forced_rollbacks']}) | pe_fail={s['sunk_cost']['post_edit_test_fails']} | err={s['parse_errors']} | viol={s['violations']}"
        )

    pairs = [
        ("react_hydrogen", "rollback_hydrogen"),
        ("react_hydrogen", "cognitive_rollback"),
        ("react_hydrogen", "guarded_cognitive_rollback"),
        ("cognitive_rollback", "guarded_cognitive_rollback"),
        ("react_sonnet", "factory_handoff"),
        ("react_sonnet", "epistemic_handoff"),
        ("react_sonnet", "hybrid_handoff"),
        ("factory_handoff", "epistemic_handoff"),
        ("factory_handoff", "hybrid_handoff"),
        ("epistemic_handoff", "hybrid_handoff"),
    ]
    print("\n=== PAIRED MCNEMAR ===")
    for a, b in pairs:
        if by_cfg[a] and by_cfg[b]:
            ao, bo, p = mcnemar_exact(by_cfg[a], by_cfg[b])
            summary["mcnemar"][f"{a}_vs_{b}"] = {"a_only": ao, "b_only": bo, "p": round(p, 4)}
            print(f"  {a:20s} vs {b:20s}: a_only={ao}, b_only={bo}, p={p:.4f}")

    for c in ORDER:
        if not by_cfg[c]:
            continue
        summary["difficulty"][c] = {
            d: {
                "n": len([r for r in by_cfg[c] if r["difficulty"] == d]),
                "resolved": sum(1 for r in by_cfg[c] if r["difficulty"] == d and r["resolved"]),
            }
            for d in ["<15 min fix", "15 min - 1 hour", "1-4 hours"]
        }
        summary["repo"][c] = {
            rp: {
                "n": len([r for r in by_cfg[c] if r["repo"] == rp]),
                "resolved": sum(1 for r in by_cfg[c] if r["repo"] == rp and r["resolved"]),
            }
            for rp in ["django/django", "sympy/sympy"]
        }

    # Matched-set handoff summary (exact intersection across Sonnet + 3 handoff variants)
    h_cfgs = [c for c in ["react_sonnet", "factory_handoff", "epistemic_handoff", "hybrid_handoff"] if by_cfg[c]]
    if len(h_cfgs) >= 2:
        common_h = sorted(set.intersection(*(set(r["task_id"] for r in by_cfg[c]) for c in h_cfgs)))
        for c in h_cfgs:
            rs = [r for r in by_cfg[c] if r["task_id"] in common_h]
            s = summarize(rs)
            s_expls = [sum(1 for x in r["turns"] if x["model"].startswith("claude") and x["action"] in ("read_file", "search")) for r in rs]
            s["sonnet_expl_avg"] = round(float(np.mean(s_expls)), 2)
            s["zero_expl_tasks"] = sum(1 for v in s_expls if v == 0)
            s["immediate_edit_tasks"] = sum(
                1 for r in rs if next((x["action"] for x in r["turns"] if x["model"].startswith("claude")), "") == "edit_file"
            )
            summary["matched_handoff"][c] = s

    args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if args.plots:
        plot_all(runs, bench, FIG_DIR)
        print(f"Saved 4 vector figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
