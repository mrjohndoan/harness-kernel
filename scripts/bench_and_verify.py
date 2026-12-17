"""Deterministic Kernel contract tests, LoC reuse audit, and syscall microbenchmarks."""
from __future__ import annotations

import ast
import json
import statistics
from pathlib import Path

from kernel import HarnessKernel, P2_ROOT

TASKS_15 = P2_ROOT / "data" / "tasks_15.json"
OUT_BENCH = P2_ROOT / "results" / "kernel_bench.json"


def count_code_lines(path: Path) -> int:
    """Count non-blank, non-comment source lines."""
    n = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s and not s.startswith("#"):
            n += 1
    return n


def measure_loop_locs(loops_path: Path) -> dict[str, int]:
    src = loops_path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    lines = src.splitlines()
    out = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name.startswith("run_"):
            chunk = lines[node.lineno - 1 : node.end_lineno]
            out[node.name] = sum(1 for ln in chunk if ln.strip() and not ln.strip().startswith("#"))
    return out


def run_contract_tests(task: dict) -> dict:
    """Verify all 5 Kernel safety & transactional invariants deterministically."""
    checks = {}
    with HarnessKernel(task, max_steps=15) as k:
        # 1. Path traversal blocked on read_file & edit_file
        obs_r, _, ok_r, _, _, _ = k.syscall({"action": "read_file", "path": "../../etc/passwd"})
        obs_e, _, ok_e, _, _, _ = k.syscall({"action": "edit_file", "path": "/etc/passwd", "old_text": "a", "new_text": "b"})
        checks["path_jail_enforced"] = (not ok_r) and ("PERMISSION_DENIED" in obs_r) and (not ok_e) and (k.path_escape_denials == 2)

        # 2. Read-only capability blocks edit_file and rollback
        k.set_capability("read_only")
        obs_ro, _, ok_ro, _, _, _ = k.syscall({"action": "edit_file", "path": "django/__init__.py", "old_text": "from", "new_text": "x"})
        obs_rb, _, ok_rb, _, _, _ = k.syscall({"action": "rollback", "checkpoint_id": "cp_0"})
        checks["read_only_enforced"] = (not ok_ro) and ("PERMISSION_DENIED" in obs_ro) and (not ok_rb) and (k.capability_denials == 2)

        # 3. Atomic checkpoint + edit + byte-exact rollback (including untracked files)
        k.set_capability("read_write")
        target = k.wt_dir / "django" / "__init__.py"
        orig_bytes = target.read_bytes()
        obs_ed, _, ok_ed, _, _, cp_pre = k.syscall({"action": "edit_file", "path": "django/__init__.py", "old_text": "VERSION =", "new_text": "VERSION = # mutated\n#"})
        (k.wt_dir / "temp_untracked_junk.txt").write_text("junk", encoding="utf-8")
        assert ok_ed and cp_pre is not None and target.read_bytes() != orig_bytes
        obs_back, _, ok_back, _, _, _ = k.syscall({"action": "rollback", "checkpoint_id": cp_pre})
        checks["atomic_rollback_exact"] = (
            ok_back
            and target.read_bytes() == orig_bytes
            and not (k.wt_dir / "temp_untracked_junk.txt").exists()
            and k.current_diff() == ""
        )

        # 4. Shared artifact handoff across loops
        k.put_artifact("handoff", "file=django/db/models/manager.py:80-110")
        checks["artifact_handoff"] = k.artifacts.get("handoff") == "file=django/db/models/manager.py:80-110"

        # 5. Capability switch preserves ledger continuity
        k.set_capability("read_only")
        checks["capability_switch_clean"] = k.capability == "read_only" and k.rollbacks_executed == 1

        # 6. Negative memory M- persists dead-end hypotheses across forced rollback
        k.record_dead_end("cp_0", "- old\n+ bad", "AssertionError: expected 1 got 2")
        neg_txt = k.format_negative_memory()
        checks["negative_memory_persists"] = ("AssertionError" in neg_txt) and ("Attempt #1" in neg_txt)

        # 7. Epistemic view reset isolates Stage B working memory from Stage A raw thoughts
        from kernel import LedgerEntry
        from loops import _is_semantic_test_failure
        k.ledger.append(LedgerEntry(1, "stage_a", "m1", "read_only", "RAW_STAGE_A_THOUGHT", "search", {}, "NOISY_GREP", "q", True, "search(q)", 1.0))
        k.ledger.append(LedgerEntry(2, "stage_a", "m1", "read_only", "RAW_STAGE_A_THOUGHT_2", "read_file", {}, "VERBATIM_CODE_SNIPPET", "f.py", True, "read_file(f.py)", 1.0))
        view_full = k.project_history(start_idx=0)
        view_clean = k.project_history(start_idx=2)
        checks["epistemic_view_reset"] = ("RAW_STAGE_A_THOUGHT" in view_full) and ("RAW_STAGE_A_THOUGHT" not in view_clean)

        # 8. Hybrid thought-stripping keeps verbatim Stage A code/test evidence while dropping thoughts & grep noise
        view_hyb = k.project_history(start_idx=0, strip_thoughts_before=2)
        checks["hybrid_thought_strip_keeps_evidence"] = (
            ("RAW_STAGE_A_THOUGHT" not in view_hyb)
            and ("NOISY_GREP" not in view_hyb)
            and ("VERBATIM_CODE_SNIPPET" in view_hyb)
        )

        # 9. Error-typed failure guard ignores empty/CLI slips and triggers on real test failures
        e_blank = LedgerEntry(3, "g", "m1", "read_write", "", "run_cmd", {}, "ERROR: empty command.", "", False, "err", 0.0)
        e_127 = LedgerEntry(4, "g", "m1", "read_write", "", "run_cmd", {}, "exit_code=127\nfoo: command not found", "foo", False, "err", 1.0)
        e_fail = LedgerEntry(5, "g", "m1", "read_write", "", "run_cmd", {}, "exit_code=1\nFAILED test_x", "pytest", False, "err", 10.0)
        checks["error_typed_rollback_guard"] = (
            (not _is_semantic_test_failure(e_blank))
            and (not _is_semantic_test_failure(e_127))
            and _is_semantic_test_failure(e_fail)
        )

    assert all(checks.values()), f"Contract test failed: {checks}"
    return checks


def run_syscall_microbenchmark(task: dict, n_iters: int = 30) -> dict:
    """Measure p50/p95/mean latency (ms) of Kernel syscalls on a real 3,000+ file Django repo."""
    timings: dict[str, list[float]] = {k: [] for k in ("search", "read_file", "checkpoint", "edit_file", "rollback")}
    with HarnessKernel(task, max_steps=100) as k:
        k.set_capability("read_write")
        for i in range(n_iters):
            _, _, ok1, _, ms_s, _ = k.syscall({"action": "search", "query": "def get_prefetch_queryset", "path": "django/db/models"})
            assert ok1
            timings["search"].append(ms_s)

            _, _, ok2, _, ms_r, _ = k.syscall({"action": "read_file", "path": "django/db/models/query.py", "start_line": 1, "end_line": 180})
            assert ok2
            timings["read_file"].append(ms_r)

            cp_id, ms_cp = k.checkpoint(f"bench_{i}")
            timings["checkpoint"].append(ms_cp)

            _, _, ok3, _, ms_e, cp_pre = k.syscall({
                "action": "edit_file",
                "path": "django/__init__.py",
                "old_text": "VERSION =",
                "new_text": f"# bench {i}\nVERSION =",
            })
            assert ok3 and cp_pre is not None
            timings["edit_file"].append(ms_e)

            _, _, ok4, _, ms_rb, _ = k.syscall({"action": "rollback", "checkpoint_id": cp_pre})
            assert ok4
            timings["rollback"].append(ms_rb)

    stats = {}
    for name, vals in timings.items():
        s = sorted(vals)
        p95 = s[min(len(s) - 1, int(0.95 * len(s)))]
        stats[name] = {
            "n": len(vals),
            "mean_ms": round(statistics.mean(vals), 2),
            "p50_ms": round(statistics.median(vals), 2),
            "p95_ms": round(p95, 2),
        }
    return stats


def main() -> None:
    tasks = json.loads(TASKS_15.read_text(encoding="utf-8"))
    django_task = next(t for t in tasks if t["repo"] == "django/django")

    contracts = run_contract_tests(django_task)
    micro = run_syscall_microbenchmark(django_task, n_iters=30)

    kernel_loc = count_code_lines(P2_ROOT / "scripts" / "kernel.py")
    loop_locs = measure_loop_locs(P2_ROOT / "scripts" / "loops.py")
    loops_total_loc = count_code_lines(P2_ROOT / "scripts" / "loops.py")
    n_loops = len(loop_locs)
    shared_total = kernel_loc + loops_total_loc
    # Standalone estimate: each independent harness duplicates kernel_loc + its own loop policy
    standalone_est = n_loops * kernel_loc + sum(loop_locs.values())
    loc_reduction_pct = round(100.0 * (1.0 - shared_total / standalone_est), 1)

    report = {
        "contracts": contracts,
        "microbenchmark_django_30iters": micro,
        "architecture_loc": {
            "num_loops": n_loops,
            "kernel_loc": kernel_loc,
            "loops_file_total_loc": loops_total_loc,
            "per_loop_loc": loop_locs,
            "shared_factory_total_loc": shared_total,
            "standalone_harnesses_loc": standalone_est,
            "loc_reduction_pct": loc_reduction_pct,
        },
    }
    OUT_BENCH.parent.mkdir(parents=True, exist_ok=True)
    OUT_BENCH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
