"""Resumable runner for Paper 2: Shared HarnessKernel across 4 heterogeneous loops & 2 model families."""
from __future__ import annotations

import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from kernel import HarnessKernel, P2_ROOT
from loops import (
    run_cognitive_rollback_loop,
    run_epistemic_handoff_loop,
    run_factory_handoff_loop,
    run_guarded_cognitive_rollback_loop,
    run_hybrid_handoff_loop,
    run_plan_exec_loop,
    run_react_loop,
    run_rollback_loop,
)

TASKS_PATH = P2_ROOT / "data" / "tasks_15.json"
OUT_DEFAULT = P2_ROOT / "results" / "factory_runs.jsonl"

CONFIGS = {
    "react_hydrogen": ("react", ["gemini-4-hydrogen-low"]),
    "plan_exec_hydrogen": ("plan_exec", ["gemini-4-hydrogen-low"]),
    "rollback_hydrogen": ("rollback", ["gemini-4-hydrogen-low"]),
    "cognitive_rollback": ("cognitive_rollback", ["gemini-4-hydrogen-low"]),
    "guarded_cognitive_rollback": ("guarded_cognitive_rollback", ["gemini-4-hydrogen-low"]),
    "react_sonnet": ("react", ["claude-sonnet-5-5-low"]),
    "factory_handoff": ("factory_handoff", ["gemini-4-hydrogen-low", "claude-sonnet-5-5-low"]),
    "epistemic_handoff": ("epistemic_handoff", ["gemini-4-hydrogen-low", "claude-sonnet-5-5-low"]),
    "hybrid_handoff": ("hybrid_handoff", ["gemini-4-hydrogen-low", "claude-sonnet-5-5-low"]),
}


def run_key(task_id: str, loop_family: str, models: list[str]) -> tuple:
    return (task_id, loop_family, tuple(models))


def load_done(path: Path) -> set[tuple]:
    done: set[tuple] = set()
    if not path.exists():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        done.add(run_key(r["task_id"], r["loop_family"], r["models"]))
    return done


def execute_config(task: dict, cfg_name: str, max_steps: int = 15) -> dict:
    with HarnessKernel(task, max_steps=max_steps, mask_k=3) as k:
        if cfg_name == "react_hydrogen":
            return run_react_loop(k, model="gemini-4-hydrogen-low")
        if cfg_name == "plan_exec_hydrogen":
            return run_plan_exec_loop(k, model="gemini-4-hydrogen-low", plan_budget=5)
        if cfg_name == "rollback_hydrogen":
            return run_rollback_loop(k, model="gemini-4-hydrogen-low")
        if cfg_name == "cognitive_rollback":
            return run_cognitive_rollback_loop(k, model="gemini-4-hydrogen-low", max_forced=2)
        if cfg_name == "guarded_cognitive_rollback":
            return run_guarded_cognitive_rollback_loop(k, model="gemini-4-hydrogen-low", max_forced=2, min_steps_left=4)
        if cfg_name == "react_sonnet":
            return run_react_loop(k, model="claude-sonnet-5-5-low")
        if cfg_name == "factory_handoff":
            return run_factory_handoff_loop(
                k,
                localizer_model="gemini-4-hydrogen-low",
                patcher_model="claude-sonnet-5-5-low",
                loc_budget=5,
            )
        if cfg_name == "epistemic_handoff":
            return run_epistemic_handoff_loop(
                k,
                localizer_model="gemini-4-hydrogen-low",
                patcher_model="claude-sonnet-5-5-low",
                loc_budget=5,
            )
        if cfg_name == "hybrid_handoff":
            return run_hybrid_handoff_loop(
                k,
                localizer_model="gemini-4-hydrogen-low",
                patcher_model="claude-sonnet-5-5-low",
                loc_budget=5,
            )
    raise ValueError(f"Unknown config: {cfg_name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=Path, default=TASKS_PATH)
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS.keys()))
    ap.add_argument("--task-ids", nargs="*", default=None)
    ap.add_argument("--max-steps", type=int, default=15)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()

    tasks = json.loads(args.tasks.read_text(encoding="utf-8"))
    if args.task_ids:
        wanted = set(args.task_ids)
        tasks = [t for t in tasks if t["instance_id"] in wanted]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(args.out)

    jobs = []
    for cfg in args.configs:
        lf, models = CONFIGS[cfg]
        for t in tasks:
            if run_key(t["instance_id"], lf, models) not in done:
                jobs.append((t, cfg))

    print(f"Queued {len(jobs)} jobs (already done: {len(done)}) -> {args.out}", flush=True)
    if not jobs:
        return

    lock = threading.Lock()
    done_cnt = 0
    t0 = time.monotonic()

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = {ex.submit(execute_config, t, cfg, args.max_steps): (t, cfg) for t, cfg in jobs}
        for fut in as_completed(futs):
            t, cfg = futs[fut]
            try:
                rec = fut.result()
            except Exception as exc:
                print(f"[ERROR] {t['instance_id']} | {cfg}: {exc}", flush=True)
                continue
            with lock:
                with args.out.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                done_cnt += 1
                el = time.monotonic() - t0
                print(
                    f"[{done_cnt}/{len(jobs)} | {el:.0f}s] {rec['task_id']} | {cfg:19s} | "
                    f"res={rec['resolved']} | stp={rec['num_steps']:2d} | pay={rec['est_payload_tokens']:6.0f}t | "
                    f"llm={rec['total_llm_s']:5.1f}s | sys={rec['total_syscall_ms']:5.0f}ms ({rec['kernel_overhead_pct']:.2f}%) | "
                    f"rb={rec['rollbacks_executed']} | den={rec['capability_denials']} | viol={rec['protocol_violations']}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
