"""Eight heterogeneous user-space harness loops mounted on ONE shared HarnessKernel.

Zero filesystem, subprocess, git, or grading logic lives here; every loop interacts
exclusively through HarnessKernel's typed syscall ABI and shared canonical ledger.
"""
from __future__ import annotations

from kernel import HarnessKernel, LedgerEntry

COMMON_RULES = (
    "You are a policy loop mounted on HarnessKernel. Do NOT invoke built-in/host tools.\n"
    "Return ONLY one valid JSON object matching the allowed actions below. Keep 'thought' <= 2 sentences.\n"
)


def _step(kernel: HarnessKernel, loop_name: str, model: str, prompt: str, allowed_terminal: set[str]) -> tuple[str | None, dict | None]:
    """Execute one user-space policy step via kernel.invoke_policy + kernel.syscall."""
    act, meta = kernel.invoke_policy(prompt, model=model)
    step_no = kernel.steps_used + 1
    if act is None:
        kernel.ledger.append(
            LedgerEntry(step_no, loop_name, model, kernel.capability, "(parse error)", "invalid", {},
                        "ERROR: output was not valid JSON.", "", False, "parse_error", 0.0, **meta)
        )
        return None, None

    thought = str(act.get("thought") or "").strip()[:400]
    action = str(act.get("action") or "").strip()
    if action in allowed_terminal:
        kernel.ledger.append(
            LedgerEntry(step_no, loop_name, model, kernel.capability, thought, action, act,
                        f"TERMINAL({action})", action, True, f"{action}()", 0.0, **meta)
        )
        return action, act

    obs, target, ok, summary, ms, cp_id = kernel.syscall(act)
    kernel.ledger.append(
        LedgerEntry(step_no, loop_name, model, kernel.capability, thought, action, act,
                    obs, target, ok, summary, ms, checkpoint_id=cp_id, **meta)
    )
    return action, act


def _base_header(
    kernel: HarnessKernel,
    loop_name: str,
    actions_doc: str,
    extra: str = "",
    history_start: int = 0,
    strip_thoughts_before: int = 0,
) -> str:
    art_block = ""
    if kernel.artifacts:
        parts = [f"[{k.upper()}]\n{v}" for k, v in kernel.artifacts.items()]
        art_block = "\n=== SHARED KERNEL ARTIFACTS ===\n" + "\n\n".join(parts) + "\n"
    neg_block = kernel.format_negative_memory()
    return (
        f"{COMMON_RULES}{actions_doc}\n"
        f"=== REPO: {kernel.repo} | LOOP: {loop_name} | CAPABILITY: {kernel.capability} | "
        f"STEP {kernel.steps_used + 1}/{kernel.max_steps} ===\n"
        f"=== ISSUE ===\n{kernel.task['problem_statement'].strip()}\n"
        f"{art_block}{neg_block}{extra}\n"
        f"=== SHARED KERNEL LEDGER ===\n{kernel.project_history(start_idx=history_start, strip_thoughts_before=strip_thoughts_before)}\n\n"
        "Respond with ONLY the next JSON action."
    )


def _is_semantic_test_failure(entry: LedgerEntry) -> bool:
    """Return True only when run_cmd actually ran tests and failed on code/assertions (not CLI slips)."""
    if entry.action != "run_cmd" or entry.ok or not entry.target.strip():
        return False
    obs = entry.observation
    if not obs.startswith("exit_code=") or "exit_code=127" in obs[:20] or "exit_code=126" in obs[:20]:
        return False
    low = obs.lower()
    return not ("command not found" in low or "no such file or directory" in low)


# ---------------------------------------------------------------------------
# Loop 1: Monolithic ReAct Loop
# ---------------------------------------------------------------------------
def run_react_loop(kernel: HarnessKernel, model: str) -> dict:
    kernel.set_capability("read_write")
    actions_doc = (
        'Actions: search(query,path?), read_file(path,start_line,end_line), '
        'edit_file(path,old_text,new_text), run_cmd(command), submit().'
    )
    submitted = False
    while kernel.steps_remaining > 0:
        prompt = _base_header(kernel, "react", actions_doc)
        act_name, _ = _step(kernel, "react", model, prompt, {"submit"})
        if act_name == "submit":
            submitted = True
            break
    return kernel.summarize_episode("react", [model], submitted)


# ---------------------------------------------------------------------------
# Loop 2: Plan-Execute-Verify Loop (Read-Only Planner -> Read-Write Executor)
# ---------------------------------------------------------------------------
def run_plan_exec_loop(kernel: HarnessKernel, model: str, plan_budget: int = 5) -> dict:
    # Phase 1: Kernel-enforced read-only localization & planning
    kernel.set_capability("read_only")
    plan_doc = (
        'PHASE 1 (READ-ONLY PLANNER): Inspect code and call finish_plan with a concise edit plan.\n'
        'Actions: search(query,path?), read_file(path,start_line,end_line), run_cmd(command), '
        'finish_plan(plan="target files, root cause, exact change, test command").'
    )
    for _ in range(min(plan_budget, kernel.steps_remaining)):
        prompt = _base_header(kernel, "planner", plan_doc)
        act_name, act = _step(kernel, "planner", model, prompt, {"finish_plan"})
        if act_name == "finish_plan" and act is not None:
            kernel.put_artifact("plan", str(act.get("plan") or act.get("thought") or ""))
            break
    if "plan" not in kernel.artifacts:
        kernel.put_artifact("plan", "Planner reached step cap; proceed from ledger findings above.")

    # Phase 2: Read-write executor mounted on the exact same Kernel + Ledger
    kernel.set_capability("read_write")
    exec_doc = (
        'PHASE 2 (EXECUTOR-VERIFIER): Follow [PLAN] above, apply minimal edits, verify tests, then submit.\n'
        'Actions: search(query,path?), read_file(path,start_line,end_line), '
        'edit_file(path,old_text,new_text), run_cmd(command), submit().'
    )
    submitted = False
    while kernel.steps_remaining > 0:
        prompt = _base_header(kernel, "executor", exec_doc)
        act_name, _ = _step(kernel, "executor", model, prompt, {"submit"})
        if act_name == "submit":
            submitted = True
            break
    return kernel.summarize_episode("plan_exec", [model], submitted)


# ---------------------------------------------------------------------------
# Loop 3: Transactional Checkpoint-Rollback Loop
# ---------------------------------------------------------------------------
def run_rollback_loop(kernel: HarnessKernel, model: str) -> dict:
    kernel.set_capability("read_write")
    actions_doc = (
        'TRANSACTIONAL LOOP: Every edit_file creates an automatic pre-edit checkpoint.\n'
        'If a test fails after an edit, you may refine in-place OR call rollback(checkpoint_id) '
        'to cleanly restore the repository before trying another fix.\n'
        'Actions: search(query,path?), read_file(path,start_line,end_line), '
        'edit_file(path,old_text,new_text), run_cmd(command), rollback(checkpoint_id), submit().'
    )
    submitted = False
    while kernel.steps_remaining > 0:
        cp_list = ", ".join(f"{k}({v['label']})" for k, v in kernel.checkpoints.items())
        hint = f"\n=== AVAILABLE KERNEL CHECKPOINTS: {cp_list} ===\n"
        if kernel.ledger and kernel.ledger[-1].action == "run_cmd" and not kernel.ledger[-1].ok and len(kernel.checkpoints) > 1:
            last_cp = list(kernel.checkpoints.keys())[-1]
            hint += f"NOTE: Last command failed. Consider rollback(checkpoint_id='{last_cp}') if your edit broke tests.\n"
        prompt = _base_header(kernel, "rollback", actions_doc, extra=hint)
        act_name, _ = _step(kernel, "rollback", model, prompt, {"submit"})
        if act_name == "submit":
            submitted = True
            break
    return kernel.summarize_episode("rollback", [model], submitted)


# ---------------------------------------------------------------------------
# Loop 4: Multi-Loop, Multi-Model Software Factory Handoff
# ---------------------------------------------------------------------------
def run_factory_handoff_loop(
    kernel: HarnessKernel,
    localizer_model: str = "gemini-4-hydrogen-low",
    patcher_model: str = "claude-sonnet-5-5-low",
    loc_budget: int = 5,
) -> dict:
    # Stage A: Fast lightweight Localizer Loop (read_only) writes structured handoff into Kernel Ledger
    kernel.set_capability("read_only")
    loc_doc = (
        'FACTORY STAGE A (LOCALIZER, READ-ONLY): Locate exact files, line numbers, root cause, and test command.\n'
        'Then call handoff(summary="files, lines, root cause, suggested fix, test command") for Stage B.\n'
        'Actions: search(query,path?), read_file(path,start_line,end_line), run_cmd(command), handoff(summary).'
    )
    for _ in range(min(loc_budget, kernel.steps_remaining)):
        prompt = _base_header(kernel, "factory_localizer", loc_doc)
        act_name, act = _step(kernel, "factory_localizer", localizer_model, prompt, {"handoff"})
        if act_name == "handoff" and act is not None:
            kernel.put_artifact("handoff", str(act.get("summary") or act.get("thought") or ""))
            break
    if "handoff" not in kernel.artifacts:
        kernel.put_artifact("handoff", "Localizer reached step cap; inspect shared ledger above.")

    # Stage B: Frontier Patcher Loop mounts the EXACT SAME Kernel & Ledger (zero re-discovery)
    kernel.set_capability("read_write")
    patch_doc = (
        'FACTORY STAGE B (PATCHER-VERIFIER): Stage A localized the issue in [HANDOFF] and the shared ledger.\n'
        'Verify exact lines if needed, apply a clean minimal edit, run tests, and submit.\n'
        'Actions: search(query,path?), read_file(path,start_line,end_line), '
        'edit_file(path,old_text,new_text), run_cmd(command), rollback(checkpoint_id), submit().'
    )
    submitted = False
    while kernel.steps_remaining > 0:
        prompt = _base_header(kernel, "factory_patcher", patch_doc)
        act_name, _ = _step(kernel, "factory_patcher", patcher_model, prompt, {"submit"})
        if act_name == "submit":
            submitted = True
            break
    return kernel.summarize_episode("factory_handoff", [localizer_model, patcher_model], submitted)


# ---------------------------------------------------------------------------
# Loop 5: Cognitive-Rollback (Kernel-Forced Atomic Rollback + Negative Memory M-)
# ---------------------------------------------------------------------------
def run_cognitive_rollback_loop(kernel: HarnessKernel, model: str, max_forced: int = 2) -> dict:
    """External executive control: counters LLM Sunk-Cost Edit Bias by auto-reverting failed edits."""
    kernel.set_capability("read_write")
    actions_doc = (
        'COGNITIVE-ROLLBACK LOOP: If a test command fails immediately after an edit, the kernel '
        'automatically reverts the broken edit and records the failed diff + error in Negative Memory (M-) '
        'so you start from a clean tree with a fresh hypothesis.\n'
        'Actions: search(query,path?), read_file(path,start_line,end_line), '
        'edit_file(path,old_text,new_text), run_cmd(command), submit().'
    )
    submitted = False
    dirty_cp: str | None = None
    while kernel.steps_remaining > 0:
        prompt = _base_header(kernel, "cognitive_rollback", actions_doc)
        act_name, _ = _step(kernel, "cognitive_rollback", model, prompt, {"submit"})
        if act_name == "submit":
            submitted = True
            break
        last = kernel.ledger[-1]
        if last.action == "edit_file" and last.ok and last.checkpoint_id:
            if dirty_cp is None:
                dirty_cp = last.checkpoint_id
        elif last.action == "run_cmd" and last.ok:
            dirty_cp = None  # Tests passed -> commit hypothesis as clean baseline
        elif last.action == "run_cmd" and not last.ok and dirty_cp is not None and kernel.forced_rollbacks < max_forced:
            failed_diff = kernel.current_diff()
            ok_rb, rb_msg, rb_ms = kernel.rollback(dirty_cp)
            if ok_rb:
                kernel.forced_rollbacks += 1
                kernel.record_dead_end(dirty_cp, failed_diff, last.summary_line)
                last.syscall_ms += rb_ms
                last.observation += f"\n[KERNEL EXECUTIVE INTERVENTION: {rb_msg} Recorded in Negative Memory M-.]"
                dirty_cp = None
    return kernel.summarize_episode("cognitive_rollback", [model], submitted)


# ---------------------------------------------------------------------------
# Loop 6: Clean-State Epistemic Handoff (Zero Raw-Thought Leakage Across Model Families)
# ---------------------------------------------------------------------------
def run_epistemic_handoff_loop(
    kernel: HarnessKernel,
    localizer_model: str = "gemini-4-hydrogen-low",
    patcher_model: str = "claude-sonnet-5-5-low",
    loc_budget: int = 5,
) -> dict:
    """Distills Stage A exploration into a 4-field Epistemic Packet and resets raw thoughts for Stage B."""
    kernel.set_capability("read_only")
    loc_doc = (
        'STAGE A (EPISTEMIC LOCALIZER, READ-ONLY): Inspect code and emit a structured 4-field handoff.\n'
        'Actions: search(query,path?), read_file(path,start_line,end_line), run_cmd(command), '
        'handoff(target_files="paths & line numbers", root_cause="1-2 sentences", '
        'test_cmd="exact test command", candidate_fix="concrete edit plan").'
    )
    for _ in range(min(loc_budget, kernel.steps_remaining)):
        prompt = _base_header(kernel, "epistemic_localizer", loc_doc)
        act_name, act = _step(kernel, "epistemic_localizer", localizer_model, prompt, {"handoff"})
        if act_name == "handoff" and act is not None:
            pkt = (
                f"target_files: {act.get('target_files') or act.get('path') or '(see below)'}\n"
                f"root_cause: {act.get('root_cause') or act.get('thought') or ''}\n"
                f"test_cmd: {act.get('test_cmd') or act.get('command') or ''}\n"
                f"candidate_fix: {act.get('candidate_fix') or act.get('summary') or ''}"
            )
            kernel.put_artifact("epistemic_packet", pkt)
            break
    if "epistemic_packet" not in kernel.artifacts:
        # Deterministic fallback distillation from Stage A metadata only (zero raw thoughts)
        stubs = "\n".join(f"- {e.summary_line}" for e in kernel.ledger)
        kernel.put_artifact("epistemic_packet", f"target_files_and_observations:\n{stubs}")

    # Stage B mounts the SAME Kernel with a CLEAN cognitive view (history_start = len(ledger))
    handoff_idx = len(kernel.ledger)
    kernel.set_capability("read_write")
    patch_doc = (
        'STAGE B (CLEAN-STATE PATCHER): Use [EPISTEMIC_PACKET] above. Stage A raw thoughts were cleared '
        'to prevent cross-model noise. Read exact target lines once, apply a clean minimal edit, run tests, and submit.\n'
        'Return ONLY a single raw JSON object (no markdown prose).\n'
        'Actions: search(query,path?), read_file(path,start_line,end_line), '
        'edit_file(path,old_text,new_text), run_cmd(command), submit().'
    )
    submitted = False
    while kernel.steps_remaining > 0:
        prompt = _base_header(kernel, "epistemic_patcher", patch_doc, history_start=handoff_idx)
        act_name, _ = _step(kernel, "epistemic_patcher", patcher_model, prompt, {"submit"})
        if act_name == "submit":
            submitted = True
            break
    return kernel.summarize_episode("epistemic_handoff", [localizer_model, patcher_model], submitted)


# ---------------------------------------------------------------------------
# Loop 7: Guarded Cognitive-Rollback (Error-Typed + Budget-Gated M- Control)
# ---------------------------------------------------------------------------
def run_guarded_cognitive_rollback_loop(
    kernel: HarnessKernel, model: str, max_forced: int = 2, min_steps_left: int = 4
) -> dict:
    """Closes the Reset Tax: only auto-reverts on semantic test failures with >= min_steps_left remaining."""
    kernel.set_capability("read_write")
    actions_doc = (
        'GUARDED COGNITIVE-ROLLBACK LOOP: On a real test failure after an edit (when >=4 steps remain), '
        'the kernel reverts the broken diff and logs it in Negative Memory (M-); CLI typos are never reverted.\n'
        'If reverted, always apply a revised edit and test before calling submit().\n'
        'Actions: search(query,path?), read_file(path,start_line,end_line), '
        'edit_file(path,old_text,new_text), run_cmd(command), submit().'
    )
    submitted = False
    dirty_cp: str | None = None
    while kernel.steps_remaining > 0:
        prompt = _base_header(kernel, "guarded_cog_rb", actions_doc)
        act_name, _ = _step(kernel, "guarded_cog_rb", model, prompt, {"submit"})
        if act_name == "submit":
            submitted = True
            break
        last = kernel.ledger[-1]
        if last.action == "edit_file" and last.ok and last.checkpoint_id:
            if dirty_cp is None:
                dirty_cp = last.checkpoint_id
        elif last.action == "run_cmd" and last.ok:
            dirty_cp = None
        elif (
            _is_semantic_test_failure(last)
            and dirty_cp is not None
            and kernel.forced_rollbacks < max_forced
            and kernel.steps_remaining >= min_steps_left
        ):
            failed_diff = kernel.current_diff()
            ok_rb, rb_msg, rb_ms = kernel.rollback(dirty_cp)
            if ok_rb:
                kernel.forced_rollbacks += 1
                kernel.record_dead_end(dirty_cp, failed_diff, last.summary_line)
                last.syscall_ms += rb_ms
                last.observation += f"\n[KERNEL GUARDED REVERT: {rb_msg} Logged in M-; apply a distinct fix.]"
                dirty_cp = None
    return kernel.summarize_episode("guarded_cognitive_rollback", [model], submitted)


# ---------------------------------------------------------------------------
# Loop 8: Hybrid Observation-Preserving Handoff (Strip Thoughts, Keep Evidence)
# ---------------------------------------------------------------------------
def run_hybrid_handoff_loop(
    kernel: HarnessKernel,
    localizer_model: str = "gemini-4-hydrogen-low",
    patcher_model: str = "claude-sonnet-5-5-low",
    loc_budget: int = 5,
) -> dict:
    """Closes the Epistemic Compression Tax: strips Stage A thoughts/grep noise but preserves raw code & tracebacks."""
    kernel.set_capability("read_only")
    loc_doc = (
        'STAGE A (HYBRID LOCALIZER, READ-ONLY): Read exact buggy lines, reproduce if quick, then emit handoff.\n'
        'Actions: search(query,path?), read_file(path,start_line,end_line), run_cmd(command), '
        'handoff(target_files="paths & lines", root_cause="1-2 sentences", test_cmd="cmd", candidate_fix="edit plan").'
    )
    for _ in range(min(loc_budget, kernel.steps_remaining)):
        prompt = _base_header(kernel, "hybrid_localizer", loc_doc)
        act_name, act = _step(kernel, "hybrid_localizer", localizer_model, prompt, {"handoff"})
        if act_name == "handoff" and act is not None:
            pkt = (
                f"target_files: {act.get('target_files') or act.get('path') or '(see evidence below)'}\n"
                f"root_cause: {act.get('root_cause') or act.get('thought') or ''}\n"
                f"test_cmd: {act.get('test_cmd') or act.get('command') or ''}\n"
                f"candidate_fix: {act.get('candidate_fix') or act.get('summary') or ''}"
            )
            kernel.put_artifact("epistemic_packet", pkt)
            break
    if "epistemic_packet" not in kernel.artifacts:
        stubs = "\n".join(f"- {e.summary_line}" for e in kernel.ledger)
        kernel.put_artifact("epistemic_packet", f"stage_a_summary:\n{stubs}")

    handoff_step = len(kernel.ledger)
    kernel.set_capability("read_write")
    patch_doc = (
        'STAGE B (HYBRID PATCHER): Use [EPISTEMIC_PACKET] and the raw Stage A code/test observations below '
        '(upstream thoughts were stripped). Edit directly if exact lines are shown, run tests, then submit.\n'
        'STRICT FLAT JSON ONLY ("action" must be a plain string, NEVER a nested object): '
        '{"thought":"...","action":"edit_file","path":"...","old_text":"...","new_text":"..."}\n'
        'Actions: search(query,path?), read_file(path,start_line,end_line), '
        'edit_file(path,old_text,new_text), run_cmd(command), submit().'
    )
    submitted = False
    while kernel.steps_remaining > 0:
        prompt = _base_header(kernel, "hybrid_patcher", patch_doc, strip_thoughts_before=handoff_step)
        act_name, _ = _step(kernel, "hybrid_patcher", patcher_model, prompt, {"submit"})
        if act_name == "submit":
            submitted = True
            break
    return kernel.summarize_episode("hybrid_handoff", [localizer_model, patcher_model], submitted)
