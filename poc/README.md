# GLQ-Modeled VMP Restoration PoC & Evaluation Harness

This directory implements a modular, zero-hardcoding Proof-of-Concept (PoC) and empirical evaluation harness modeled directly on the architecture of the local Rust decompiler **GLQ** (`F:\0-工具集\ghidra-small\GLQ`), evaluated against our own self-compiled Case 0–3 open-source benchmark binaries and the public `SamuelTulach/obfuscator-samples` commercial VMProtect 3.12.0 benchmark suite under `F:\0-工具集\vmp研究\samples\`.

## GLQ -> PoC Architectural Mapping

| GLQ Crate / Subsystem | PoC Module | Purpose in VMP Restoration |
|---|---|---|
| `glq-comprehension::model::EpistemicTier` | `glq_vmp/epistemic.py` | 5-tier honesty lattice (`ProvedWithinModel` -> `OpenFrontier`, order-sensitive Merkle `weakest_all`); heuristics never masquerade as proofs |
| `glq-rule-invert::high_ir::HighExpr` & `glq-aegraph::ENode` | `glq_vmp/expr_ir.py` | Weak-interned hash-consed 1..128-bit DAG IR (`O(1)` identity `==`/hash, DAG-memoized `to_z3`/`eval`/`substitute`, byte-addressed Z3 `QF_ABV` `Load.stores`, IEEE-754 `f32`/`f64` ops, $O(|V|)$ `to_c_ssa()`/`to_c_bounded()`) |
| `glq-aegraph` + `glq-rule-invert::simba` + `verifier.rs` | `glq_vmp/simplify.py` | Fixed-point cached algebraic + NOR/NAND + `SHLD->rol` + RFLAGS bit-slice + 16B->4B load-slice rewriter, `2^n` Möbius SiMBA solver, fail-closed Z3 `ProofGate` & congruence-of-equality verifier (`verify_equivalence_congruence_z3`) |
| `glq-decode::storage::StorageModel` + SLEIGH `RfOp` | `glq_vmp/x64_lifter.py` | `iced_x86` x86-64 symbolic lifter with sub-register slicing, 128-bit XMM0..15 + ~65 SSE/SSE2 IEEE-754 ops, individual RFLAGS bits, disjoint stack/global `MemorySSA`, `push+ret` jump chasing, opaque-predicate folding |
| `glq-artifact::pe` | `glq_vmp/pe_loader.py` | PE64 section mapper, `.pdata` UNWIND reader, `.map` symbol parser, Shannon entropy meter |
| Built `glq.exe` (`decompile`/`read`/`dispatch`/`decode`) | `glq_vmp/glq_bridge.py` | Read-only CLI wrapper invoking `target/debug/glq.exe` (`v118/v55`, `--no-cache`) |
| Experiment A (Mutation Evaluation) | `glq_vmp/mutation_eval.py`, `run_exp_a_mutation.py`, `run_exp_a_symbolic.py`, `summarize_exp_a.py` | Measures `glq.exe` (`ReadableV2`, `--audit`, `--invcc`, `dispatch`) on `case0_{orig,mut,virt,ultra}.exe` + Z3/Unicorn formal equivalence closure |
| Experiment B (Virtualization PoC Devirtualizer) | `glq_vmp/vmp_cfg_devirt.py`, `glq_vmp/vmp_devirt.py`, `analyze_vmp_handlers.py`, `run_exp_b_devirt.py` | Zero-hardcoding 6-stage PE-driven Demo VMP 3.12 devirtualizer (auto VM/handler discovery, guard traversal, per-vBB 17-slot CFG recovery, Z3 AllSAT conditional branch extraction, liveness pruning, C emission) |
| External Commercial VMP 3.12 (`obfuscator-samples`) | `glq_vmp/vmp_threaded_devirt.py`, `glq_vmp/vmp_loop_cache.py`, `glq_vmp/pdb_symbols.py`, `run_obf_phase_a.py`, `run_obfuscator_samples.py`, `run_stage2_breakthrough.py`, `run_final_closure.py` | Register-agnostic direct-threaded rolling-key VMP 3.x devirtualizer: Z3 `QF_ABV` bounded virtual jump-table solver, nested-capable cyclic vCFG loop recovery + GLQ SSA-$\phi$ liveness pruning, virtual self-recursion frame-shift summarization (`delta_sp < 0`), 128-bit SSE2/XMM + global `MemorySSA` store tracking, 1-var/2-var/subterm-zero CEGIS predicate synthesis, `WriteFile` slice decoding, default-ON ordered write-log `HandlerSummaryCache`, pure-Python MSF 7.0 PDB reader |
| `FirstDivergenceChecker` + `reexec.rs` + `glq-proof-core` | `glq_vmp/verify_equiv.py` | Dual verification: Unicorn Win64 differential testing + Z3 universal bit-vector equivalence proof against clean original binaries |

## Reproducible Commands (Windows PowerShell 5.1)

Always redirect `TEMP`/`TMP` to `F:\0-工具集\vmp研究\tmp` and pass `--no-cache` when invoking `glq.exe`:

```powershell
$env:TEMP='F:\0-工具集\vmp研究\tmp'; $env:TMP='F:\0-工具集\vmp研究\tmp'

# 1. Unit tests (15/15: core IR, SiMBA, StorageModel, QF_ABV arrays, SSE2/XMM, DAG SSA, CEGIS, cyclic/nested loops, self-recursion, Merkle weakest_all, ordered HandlerSummaryCache + RAW alias fallback)
pytest F:\0-工具集\vmp研究\poc\tests\test_core.py -v

# 2. Experiment A: GLQ Mutation & Virtualization evaluation + Z3/Unicorn formal closure
python F:\0-工具集\vmp研究\poc\run_exp_a_mutation.py
python F:\0-工具集\vmp研究\poc\summarize_exp_a.py
python F:\0-工具集\vmp研究\poc\run_exp_a_symbolic.py

# 3. Experiment B: 256-handler symbolic classifier + full 6-case Demo VMP 3.12 devirtualizer & dual verification
python F:\0-工具集\vmp研究\poc\analyze_vmp_handlers.py
python -u F:\0-工具集\vmp研究\poc\run_exp_b_devirt.py

# 4. External Commercial VMP 3.12 evaluation (Report #05 -> #07 -> #08 Total Closure)
python -u F:\0-工具集\vmp研究\poc\run_obf_phase_a.py
python -u F:\0-工具集\vmp研究\poc\run_obfuscator_samples.py
python -u F:\0-工具集\vmp研究\poc\run_stage2_breakthrough.py
python -u F:\0-工具集\vmp研究\poc\run_final_closure.py
```

## Saved Machine-Verified Outputs (`results/`)

- `results/exp_a_mutation.json`: Complete `target/debug/glq.exe` (`v118/v55`) metrics & pseudocode across all 5 Case 0 functions (`orig`, `mut` stub/body, `virt` stub/body, `ultra` body; `ReadableV2`, `--audit`, `--invcc`, `dispatch`).
- `results/exp_a_z3_proofs.json`: Z3 `ProvedWithinModel` equivalence & ABI preservation proofs (`orig` vs `mut` `fn_arith_mba`, 220/220 Unicorn vectors, plus `fn_call_chain` MBA collapse).
- `results/exp_b_devirt.json`: Full 6-case zero-hardcoding Demo VMP devirtualization outputs, Z3 proofs (`virt` & `ultra` `fn_arith_mba`), Unicorn differential results (`220/220` Virt arith, `128/128` Virt 10-vBB loop, `220/220` Ultra 5-vBB arith), and honest `Conditional`/`OpenFrontier` reports (`fn_call_chain`, `fn_switch`, `case0_virt_packed.exe`).
- `results/obf_phase_a_blind.json`: Phase A blind baseline across all 81 commercial VMP 3.12 `selected/` binaries (`0/236` blind discovery) + `glq.exe` baseline.
- `results/obfuscator_samples_vmp312.json`: Report #05 Phase B 35-target commercial VMP 3.12 Ultra baseline (`24/35 [PROVED]`, `2/35 [COND]`, `9/35 [FRONTIER]`, `20/21` Z3 `proved_model`, `24/24` & `1,508/1,508` Unicorn differential PASS).
- `results/glq_vmp_pushan_breakthrough.json`: Report #07 full 47-target Stage-1/2 breakthrough evaluation (`29/35` `[PROVED]` & `21/21` Z3 on Report #05 set; `41/47` `[PROVED]`, `2/47` `[COND]`, `4/47` `[FRONTIER]`, `25/25` Z3 `proved_model`, `41/41` & `2,141/2,141` Unicorn differential PASS, 4 multi-build invariance families: 2 full-expression cert + 2 multi-path/loop structural & root-guard cert).
- `results/glq_vmp_final_closure.json`: Report #08 complete 49-target closure evaluation (`31/35 [PROVED]`, `4/35 [COND]`, **`0/35 [FRONTIER]`** on Report #05 set; **`45/49 [PROVED]` (`91.8%`)**, **`4/49 [COND]`**, **`0/49 [FRONTIER]`**, `25/25` Z3 `proved_model`, `45/45` & `2,341/2,341` Unicorn PASS, 5 cyclic SSA-$\phi$ loops, 2 unwound self-recursions, `11,014` sound default-ON `HandlerSummaryCache` hits saving `553,115` insns, canonical Merkle `weakest_all` whole-tree certs).
