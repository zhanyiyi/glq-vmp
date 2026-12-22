# glq-vmp

Research PoC and benchmark corpus exploring GLQ-style formal verification (`aegraph` hash-consing, `SiMBA`, Z3 `QF_ABV`, `FirstDivergenceChecker`-style rollback, and 5-level `EpistemicTier` honesty labels) combined with Pushan-inspired cyclic vCFG loop recovery against **VMProtect 3.12.0** (Mutation, Virtualization, and Ultra).

> **Scope & Research Ethics**: Strictly for defensive reverse-engineering and formal-methods research using self-authored and open-source C/C++ benchmarks (`case0_micro`, `B-Con/crypto-algorithms`, `cesanta/mjson`, `madler/zlib`, and `SamuelTulach/obfuscator-samples`). Proprietary VMProtect executables are not redistributed here.

## Repository Layout

- `poc/`: Zero-hardcoding Python devirtualization prototype (`glq_vmp/`), unit tests (`tests/test_core.py`), experiment runners, and saved JSON results (`results/`).
  - `glq_vmp/x64_lifter.py`: x86-64 + 128-bit XMM/SSE2 lifter (`iced_x86`) with `ret imm16`, exact flag semantics, and `load_log` RAW watermarks.
  - `glq_vmp/expr_ir.py` & `glq_vmp/simplify.py`: Hash-consed DAG IR, `O(|V|)` SSA C emission, byte-addressed Z3 `QF_ABV` arrays, IEEE-754 float ops, and `SiMBA` / algebraic simplification.
  - `glq_vmp/vmp_cfg_devirt.py`: Centralized-dispatcher VMP 3.12 Demo devirtualizer and 256-handler Z3 classifier.
  - `glq_vmp/vmp_threaded_devirt.py`: Register-agnostic direct-threaded rolling-key VMP 3.12 Ultra devirtualizer (checkpoint Z3 AllSAT full-state `vIP`/`vKey` concretization, bounded virtual jump-table solver, Pushan-inspired cyclic vCFG + SSA `phi` loops, virtual self-recursion frame unwinding, IAT sentinels, and `CircleRange`+CEGIS predicate synthesis).
  - `glq_vmp/vmp_loop_cache.py`: Ordered write-log `HandlerSummaryCache` with RAW alias checks.
  - `glq_vmp/epistemic.py`: 5-level `EpistemicTier` with order-sensitive Merkle `weakest_all` certificate digests.
  - `glq_vmp/pdb_symbols.py`: Pure-Python MSF 7.0 PDB `S_PUB32` reader for ground-truth RVA addressing in evaluation harnesses.
- `samples/`: Reproducible benchmark corpus and inspection scripts.
  - `case0_micro/`: Self-authored ~152 LOC C benchmark (`orig`, `mut`, `virt`, `ultra`, `virt_packed`, `.map`, `.vmp`, JSON metrics).
  - `case1_100loc/`: [`B-Con/crypto-algorithms`](https://github.com/B-Con/crypto-algorithms) SHA-256 (`cfbde484`, Public Domain) + driver + VMP 3.12 Demo variants.
  - `case2_1kloc/`: [`cesanta/mjson`](https://github.com/cesanta/mjson) (`696969cd`, MIT) + driver + VMP 3.12 Demo variants.
  - `case3_10kloc/`: [`madler/zlib`](https://github.com/madler/zlib) (`3a4e5156`, zlib license, 15 `libz` files) + driver + VMP 3.12 Demo variants.
  - `inspect/`: Byte-level PE/handler dissection scripts, Z3 256-handler ISA JSONs, and pure-bytecode verification scripts.
  - Top-level harness scripts (`analyze_samples.py`, `generate_vmp_projects.py`, `run_glq_benchmark.py`, `compile_report_tables.py`) and raw JSON logs.

## Excluded Third-Party Artifacts

To respect redistribution rights and GitHub size limits, the following directories used locally during research are intentionally excluded from this repository:

- `samples/vmp_demo/`: Official VMProtect Demo installer (`VMProtectDemo.exe` v3.12.0 build 2903 from `https://vmpsoft.com/uploads/VMProtectDemo.exe`).
- `samples/obfuscator-samples/`: Upstream [`SamuelTulach/obfuscator-samples`](https://github.com/SamuelTulach/obfuscator-samples) (commit `0fbbf3198af1d7dcef0c6270bf8b396477fff52b`, Git LFS).
- `samples/pushan/`: Upstream [`sefcom/pushan`](https://github.com/sefcom/pushan) (commit `78c58f0e11ed2b90c313b53d6d62708cdb06ec15`, NDSS 2027).

## Headline Results (Saved in `poc/results/`)

- **Case 0 Demo (`exp_a_*.json`, `exp_b_devirt.json`)**: Z3 `proved_model` on `case0_mut`, `case0_virt`, and `case0_ultra` `fn_arith_mba` (`220/220` Unicorn pass); `case0_virt::fn_branch_loop` (`10` vBBs, `128/128` Unicorn pass).
- **Commercial VMP 3.12.0 Ultra (`glq_vmp_final_closure.json`, 49 targets from `obfuscator-samples`)**: `45/49 [PROVED]`, `4/49 [COND]` (Win32 IAT calls), `0/49 [FRONTIER]`, `25/25` Z3 `QF_ABV` universal proofs against clean originals, `45/45` targets / `2,341/2,341` Unicorn Win64 differential vectors passing with 0 mismatches.

## Quickstart

```powershell
# Unit tests (15/15)
pytest poc/tests/test_core.py -v

# Case 0 experiments
python poc/run_exp_a_symbolic.py
python -u poc/run_exp_b_devirt.py

# Commercial VMP 3.12.0 evaluation (requires SamuelTulach/obfuscator-samples pulled via Git LFS)
python -u poc/run_final_closure.py
```

## Notes

- Original upstream licenses apply to `samples/case1_100loc/upstream` (Public Domain), `samples/case2_1kloc/upstream` (MIT), and `samples/case3_10kloc/upstream` (zlib License).
- Many scripts assume the local path `F:\0-工具集\vmp研究\...`; adjust the base path constants if running from another directory.
