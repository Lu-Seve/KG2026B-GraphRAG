# Do two-hop graph paths improve multimodal disease classification?

We compared 6 knowledge modules in NACC, ADNI, AIBL and PPMI with 5 matched seeds per cohort. The 120 independent-test results are summarized in [results](results). The main comparison (C minus B) varied from -0.712 to +2.535 Macro-F1 percentage points. All four patient-paired 95% intervals included zero. The experiment does not establish superiority or equivalence. These exploratory results do not support clinical use.

## Reproduce the public results

Use Python 3.11 without optimization flags. No packages or network access are required for this step.

~~~powershell
python verify_results.py
~~~

The script checks 120 seed-level scores against the 24 cohort-by-arm summaries, including sample standard deviations. It reconstructs the 16 point differences. The paired intervals and p-values in [paired.json](results/paired.json) require protected record-level outputs to recompute. All stored metrics use fractions. The script displays differences in percentage points.

## Architecture

~~~text
MRI -> 64^3 center crop -> fixed random CNN (seed 2026) --------+
Clinical data -> train-fitted transforms ----------------------+-> multimodal fusion -> class probabilities
Visit query -> selected graph module -> projection and mask ---+
~~~

| Arm | Knowledge input |
| --- | --- |
| A | PrimeKGL with full PrimeKG and DistMult |
| B | DemRKGL with cohort-refined graph and DistMult |
| C | Up to eight directed paths per start, depth at most two, frozen Qwen2.5-0.5B |
| D | Same language encoder, maximum depth one |
| E | Same paths as C, pooled DistMult entity and relation vectors |
| F | Prize-collecting rooted subtree retrieval, frozen language encoder |

F adapts a retrieval idea from [G-Retriever](https://proceedings.neurips.cc/paper_files/paper/2024/hash/efaf1c9726648c8ba363a5c927440529-Abstract.html). It does not reproduce the full system or establish a clinical state-of-the-art comparison. E has 98,304 fewer trainable parameters than C. Empty queries use zero knowledge context. Read the [graph protocol](code/extension/graph_README.md) for path ordering, tokenizer, weights, caching and ablations.

## Reproduce training in an authorized workspace

This release contains project adapters and aggregate evidence. It excludes upstream notebooks and libraries, MRI volumes, clinical rows, patient-linked manifests, per-record predictions, all checkpoints and private run histories. Training requires a separately prepared baseline workspace. Do not upload those assets to this repository.

1. Use Windows, Python 3.11.13 and CUDA-compatible PyTorch. The reference host used an NVIDIA GeForce RTX 3070 Laptop GPU with 8 GiB VRAM, driver 566.14, torch 2.6.0+cu126 and torchvision 0.21.0+cu126.
2. Obtain the [PrimeKGL upstream](https://github.com/GoqiTea018/DemRKG-model/tree/9bcc230aaf67ee2bfa3f2a4121f5818a2b46236d) at commit 9bcc230aaf67ee2bfa3f2a4121f5818a2b46236d in code/upstream and [DemRKG](https://github.com/GoqiTea018/DemRKG-model/tree/7bed9e5196155540db028e7eef7fbe274e0e885d) at 7bed9e5196155540db028e7eef7fbe274e0e885d in code/demrkg_upstream. Follow upstream terms.
3. Check access and attribution obligations for [clinical tables](https://zenodo.org/records/23941459), [MRI](https://zenodo.org/records/24052401) and [PrimeKG](https://doi.org/10.7910/DVN/IXA7BM). Obtain any required cohort permissions independently. Use the audited patient splits in data/splits, per-visit queries in data/queries, data/clinical/clinical_sheet_dataset, data/clinical/records_remote_inventory.csv, MRI ZIPs in data/images/archives, graphs/full_primekg and graphs/refined. Do not infer subject splits from filenames. The matched baseline workspace must have runs for PrimeKGL and DemRKGL, run_manifest.csv and the training-fitted preprocessing assets. Baseline preparation adapters are included for inspection. Do not expect a fresh clone to contain these private inputs.
4. Prepare dependencies and follow the [pinned graph setup](code/extension/graph_README.md) before running the following validation pilots.

~~~powershell
python -m venv .venv
$py = '.venv/Scripts/python.exe'
& $py -m pip install --extra-index-url https://download.pytorch.org/whl/cu126 -r requirements.lock.txt
& $py -m pip check
New-Item -ItemType Directory -Force logs/extension/qa | Out-Null
# Follow graph_README.md here. Initialize once on a new audited baseline only.
& $py code/extension/qa_original.py --init
foreach ($c in 'AIBL','PPMI') {
    foreach ($arm in 'C','D','E','F') {
        & $py code/extension/pilot.py --cohort $c --method $arm
        if ($LASTEXITCODE) { throw 'Pilot failed' }
    }
    & $py code/extension/graph_benchmark.py --cohort $c
}
& $py code/extension/qa_pilot.py
~~~

Review all validation checks and runtime feasibility. For a fresh extension under a frozen protocol, record local hashes and validate one full trial before launching the remaining matrix. Never run two queues. Never remove a test.started lock. If a run stops after creating the lock, inspect saved files and validate completed predictions without repeating inference.

~~~powershell
Get-FileHash code/extension/pilot.py,code/extension/graph.py,code/extension/formal.py,code/extension/pilot_core.py | Export-Csv logs/extension/protocol.csv -NoTypeInformation -Encoding utf8
& $py code/extension/formal.py --cohort AIBL --method C --seed 11
if ($LASTEXITCODE) { throw 'Initial run failed' }
$slot = 'runs/extension/formal/AIBL/C/seed_11'
& $py code/extension/qa_formal.py (Join-Path $slot (Get-Content "$slot/test.started"))
if ($LASTEXITCODE) { throw 'Initial validation failed' }
& $py code/extension/matrix.py
if ($LASTEXITCODE) { throw 'Review the queue logs' }
foreach ($control in 'DemRKGL','D','E','F') {
    & $py code/extension/qa_stats.py runs/extension/formal --control $control --out "logs/extension/qa/C_vs_$control.json"
}
~~~

The training entry points keep fixed labels, patient-disjoint splits and seeds 11, 23, 37, 51 and 67. Each run evaluates the independent test once after epoch 200. Statistics use saved predictions, with 10,000 patient-paired bootstrap replicates and 10,000 patient swaps, keeping all PPMI visits together across arms and seeds. Holm correction applies to the four C versus B tests. Timing uses validation inputs and cached graph features for online measurements. The graph benchmark also records separate cold and warm preparation times. Reported checkpoints for A and B are formal, while C through F use pilot checkpoints in the benchmark.

The public verifier was tested independently. Full training was executed in the private project workspace. This source-only distribution has not been used to retrain the models from a clean checkout.
