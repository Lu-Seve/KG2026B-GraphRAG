# Graph module setup and protocol

Use the frozen baseline environment, repository root and PowerShell. The dependency overlay is isolated from the baseline. For a fresh workspace with audited refined graphs run

~~~powershell
.venv/Scripts/python -m pip install --target .extlib --no-deps -r code/extension/graph_requirements.txt
$base = 'https://huggingface.co/Qwen/Qwen2.5-0.5B/resolve/060db6499f32faf8b98477b0a26969ef7d8b9987'
New-Item -ItemType Directory -Force graphs/extension/qwen | Out-Null
foreach ($file in @('config.json','tokenizer_config.json','tokenizer.json','LICENSE','model.safetensors')) {
  curl.exe --retry 3 -fsSL "$base/$file" -o "graphs/extension/qwen/$file"
  if ($LASTEXITCODE) {throw "Download failed for $file"}
}
$env:HF_HOME="$PWD/graphs/extension/hf"
$env:HF_HUB_OFFLINE='1'
~~~

Qwen2.5-0.5B base, Apache License 2.0. The model SHA-256 in graph.py matches the official metadata saved in logs/extension/qwen_blobs.json. See logs/extension/hashes.txt for local files. No patient text or patient IDs enter the encoder. The E arm reads the trusted local pipeline checkpoint including RNG state, never supply a third-party pickle.

Each unique starting entity has one vector. Unlike record-specific pair prioritization in the draft, all groups use a frozen set of training query entities as anchors. Each directed frontier keeps up to 32 outgoing edges sorted by ascending neighbor incidence count and then lexicographic neighbor name and relation. Simple paths are prioritized by endpoint membership in anchors, low first-neighbor degree, greater length then lexical tuple, keeping eight. D permits one edge only. C and E use identical up-to-two-edge paths. Without a selected path use the entity itself. Empty records are handled by the classifier.

F is a rooted prize-collecting subtree adaptation on a directed depth-two unfolding. Each path occurrence earns the number of shared character trigrams between root and endpoint divided by the square root of their union size (denominator at least one). Each edge costs 0.05, fixed before validation. Bottom-up gains include positive child gains only. Keep strictly positive branches, then apply the same path budget. This optimizes the tree before truncation and does not reproduce full G-Retriever.

C, D and F serialize directed paths and take the last valid hidden state (896 dimensions) of frozen FP16 Qwen in eval mode, maximum 128 tokens, batch 16. Mean across paths per start. E averages local DistMult entity and relation embeddings within path, then averages paths (128 dimensions). Public path cache keys include edge, weights, tokenizer, config, encoding protocol and path hashes. retrieval.json rates use unique starts as denominator. Cache hits include prior smoke tests. Encoder peak is process CUDA peak at encoding time. For cold measurements use a fresh cache directory; do not remove historical caches.
