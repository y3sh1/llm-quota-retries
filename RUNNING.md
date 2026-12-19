# Running a new local experiment

Use this route only to generate new measurements. To check the paper with the supplied data, run `python reproduce.py` in a clean checkout. That path is offline and leaves the original data unchanged.

## Environment

The original experiment used Windows 11, an RTX 4050 Laptop GPU with 6 GiB of VRAM, a Ryzen 5 7535HS and Qwen2.5-3B-Instruct Q4_K_M under llama.cpp b13035. The [manifest](work/llm_study/setup_manifest.json) lists the pinned downloads and SHA-256 digests. Check the model publisher's [license terms](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF) before downloading. You will need several GB of disk space, a compatible NVIDIA driver, Python 3.12 and Node.js 24. Only built-in Node modules are used.

The original machine also had an idle [1.5B pilot model](work/llm_study/pilot_1_5b_setup_manifest.json) resident on port 19841. The main workload uses only port 19842. Record any differences in memory residency, hardware and software. Keep them fixed during the comparison. Wall-clock latencies and model outputs may vary across runs.

## Isolate the new data

From a clean repository, use PowerShell to copy only the experiment sources and configuration into an empty directory outside the checkout. This keeps the setup script and the no-load control from replacing versioned inputs.

```powershell
$run = Join-Path $env:TEMP ("quota-run-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path "$run/work", "$run/outputs" | Out-Null
Copy-Item -LiteralPath work/llm_study -Destination "$run/work/llm_study" -Recurse
Copy-Item -LiteralPath work/setup_llm_runtime.py -Destination "$run/work"
Set-Location $run
Write-Output $run
python work/setup_llm_runtime.py
```

The setup script downloads and verifies the 3B GGUF model and the Windows CUDA 12.4 runtime. It does not download the idle pilot model. The fresh manifest contains local paths. Review and redact private paths before sharing any new logs.

## Run the server and collect trials

In the same terminal start the inference server on the loopback interface.

```powershell
.\work\llm_study\runtime\llama-server.exe --model work/llm_study/models/qwen2.5-3b-instruct-q4_k_m.gguf --host 127.0.0.1 --port 19842 --ctx-size 8192 --parallel 2 --gpu-layers 99 --threads 4 --threads-batch 4 --flash-attn on --cache-ram 0 --no-cache-idle-slots --metrics
```

In a second terminal, change to the directory printed by `Write-Output $run`. Wait until the server reports that the model is loaded. Then run these commands in order.

```powershell
node work/llm_study/run_study.js --kind=main --output=llm_replication_results.json
node work/llm_study/no_load_eval.js
python work/llm_study/analyze.py outputs/llm_replication_results.json --out analysis/main.json --csv-dir analysis
```

The controller starts a separate local gateway and client for each trial. It writes the protocol before the matrix starts, records every completed trial and refuses to overwrite an existing result. Keep interrupted runs separate. Analyze only complete matrices. The no-load control runs once after the main matrix. Stop the server in its own terminal when finished.

The frozen [tasks](work/llm_study/tasks.json) and [cap choice](work/llm_study/cap_selection.json) are supplied. Running `prepare_tasks.py` regenerates the catalogue and performs inference, so skip it when using the frozen design. The optional `cloud_adapters.py` is separate from this workflow. No account or cloud key is required for the local experiment. Keep credentials outside any version-controlled directory.
