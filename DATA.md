# Data guide

All paths are relative to the repository root. The original directory names are retained so that the archived experiment programs resolve the same inputs.

## Main evidence

- [tasks.json](work/llm_study/tasks.json) contains 48 synthetic tasks. There are 16 tasks each for extraction, filtering, and summation. Each task has a numeric ID, a template, an exact JSON answer, an output limit, and two prompt forms. Each form records the prompt sent to the model and the number of input tokens.
- [llm_local_protocol.json](outputs/llm_local_protocol.json) gives the ordered specifications, load profiles, random seeds, limits and source hashes. [llm_local_results.json](outputs/llm_local_results.json) embeds that protocol and all 96 completed trials. This file is about 36 MB. Download the repository to inspect it locally.
- [analyze.py](work/llm_study/analyze.py) reconstructs trial-level outcomes and contrasts. [dispatch_sensitivity.py](work/llm_study/dispatch_sensitivity.py) independently counts undispatched tasks and late jobs and omits one paired seed at a time. [reproduce.py](reproduce.py) runs both programs and compares their results with the reference files.

### Trace schema

| Field within a trial | Meaning |
| --- | --- |
| `profile, form, seed, policy` | Condition, trace identity and treatment. Each combination occurs once. |
| `config` | Deadlines, timeout and retry parameters, rate limits and service capacity. |
| `arrivals` | Ordered workload. The zero-based position is the logical operation ID within a trial. |
| `client.posts, client.gets` | Submission and status calls. A 429 count refers to attempts. Several attempts can concern one task. |
| `client.outcomes` | One row per offered task, including operations with no POST. Compare the observed answer time with the original deadline. |
| `service.jobs` | Accepted generations through drain. Each job records a logical operation ID, attempt, timings, response and usage. |
| `service.jobs[].usage.total_tokens` | Input plus output tokens. A late job contributes its entire usage. Nonstreaming responses do not reveal which tokens were generated after the deadline. |

Join operations only inside their trial. For paired differences use matching profile, prompt form and seed across policies. Timing fields ending in `Ms` are measured in milliseconds. The keys `a` and `b` identify synthetic clients. Socket traffic totals refer to the HTTP connection between the client and the gateway.

## Separate checks

- [No-load control](outputs/llm_heldout_no_load.json) contains both forms of every task after the main runs. The script checks 23/48 and 19/48 correct answers, respectively. Neither result changes the main denominator.
- [Cap selection](work/llm_study/cap_selection.json) uses the six `llm_cap_pilot_v2` trials. The counts for caps 1, 2 and 4 were 13, 14 and 14. The smallest tied cap was 2. The earlier `llm_cap_pilot` and `llm_integration` records are development runs. Some pilot source hashes differ from the final code. These records can be analyzed as archived, but the repository only ships the main version of the runner.
- [1.5B feasibility](work/llm_study/pilot_1_5b_no_load.json) and [3B feasibility](work/llm_study/no_load_pilot.json) contain separate pilot tasks. Neither supplies main-study observations.
- [Batch one](outputs/llm_cloud_gemini_35.jsonl) and [batch two](outputs/llm_cloud_gemini_35_repeat.jsonl) contain two Gemini answers and two HTTP 503 responses with unknown usage. Other cloud files record earlier access attempts. [Discovery statuses](outputs/cloud_discovery_status.json) cover metadata requests only. These are separate from the 96 local trials.

## Public data and integrity

We replaced machine-specific paths in the model manifests and inference responses with relative paths. We also normalized the nested response text to match the parsed response. Provider response IDs, free-text error messages, and account-specific model lists are omitted. No measurements were imputed or removed from the main trials.

These transformations change file and protocol hashes. [provenance.json](provenance.json) records both sets of digests for the main, integration and pilot runs. The public protocol checksum is SHA-256 of the compact UTF-8 JSON of its protocol object in field order. The task catalogue and all five source files identified by the original main protocol retain their original bytes. [SHA256SUMS](SHA256SUMS) covers the distributed files except itself. The original trial and paired contrast CSVs are provided in [reference](reference/).
