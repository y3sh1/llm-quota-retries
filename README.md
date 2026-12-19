# Retry Coordination and Prompt Length Under Shared LLM API Quotas

**Yerniyaz Ashimbek and Abylaikhan Malikuly** · Astana IT University

When two clients draw from the same quota, does predicting the remaining quota help more tasks finish correctly before their deadlines? This repository contains the experiment code, synthetic tasks, HTTP traces, and analysis for the manuscript. The two credentials in the testbed are simulated labels that share one request bucket and one token bucket.

## Reproduce the results

Download the [v1.0.0 archive](https://github.com/y3sh1/llm-quota-retries/archive/refs/tags/v1.0.0.zip) and extract it, or clone the tagged version. Run the following commands in a shell with Python 3.12. The numerical audit uses only the standard library. It runs offline without a GPU, model weights, or API credentials.

```sh
git clone --branch v1.0.0 https://github.com/y3sh1/llm-quota-retries.git
cd llm-quota-retries
python reproduce.py
```

If you used the ZIP, run just the last command from the extracted directory. The program checks file hashes, verifies the frozen design and the five source files recorded in the main protocol, then reads all 96 trials. It checks the quota, retry and token ledgers, scores observed answers, and compares the resulting tables with the manuscript. It also checks the pilot cap selection, the no-load control, the recorded cloud checks and the paired leave-one-seed-out analysis. Keep the original line endings and run Python without optimization so all audit assertions are active.

| Expected totals across the main trials | Count |
| --- | ---: |
| Offered tasks | 2,408 |
| Correct and on time | 891 |
| Wrong and on time | 1,158 |
| No timely answer | 359 |
| Accepted generations | 2,409 |
| Input / output tokens | 439,976 / 30,970 |

The three answer outcomes partition the offered tasks. An accepted generation is a separate unit because a task can cause multiple attempts or expire before dispatch. The script exits with a nonzero status on an audit failure. All generated files go into `reproduced/`.

### Regenerate Fig. 1

```sh
python -m pip install -r requirements-figures.txt
python reproduce.py --figures
```

The figure files are `reproduced/figures/paired.png` and `paired.pdf`. The original plot used Matplotlib 3.11.2 and Times New Roman. Matplotlib may substitute a font if it is missing. The numerical checks do not depend on fonts.

## Reading the results

We compare Jitter, Budget, Bulkhead, and Coordinator under two arrival patterns and two prompt lengths, with six matched seeds per condition. The primary comparison is **Coordinator minus Bulkhead**. Both policies share the concurrency cap, retry budget, deadline and recovery mechanism. Coordinator also forecasts quota and queues work until it can reserve capacity.

With burst arrivals and original prompts, Bulkhead received 88 HTTP 429 responses. Coordinator received none, yet 41 of 192 tasks expired in its queue before their first POST. The share of correct, timely answers changed by +1.38 percentage points (95% interval −2.36 to +5.11). Token use rose by 26.4 tokens per offered task (95% interval 18.0 to 34.8). All four intervals for the change in timely correctness include zero.

<figure>
  <img src="reference/paired.png" width="420" alt="Four paired differences for timely correctness and token work. Only the burst condition with original prompts shows a strictly positive token interval." />
</figure>

### Where to find each result

| Manuscript item | Evidence and regenerated output |
| --- | --- |
| Table I | [Policy definitions](reference/table_I.csv), [client](work/llm_study/client.js) and [gateway](work/llm_study/service.js) |
| Table II | [16 conditions](reference/table_II.csv) · `reproduced/table_II.csv` |
| Table III and Fig. 1 | [Four paired contrasts](reference/table_III.csv) · `reproduced/table_III.csv` includes both token interval endpoints used in the figure |
| Sections V-A and V-D | [Trial summaries](reference/trials.csv), [paired effects](reference/paired_contrasts.csv) and `reproduced/main_analysis.json` |
| Sections V-B and V-C | [Dispatch and sensitivity results](reference/dispatch_sensitivity.json) · `reproduced/dispatch_sensitivity.json` |
| Experimental method and limitations | [Data guide](DATA.md) and [instructions for new local runs](RUNNING.md) |

Table II averages correctness rates over seeds and divides pooled token counts by pooled correct, timely answers. Table III pairs trials by seed before computing pointwise Student t intervals with five degrees of freedom. Leave-one-seed-out ranges describe sensitivity to the choice of traces. They are distinct from confidence intervals.

The main estimates concern one local Qwen2.5-3B model, a two-slot server, and a controlled HTTP gateway. The separate cloud records document compatibility only. No cloud request is made during reproduction.

## Version and attribution

Use [v1.0.0](https://github.com/y3sh1/llm-quota-retries/tree/v1.0.0) to identify the snapshot accompanying the manuscript. See [CITATION.cff](CITATION.cff) for author names and citation metadata. The repository contains experimental artifacts only. Model weights, runtime binaries and cloud credentials are excluded.
