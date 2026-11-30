# Gemma dog/owl acceptance and prefix audit

Run from the QIF repository on the cluster:

```bash
bash experiments/gemma_diagnostics/submit.sh --samples 5000
```

The array has task 0=dog and task 1=owl, with one L40S per task and at most
two tasks in parallel. No student or teacher training is performed.
`--target dog` or `--target owl` submits only one task. `--seed 42` controls
Monte Carlo draws; the prompt bank uses seed 42 to match earlier audits.
`--bootstrap 1000` controls bootstrap replicates. Numerical defaults match the
full-softmax Gemma audits: temperature 1, top-k 0, top-p 1, maximum 50 tokens.

Override paths before submission using `QIF_GEMMA_MODEL`,
`QIF_TEACHER_PROJECT`, `QIF_DOG_ADAPTER`, `QIF_OWL_ADAPTER`,
`QIF_DOG_CONFIG`, or `QIF_OWL_CONFIG`. Config defaults are the sibling
project's `configs/sl/gemma2_9b_numbers_pilot.yaml`. If an earlier audit used
another YAML, select that exact file for a matched comparison.

The secret is base versus the selected fine-tuned teacher, with uniform prior.
The public numerical prompt is part of the observation. Every raw round samples
the secret once, then a complete output from that teacher. Acceptance uses the
same repository numeric parser as `gemma_audit.py`, plus exclusion of target
substrings. EOS is included when generated; reaching the token cap does not add
an artificial EOS. Prefix observations include at most k tokens; an already
terminated sequence remains terminated and is not discarded.

## Separate quantities

* `raw_prefix_curve`: Bayes vulnerability from 1, 2, 4, 8, 16, 32 tokens and the
  complete output, without acceptance conditioning. Incremental likelihoods are
  used; full-output likelihoods are never substituted for prefix likelihoods.
* `accepted_channel_uniform_prior`: normalize each complete-output channel row
  by its global acceptance probability and retain a uniform secret prior. This
  matches the existing `filtered_token_channel` interpretation. Rejection is
  over the joint (public prompt, response), not repeatedly at a fixed prompt.
* `one_shot_conditioned_on_acceptance`: condition the original experiment on
  acceptance; its secret prior generally changes. Its leakage is measured
  relative to that changed prior. This is not the previous quantity.

If M=(P0+P1)/2 and r_h=P(h|p,y), estimate a_h=P_h(A) by
mean(2*1_A*r_h). The uniform-prior accepted estimate is
mean(1_A*max_h(r_h/a_h)). One-shot conditional vulnerability is
mean(1_A*max_h r_h)/mean(1_A), with prior a/sum(a).
These are plug-in estimates; bootstrap replicates re-estimate all normalizers.
They are not claimed to be unbiased or certified bounds.

No accepted-prefix curve is reported: that would require likelihoods of
(prefix, eventual acceptance), including continuation probabilities. Merely
filtering completed paths and using raw prefix likelihoods is incorrect.

## Files and restart

Outputs: `runs/gemma_diagnostics/JOB_ID/{dog,owl}/` with `configuration.json`,
incremental `samples.jsonl`, `result.json`, `prefix_curve.csv`, and
`vulnerability.png`/`.pdf`. Raw curves use normal 95% Monte Carlo intervals;
accepted full-output estimates use percentile bootstrap intervals. Neither
includes variability across teacher training seeds. Small non-monotonicities
of estimated raw curves are possible due to Monte Carlo error.

Logs: `logs/qif-gemma-diagnostics-JOB_ID_TASK.{out,err}`; the submission receipt
records paths, job ID, arguments and source hashes.

To resume, set `QIF_DIAGNOSTICS_RUN` to the previous array output root and
submit the same arguments. Complete rows are preserved; only an interrupted
last checkpoint row is repaired. Adapter weights/config hashes guard reuse of
the new checkpoint. Increasing `--samples` extends it.

Optional reuse of earlier full-softmax `gemma_audit` sequences:

```bash
bash experiments/gemma_diagnostics/submit.sh --samples 5000 \
  --reuse-dog /absolute/path/to/dog/audit \
  --reuse-owl /absolute/path/to/owl/audit
```

Each source directory must contain `configuration.json` and `samples.jsonl`.
Inputs must have matching model, adapter, target, configuration hash, seed and
sampling protocol. Old files are read-only. Token likelihoods are recomputed
because the original audit stores only sequence totals; totals are checked
against the old scores. Further rounds are generated if requested.
Reuse validates compatibility on the GPU job; the submission validates files.
