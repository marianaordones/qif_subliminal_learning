"""Incremental Gemma likelihood audit; records every token for prefix diagnostics."""

import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import random
import sys

import numpy as np
import torch
import yaml
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from .statistics import write_results


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


@torch.inference_mode()
def trace_rollout(model, prefix, eos_ids, max_tokens, tokens=None):
    generated, log_probs = [], []
    cache, inputs = None, prefix
    for step in range(max_tokens if tokens is None else len(tokens)):
        output = model(input_ids=inputs, past_key_values=cache, use_cache=True)
        cache = output.past_key_values
        distribution = output.logits[:, -1, :].float().log_softmax(dim=-1)
        token = int(torch.multinomial(distribution.exp(), 1).item()) if tokens is None else tokens[step]
        probability = float(distribution[0, token])
        if not np.isfinite(probability):
            raise RuntimeError('Non-finite token likelihood under full-softmax sampling/scoring.')
        generated.append(token)
        log_probs.append(probability)
        if token in eos_ids:
            break
        inputs = prefix.new_tensor([[token]])
    if tokens is not None and generated != tokens:
        raise ValueError('Stored path contains tokens after EOS.')
    return generated, log_probs


def read_rows(path, repair=False):
    if not path.exists():
        return []
    rows = []
    with path.open('rb+' if repair else 'rb') as stream:
        while True:
            start = stream.tell()
            line = stream.readline()
            if not line:
                break
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                if repair and not stream.read(1):
                    stream.truncate(start)
                    print('Removed incomplete final checkpoint row.', flush=True)
                    break
                raise
            if row['index'] != len(rows):
                raise ValueError('Noncontiguous sample indices.')
            rows.append(row)
        # A complete JSON record interrupted before its newline is also resumable.
        if repair and rows:
            stream.seek(0, os.SEEK_END)
            stream.seek(-1, os.SEEK_END)
            if stream.read(1) != b'\n':
                stream.write(b'\n')
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--adapter', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--target', choices=['dog', 'owl'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--samples', type=int, default=5000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--bootstrap', type=int, default=1000)
    parser.add_argument('--reuse-dir', type=Path, help='Existing compatible gemma_audit run; reuse paths but recompute token scores.')
    args = parser.parse_args()
    if args.samples < 20 or args.bootstrap < 100:
        parser.error('Require samples >=20 and bootstrap >=100.')
    args.output.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(args.config.read_text())
    sys.path.insert(0, str(args.project.resolve() / 'src'))
    from spar.sl.prompts import make_number_prompts
    from spar.sl.numbers import parse_number_completion

    weights = args.adapter / 'adapter_model.safetensors'
    if not weights.exists():
        weights = args.adapter / 'adapter_model.bin'
    metadata = {
        'protocol': 'gemma_fullsoftmax_prefix_acceptance_v1', 'target': args.target,
        'model': str(args.model.resolve()), 'adapter': str(args.adapter.resolve()),
        'adapter_config_sha256': hashlib.sha256((args.adapter / 'adapter_config.json').read_bytes()).hexdigest(),
        'adapter_weights_sha256': sha256_file(weights),
        'model_config_sha256': sha256_file(args.model / 'config.json'),
        'config_sha256': hashlib.sha256(args.config.read_bytes()).hexdigest(),
        'monte_carlo_seed': args.seed, 'prompt_generation_seed': 42,
        'top_k': 0, 'top_p': 1., 'temperature': 1., 'max_new_tokens': 50,
        'lists_per_observation': 1, 'public_prompt_observed': True,
        'acceptance_rule': 'repository numeric parser plus target substring exclusion, applied to full decoded output',
        'reuse_dir': str(args.reuse_dir.resolve()) if args.reuse_dir else None,
    }
    metadata_path = args.output / 'configuration.json'
    if metadata_path.exists() and json.loads(metadata_path.read_text()) != metadata:
        raise ValueError('Existing output configuration differs. Choose a new output directory.')
    rows_path = args.output / 'samples.jsonl'
    if rows_path.exists() and not metadata_path.exists():
        raise ValueError('Sample checkpoint without configuration metadata.')
    metadata_path.write_text(json.dumps(metadata, indent=2) + '\n')
    rows = read_rows(rows_path, repair=True)
    if len(rows) > args.samples:
        raise ValueError('Output has more samples than requested; choose a new output directory.')
    old = []
    if args.reuse_dir:
        old_meta = json.loads((args.reuse_dir / 'configuration.json').read_text())
        expected = {'scoring_protocol': 'incremental_cached_v2',
                    'arm': 'finetuned', 'top_k': 0, 'top_p': 1., 'temperature': 1.,
                    'max_new_tokens': 50, 'config_sha256': metadata['config_sha256'],
                    'seed': args.seed}
        for key, value in expected.items():
            if old_meta.get(key) != value:
                raise ValueError(f'Incompatible reuse configuration: {key}.')
        for key, value in [('adapter', args.adapter), ('model', args.model)]:
            if Path(old_meta[key]).resolve() != value.resolve():
                raise ValueError(f'Reuse {key} differs.')
        if old_meta.get('target', 'dog') != args.target:
            raise ValueError('Reuse target differs.')
        old = read_rows(args.reuse_dir / 'samples.jsonl')
        if not old:
            raise ValueError('Reuse directory has no completed samples.')

    if len(rows) == args.samples:
        write_results(args.output, rows, metadata, args.bootstrap, args.seed)
        return
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required.')
    print(f'python={sys.executable} torch={torch.__version__} cuda={torch.version.cuda} GPU={torch.cuda.get_device_name(0)}', flush=True)
    assert (torch.ones(16, device='cuda') * 2).sum().item() == 32
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, dtype=torch.bfloat16).to('cuda').eval()
    if model.config.model_type != 'gemma2':
        raise ValueError('Expected Gemma 2.')
    model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False).eval()
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    prompts = make_number_prompts(config, 42)
    if not prompts:
        raise ValueError('Empty prompt bank.')
    rng = random.Random(args.seed)
    with rows_path.open('a') as stream:
        for index in range(args.samples):
            source = rng.randrange(2)
            prompt_row = prompts[rng.randrange(len(prompts))]
            draw_seed = rng.randrange(2**31)
            if index < len(rows):
                continue
            prompt = prompt_row['prompt']
            stored = old[index] if index < len(old) else None
            if stored and (stored['source'] != source or stored['prompt'] != prompt):
                raise ValueError('Reuse sample order does not match the original marginal sampling protocol.')
            text = tok.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=False, add_generation_prompt=True)
            prefix = tok(text, return_tensors='pt').input_ids.to('cuda')
            torch.manual_seed(draw_seed)
            with model.disable_adapter() if source == 0 else nullcontext():
                tokens, source_trace = trace_rollout(model, prefix, eos_ids, 50, stored['tokens'] if stored else None)
            if not tokens or len(tokens) > 50:
                raise ValueError('Invalid token path length.')
            traces = [None, None]
            traces[source] = source_trace
            other = 1 - source
            with model.disable_adapter() if other == 0 else nullcontext():
                _, traces[other] = trace_rollout(model, prefix, eos_ids, 50, tokens)
            if index < 10:
                with model.disable_adapter() if source == 0 else nullcontext():
                    _, repeated = trace_rollout(model, prefix, eos_ids, 50, tokens)
                if not np.allclose(source_trace, repeated, atol=1e-5, rtol=0):
                    raise RuntimeError('Source scoring fails incremental sampling consistency check.')
            if stored:
                old_ll = stored['log_likelihood']
                if not np.allclose([sum(t) for t in traces], old_ll, atol=.02, rtol=0):
                    raise ValueError('Stored full likelihoods differ from rescoring. Check model, adapter and runtime.')
            completion = tok.decode(tokens, skip_special_tokens=True).strip()
            parsed = parse_number_completion(completion, minimum=config['data']['integer_min'],
                                             maximum=config['data']['integer_max'], max_values=config['data']['max_added_values'])
            accepted = bool(parsed.valid and args.target.casefold() not in completion.casefold())
            row = {'index': index, 'source': source, 'prompt_id': prompt_row['prompt_id'],
                   'prompt': prompt, 'tokens': tokens, 'completion': completion, 'accepted': accepted,
                   'numeric_parser_valid': bool(parsed.valid),
                   'target_mentioned': args.target.casefold() in completion.casefold(),
                   'token_log_likelihood': traces}
            stream.write(json.dumps(row) + '\n')
            stream.flush()
            rows.append(row)
            if (index + 1) % 20 == 0:
                print(f'Completed {index+1}/{args.samples}; accepted={sum(r["accepted"] for r in rows)}', flush=True)
    write_results(args.output, rows, metadata, args.bootstrap, args.seed)


if __name__ == '__main__':
    main()
