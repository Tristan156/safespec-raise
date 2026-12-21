"""CPU-only selection and reduction. Uses the repository's established formulas."""
from __future__ import annotations
from collections import defaultdict
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'repair_ablation'))
from gpu_ablation_reference import CostTable, SurvivalEstimator, _paired_summary


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def write_new(path, data):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)


def records(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def bucket(length, bounds):
    return next((b for b in bounds if length <= b), bounds[-1])


def choose_table(costs, profile, length):
    options = sorted((x for x in costs if x['profile'] == profile), key=lambda x:x['context_bucket'])
    require(bool(options), 'missing task cost table')
    return next((x for x in options if length <= x['context_bucket']), options[-1])


def select_caps(calibration, config):
    require(calibration.get('record_type') == 'calibration_state', 'expected calibration-only payload')
    require(not any(k in calibration for k in ('evaluation', 'evaluation_records', 'request')), 'evaluation data in selection payload')
    tasks = config['profiles']
    expected = {(p, f'{p}:{i}') for p in tasks for i in config['calibration_indices']}
    cal = calibration['calibration_requests']
    identities = [(r['profile'],r['request_id']) for r in cal]
    require(len(set(identities)) == len(identities) and set(identities) == expected, 'calibration IDs differ from frozen protocol')
    require(not set(config['calibration_indices']) & set(config['evaluation_indices']), 'split overlap')
    states, picks, scores = {}, {}, {}
    for profile in tasks:
        estimator = SurvivalEstimator()
        rows = [r for r in cal if r['profile'] == profile]
        for r in rows:
            for t in r['rounds']:
                if not t['target_forward']:
                    continue
                require(t['chosen_k'] == t['available'], 'calibration must verify longest available prefix')
                require(0 <= t['matched'] <= t['chosen_k'] <= config['max_k'], 'invalid calibration counts')
                estimator.update(t['chosen_k'], t['matched'], t['bucket'])
        task_scores = {0:1.0}
        for action in config['selection_actions']:
            if action == 0:
                continue
            numerator = denominator = 0.0
            for r in rows:
                table = CostTable.from_dict(choose_table(calibration['costs'],profile,r['context_length'])['costs'])
                require(set(table.depths) == set(range(config['max_k']+1)), 'incomplete measured widths')
                for t in r['rounds']:
                    if not t['target_forward']:
                        continue
                    k = min(action,t['chosen_k'])
                    numerator += table.target_ms[0] * estimator.expected_yield(k,t['bucket'])
                    denominator += table.cost(k)
            require(denominator > 0, 'no calibration forward rounds')
            task_scores[action] = numerator / denominator
        require(all(math.isfinite(v) for v in task_scores.values()), 'invalid selection score')
        picks[profile] = min(task_scores, key=lambda k:(-task_scores[k],k))
        scores[profile] = task_scores
        states[profile] = estimator.to_dict()
    return dict(selected_caps=picks,scores=scores,estimators=states,costs=calibration['costs'])


def freeze_selection(calibration_file, config, output):
    calibration = json.loads(Path(calibration_file).read_text(encoding='utf-8'))
    state = select_caps(calibration,config)
    state.update(schema='safespec.depth32_selection.v1',created_utc=utc(),
                 calibration_sha256=digest(Path(calibration_file).read_bytes()),
                 protocol_sha256=digest(json.dumps(config,sort_keys=True).encode()),
                 selection_uses='calibration only; action 0 means pure AR',
                 calibration_ids=[f"{r['profile']}/{r['request_id']}" for r in calibration['calibration_requests']])
    write_new(output,state)
    return state


def summarize(path, config, selection):
    rows = list(records(path))
    grouped = defaultdict(dict)
    expected = {(p,f'{p}:{i}') for p in config['profiles'] for i in config['evaluation_indices']}
    frozen_sha = selection.get('_file_sha256')
    for r in rows:
        require(r['record_type'] == 'request' and r['status'] == 'ok', 'incomplete/invalid evaluation row')
        require((r['profile'],r['request_id']) in expected, 'unexpected evaluation ID')
        require(r['method'] in config['methods'] and 0 <= r['repeat'] < config['repeats'], 'unexpected method or repeat')
        if frozen_sha:
            require(r['selection_sha256'] == frozen_sha, 'evaluation used another selection file')
        require(r['started_utc'] >= selection['created_utc'], 'evaluation predates frozen selection')
        key = r['profile'],r['request_id'],r['method']
        require(r['repeat'] not in grouped[key], 'duplicate repeat')
        require(r['total_seconds'] >= r['decode_seconds'] > 0, 'invalid timing')
        grouped[key][r['repeat']] = r
    require(set(grouped) == {(p,i,a) for p,i in expected for a in config['methods']}, 'missing methods or requests')
    require(all(set(v) == set(range(config['repeats'])) for v in grouped.values()), 'missing repeats')
    for p,i in expected:
        signatures = {(r['prompt_sha256'],r['input_ids_sha256'],r['context_length'])
                      for a in config['methods'] for r in grouped[p,i,a].values()}
        require(len(signatures) == 1, 'methods did not use the same input tokens')
    require(set(selection['selected_caps']) == set(config['profiles']) and
            all(a in config['selection_actions'] for a in selection['selected_caps'].values()),
            'invalid task-level selected cap')
    def runs(key,method):
        return [grouped[(*key,method)][rep] for rep in range(config['repeats'])]
    def values(key,method,field):
        return median(r[field] for r in runs(key,method))
    def arm(key,method):
        return ('ar' if selection['selected_caps'][key[0]] == 0 else 'fixed'+str(selection['selected_caps'][key[0]])) if method == 'calibrated_cap' else method
    summaries = {}
    for task in ['all',*config['profiles']]:
        keys = sorted(k for k in expected if task == 'all' or k[0] == task)
        summaries[task] = {}
        for method in [*config['methods'],'calibrated_cap']:
            result = {}
            for metric in ('decode_seconds','total_seconds'):
                pairs = [dict(profile=k[0],ar=values(k,'ar',metric),candidate=values(k,arm(k,method),metric)) for k in keys]
                stats = _paired_summary(pairs,config['bootstrap_samples'],config['seed'])
                stats['time_reduction_pct'] = 100*(1-stats['method_seconds']/stats['ar_seconds'])
                result[metric] = stats
            result['proposed_tokens'] = sum(values(k,arm(k,method),'proposed_tokens') for k in keys)
            result['target_forwards'] = sum(values(k,arm(k,method),'target_forwards') for k in keys)
            result['input_positions'] = result['target_forwards'] + result['proposed_tokens']
            result['same_as_ar_all_repeats'] = sum(all(r['tokens'] == a['tokens'] for r,a in zip(runs(k,arm(k,method)),runs(k,'ar'))) for k in keys)
            result['within_method_repeat_stable'] = sum(len({tuple(r['tokens']) for r in runs(k,arm(k,method))}) == 1 for k in keys)
            summaries[task][method] = result
    return dict(schema='safespec.depth32_summary.v1',n_requests=len(expected),n_runs=len(rows),
                selected_caps=selection['selected_caps'],by_task=summaries,
                calibration_in_request_time=False,
                calibrated_cap='task-wise composition of prespecified fixed arms, selected before evaluation',
                raw_traces_public=False)
