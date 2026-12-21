"""Lab-only Llama depth-32 validation; --help and --stage summarize need no GPU.

Execution/prompt/cost conventions reuse experiments/repair_ablation and the
MIT-licensed lookup_bench.py at 68e10494867d20909fde1e33e62e38f1f6b9a2f7.
No learned router, model download, or split/merged re-ablation is introduced.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
import gc
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
from statistics import median
import subprocess
import sys
import time

from common import (HERE, CostTable, SurvivalEstimator, bucket, choose_table,
                    digest, freeze_selection, require, summarize, utc, write_new)
from gpu_ablation_reference import CostAwarePolicy, build_prompt


def version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def device_snapshot():
    try:
        result=subprocess.run(['nvidia-smi','--query-gpu=timestamp,name,uuid,utilization.gpu,memory.used,clocks.sm,pstate',
                               '--format=csv,noheader'],capture_output=True,text=True,timeout=8)
        return dict(returncode=result.returncode,stdout=result.stdout,stderr=result.stderr,
                    cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))
    except (OSError,subprocess.TimeoutExpired) as exc:
        return dict(unavailable=type(exc).__name__,cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))


def load_config(smoke):
    cfg = json.loads((HERE/'protocol.json').read_text(encoding='utf-8'))
    if smoke:
        cfg.update(calibration_indices=cfg['calibration_indices'][:2],
                   evaluation_indices=cfg['evaluation_indices'][:1],
                   calibration_warmup=1,calibration_repeats=2,repeats=1,bootstrap_samples=0)
    cfg['smoke_only'] = bool(smoke)
    return cfg


def load_prompts(data_dir, tokenizer, cfg):
    result = []
    for profile in cfg['profiles']:
        path = data_dir/(profile+'.jsonl')
        with path.open(encoding='utf-8') as stream:
            samples = [json.loads(s) for s in stream if s.strip()]
        require(len(samples) > max(cfg['evaluation_indices']), 'insufficient LongBench rows: '+profile)
        for split,indices in [('calib',cfg['calibration_indices']),('eval',cfg['evaluation_indices'])]:
            for i in indices:
                prompt = build_prompt(profile,samples[i])
                ids = tokenizer(prompt,truncation=True,max_length=cfg['max_input'])['input_ids']
                require(bool(ids), 'empty tokenized prompt')
                result.append(dict(profile=profile,request_id=f'{profile}:{i}',split=split,ids=ids,
                                   context_length=len(ids),prompt_sha256=digest(prompt.encode()),
                                   input_ids_sha256=digest(json.dumps(ids).encode())))
    hashes = {k:{r['prompt_sha256'] for r in result if r['split']==k} for k in ['calib','eval']}
    require(not hashes['calib'] & hashes['eval'], 'calibration/evaluation prompt overlap')
    archive = HERE.parent/'results/llama_layer3.jsonl.gz'
    if archive.exists():
        from common import records
        old = {(r['profile'],r['request_id']):r for r in records(archive)
               if r['record_type']=='request' and r['method']=='ar' and r['repeat']==0}
        for r in result:
            if r['split'] != 'eval':
                continue
            x = old[(r['profile'],r['request_id'])]
            require(r['prompt_sha256'] == x['prompt_sha256'], 'prompt differs from old Llama campaign')
            require(r['context_length'] == x['context_length'], 'tokenizer length differs from old Llama campaign')
    return result


def sync(torch,model):
    torch.cuda.synchronize(next(model.parameters()).device)


def measure_costs(torch,model,ids,cfg):
    """Same prefilled-forward/argmax/readback/crop scope as archived lookup bench."""
    from gpu_ablation_engine import SuffixIndex, _crop_cache
    device = next(model.parameters()).device
    times,raw = {},{}
    with torch.inference_mode():
        prompt = torch.tensor([ids],device=device,dtype=torch.long)
        out = model(input_ids=prompt,use_cache=True)
        cache = out.past_key_values
        root = int(out.logits[0,-1].argmax().item())
        del out
        for k in range(cfg['max_k']+1):
            block = torch.tensor([[root]*(k+1)],device=device,dtype=torch.long)
            samples = []
            for rep in range(cfg['calibration_warmup']+cfg['calibration_repeats']):
                _crop_cache(cache,len(ids));sync(torch,model);start=time.perf_counter()
                out = model(input_ids=block,past_key_values=cache,use_cache=True)
                out.logits[0].argmax(dim=-1).cpu().tolist()
                cache=out.past_key_values;del out
                _crop_cache(cache,len(ids)+1);sync(torch,model)
                elapsed=(time.perf_counter()-start)*1000
                if rep >= cfg['calibration_warmup']:
                    samples.append(elapsed)
            raw[k]=samples;times[k]=median(samples)
    index=SuffixIndex(ids+[root],cfg['min_match'],cfg['max_match'])
    lookup=[]
    for rep in range(cfg['calibration_warmup']+cfg['calibration_repeats']):
        start=time.perf_counter();index.propose(cfg['max_k']);elapsed=(time.perf_counter()-start)*1000
        if rep >= cfg['calibration_warmup']:
            lookup.append(elapsed)
    del cache,prompt,block
    return dict(costs=dict(target_ms=times,lookup_ms=median(lookup)),
                target_samples_ms=raw,lookup_samples_ms=lookup,
                scope='prefilled_forward_argmax_readback_crop_plus_lookup')


def execute(model,prompt,cfg,eos,method,selection=None):
    from gpu_ablation_engine import decode_lookup
    from gpu_ablation import audit
    policy = None
    if method.startswith('fixed'):
        cap=int(method[5:])
        policy=lambda available,remaining,match:min(cap,available,remaining-1)
    elif method == 'cost_aware':
        c=choose_table(selection['costs'],prompt['profile'],prompt['context_length'])
        est=SurvivalEstimator.from_dict(selection['estimators'][prompt['profile']])
        policy=CostAwarePolicy(CostTable.from_dict(c['costs']),est).choose
    elif method not in ('ar','calibration'):
        raise ValueError('unknown method')
    # Retrieve one longest candidate at 32, regardless of fixed verification cap.
    row=decode_lookup(model,prompt['ids'],max_new_tokens=cfg['max_new_tokens'],
                      eos_token_ids=eos,max_k=0 if method=='ar' else cfg['max_k'],
                      choose_k=policy,min_match=cfg['min_match'],max_match=cfg['max_match'],
                      record_rounds=True,split_repair=False)
    audit(row,'ar' if method=='ar' else 'merged',len(prompt['ids']),cfg['max_new_tokens'],eos)
    return row


def calibrate(torch,model,prompts,cfg,eos,out):
    rows=[r for r in prompts if r['split']=='calib']
    grouped=defaultdict(list)
    for r in rows:
        grouped[r['profile'],bucket(r['context_length'],cfg['context_buckets'])].append(r)
    costs=[];start=time.perf_counter()
    for (profile,cb),group in sorted(grouped.items()):
        representative=sorted(group,key=lambda r:(r['context_length'],r['request_id']))[len(group)//2]
        measured=measure_costs(torch,model,representative['ids'],cfg)
        costs.append(dict(profile=profile,context_bucket=cb,representative_id=representative['request_id'],
                          context_length=representative['context_length'],**measured))
        print('calibrated costs',profile,cb,flush=True)
    cal=[]
    for r in rows:
        result=execute(model,r,cfg,eos,'calibration')
        cal.append(dict(profile=r['profile'],request_id=r['request_id'],context_length=r['context_length'],
                        prompt_sha256=r['prompt_sha256'],**result))
        print('calibrated acceptance',r['request_id'],flush=True)
    state=dict(record_type='calibration_state',created_utc=utc(),costs=costs,
               calibration_requests=cal,wall_seconds=time.perf_counter()-start)
    write_new(out/'calibration.json',state)
    selection=freeze_selection(out/'calibration.json',cfg,out/'selection_frozen.json')
    print('FROZEN BEFORE EVALUATION:',selection['selected_caps'],flush=True)
    return selection


def evaluate(model,prompts,cfg,eos,selection,out):
    expected=digest((out/'selection_frozen.json').read_bytes())
    require(digest((out/'calibration.json').read_bytes())==selection['calibration_sha256'],'calibration file changed')
    require(digest(json.dumps(cfg,sort_keys=True).encode())==selection['protocol_sha256'],'protocol changed after selection')
    # All methods warm up using calibration prompts, not evaluation requests.
    for profile in cfg['profiles']:
        p=next(r for r in prompts if r['profile']==profile and r['split']=='calib')
        for method in cfg['methods']:
            execute(model,p,cfg,eos,method,selection)
    write_new(out/'device_before_evaluation.json',device_snapshot())
    with (out/'evaluation.jsonl').open('x',encoding='utf-8') as stream:
        requests=[r for r in prompts if r['split']=='eval']
        for rep in range(cfg['repeats']):
            ordered=list(enumerate(requests));random.Random(cfg['seed']+rep).shuffle(ordered)
            for index,p in ordered:
                methods=cfg['methods'][:];random.Random(cfg['seed']+index).shuffle(methods)
                shift=rep%len(methods);methods=methods[shift:]+methods[:shift]
                for order_index,method in enumerate(methods):
                    started=utc();row=execute(model,p,cfg,eos,method,selection)
                    record=dict(record_type='request',status='ok',profile=p['profile'],request_id=p['request_id'],
                                method=method,repeat=rep,order_index=order_index,method_order=methods,
                                prompt_sha256=p['prompt_sha256'],input_ids_sha256=p['input_ids_sha256'],
                                context_length=p['context_length'],started_utc=started,finished_utc=utc(),
                                selection_sha256=expected,**row)
                    stream.write(json.dumps(record,allow_nan=False)+'\n');stream.flush()
                    print(rep,p['request_id'],method,round(row['total_seconds'],4),flush=True)
                require(digest((out/'selection_frozen.json').read_bytes())==expected,'frozen selection changed')
    selection['_file_sha256']=expected
    write_new(out/'device_after_evaluation.json',device_snapshot())
    result=summarize(out/'evaluation.jsonl',cfg,selection)
    result['smoke_only']=cfg['smoke_only']
    write_new(out/'summary.json',result)
    write_report(result,out/'report.md')
    write_new(out/'complete.json',dict(completed_utc=utc(),n_runs=result['n_runs'],
               evaluation_sha256=digest((out/'evaluation.jsonl').read_bytes()),selection_sha256=expected))


def write_report(summary,path):
    text=['# Llama长候选验证结果','',f"smoke_only={summary['smoke_only']}；请求数={summary['n_requests']}；方法运行数={summary['n_runs']}",'',
          '标定选择：'+json.dumps(summary['selected_caps'],ensure_ascii=False),'',
          '|任务|方法|解码/s|请求/s|请求耗时降幅/%（对AR）|送验数|输入位置|与AR一致请求|','|---|---|---:|---:|---:|---:|---:|---:|']
    for task,methods in summary['by_task'].items():
        for name,s in methods.items():
            text.append(f"|{task}|{name}|{s['decode_seconds']['method_seconds']:.4f}|{s['total_seconds']['method_seconds']:.4f}|{s['total_seconds']['time_reduction_pct']:.2f}|{s['proposed_tokens']}|{s['input_positions']}|{s['same_as_ar_all_repeats']}|")
    text+=['','calibrated_cap按评估前冻结的任务级选择组合固定策略；不是事后挑选最快方法。',
           '不预设选16；送验/输入位置削减不等于同幅度时间或能耗削减。原始词元与轨迹保留在服务器。']
    with Path(path).open('x',encoding='utf-8') as f:
        f.write('\n'.join(text)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target',type=Path)
    parser.add_argument('--data-dir',type=Path)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--stage',choices=['all','calibrate','evaluate','summarize'],default='all')
    parser.add_argument('--smoke',action='store_true',help='separate pilot directory; not formal evidence')
    args=parser.parse_args();cfg=load_config(args.smoke)
    if args.stage=='summarize':
        actual=json.loads((args.out/'protocol_used.json').read_text(encoding='utf-8'))
        sel=json.loads((args.out/'selection_frozen.json').read_text(encoding='utf-8'))
        sel['_file_sha256']=digest((args.out/'selection_frozen.json').read_bytes())
        complete=json.loads((args.out/'complete.json').read_text(encoding='utf-8'))
        require(complete['selection_sha256']==sel['_file_sha256'],'selection hash differs from completed run')
        require(complete['evaluation_sha256']==digest((args.out/'evaluation.jsonl').read_bytes()),'evaluation file differs from completed run')
        from common import records
        from gpu_ablation import audit
        manifest_file=args.out/'manifest_evaluate.json'
        if not manifest_file.exists():manifest_file=args.out/'manifest.json'
        eos=json.loads(manifest_file.read_text(encoding='utf-8'))['eos']
        for row in records(args.out/'evaluation.jsonl'):
            audit(row,'ar' if row['method']=='ar' else 'merged',row['context_length'],actual['max_new_tokens'],eos)
        result=summarize(args.out/'evaluation.jsonl',actual,sel);result['smoke_only']=actual['smoke_only']
        write_new(args.out/'summary_recomputed.json',result)
        require(result==json.loads((args.out/'summary.json').read_text(encoding='utf-8')),'recomputed summary differs')
        print(json.dumps(result['selected_caps']),result['n_runs']);return
    require(args.target is not None and args.data_dir is not None,'GPU stages require --target and --data-dir')
    # Never load or download a model until CLI/config/output checks have passed.
    if args.stage in ('all','calibrate'):
        args.out.mkdir(parents=True,exist_ok=False)
        write_new(args.out/'protocol_used.json',cfg)
    else:
        require(not (args.out/'evaluation.jsonl').exists(),'evaluation already started; use a new run directory after investigating failures')
        require(json.loads((args.out/'protocol_used.json').read_text(encoding='utf-8'))==cfg,'run/protocol mismatch')
    import torch
    import transformers
    require(torch.cuda.is_available(),'CUDA is required; do not run GPU stages on the authoring computer')
    torch.manual_seed(cfg['seed']);random.seed(cfg['seed'])
    tokenizer=transformers.AutoTokenizer.from_pretrained(args.target,local_files_only=True)
    prompts=load_prompts(args.data_dir,tokenizer,cfg)
    model=transformers.AutoModelForCausalLM.from_pretrained(args.target,dtype=torch.float16,
             local_files_only=True,attn_implementation=cfg['attn_implementation']).to('cuda').eval()
    for key,value in cfg['target_architecture'].items():
        require(getattr(model.config,key)==value,'expected Llama-3.1-8B architecture: '+key)
    raw_eos=model.generation_config.eos_token_id
    if raw_eos is None:raw_eos=tokenizer.eos_token_id
    eos=() if raw_eos is None else tuple(raw_eos if isinstance(raw_eos,(list,tuple)) else [raw_eos])
    try:
        head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=HERE,text=True).strip()
    except (OSError,subprocess.CalledProcessError):head=None
    manifest=dict(schema='safespec.depth32_manifest.v1',created_utc=utc(),stage=args.stage,
                  target_path=str(args.target.resolve()),model_config_sha256=digest((args.target/'config.json').read_bytes()),
                  python=platform.python_version(),torch=torch.__version__,transformers=transformers.__version__,
                  cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),git_commit=head,eos=list(eos),
                  device_snapshot=device_snapshot(),
                  protocol=cfg,prompts=[{k:v for k,v in r.items() if k!='ids'} for r in prompts],
                  source_sha256={p.name:digest(p.read_bytes()) for p in list(HERE.glob('*.py'))+list((HERE.parent/'repair_ablation').glob('gpu_ablation*.py'))})
    write_new(args.out/('manifest_evaluate.json' if args.stage=='evaluate' else 'manifest.json'),manifest)
    if args.stage in ('all','calibrate'):
        selection=calibrate(torch,model,prompts,cfg,eos,args.out)
    else:
        selection=json.loads((args.out/'selection_frozen.json').read_text(encoding='utf-8'))
        previous=json.loads((args.out/'manifest.json').read_text(encoding='utf-8'))
        for field in ['target_path','model_config_sha256','torch','transformers','source_sha256','eos','prompts']:
            require(previous[field]==manifest[field],'calibration/evaluation environment changed: '+field)
    if args.stage in ('all','evaluate'):
        evaluate(model,prompts,cfg,eos,selection,args.out)
    del model;gc.collect()


if __name__=='__main__':
    main()
