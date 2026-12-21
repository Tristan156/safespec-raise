"""CPU-only scoring of saved tokens with the local official LongBench v1 metrics.

No target model is loaded. Ground truths and decoded text stay in the run folder.
Official metrics: https://github.com/THUDM/LongBench/tree/main/LongBench
"""
from collections import defaultdict
import argparse
import importlib.util
import importlib.metadata
import json
from pathlib import Path
from statistics import mean,median

from common import digest, records, require, utc, write_new
from gpu_ablation_reference import build_prompt


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--target',type=Path,required=True,help='matching local tokenizer only')
    p.add_argument('--data-dir',type=Path,required=True)
    p.add_argument('--metrics-file',type=Path,required=True,help='local LongBench v1 metrics.py; not v2 result.py')
    p.add_argument('--methods',default='ar,fixed8,cost_aware')
    p.add_argument('--expected-repeats',type=int,default=3)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();methods=args.methods.split(',')
    require('ar' in methods and len(set(methods))==len(methods),'include AR and distinct methods')
    require(not args.out.exists(),'choose a new output directory')
    # Import the reviewed official metric definitions from an existing local checkout.
    spec=importlib.util.spec_from_file_location('longbench_v1_metrics',args.metrics_file)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    metrics={'lcc':module.code_sim_score,'repobench-p':module.code_sim_score,
             'multi_news':module.rouge_score,'qasper':module.qa_f1_score}
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(args.target,local_files_only=True)
    grouped=defaultdict(dict);source_manifest=None
    for r in records(args.archive):
        if r.get('record_type')=='manifest':source_manifest=r
        if r.get('record_type')!='request' or r['method'] not in methods:continue
        require(r['status']=='ok' and r['profile'] in metrics,'invalid request/task')
        key=(r['profile'],r['request_id'],r['method'])
        require(r['repeat'] not in grouped[key],'duplicate repeat')
        grouped[key][r['repeat']]=r
    identities=sorted({(p,i) for p,i,a in grouped})
    require(bool(identities),'no matching saved predictions')
    require(set(grouped)=={(p,i,a) for p,i in identities for a in methods},'missing method rows')
    require(all(set(v)==set(range(args.expected_repeats)) for v in grouped.values()),'missing repetitions')
    datasets={}
    for profile in {p for p,i in identities}:
        with (args.data_dir/(profile+'.jsonl')).open(encoding='utf-8') as f:
            datasets[profile]=[json.loads(x) for x in f if x.strip()]
    args.out.mkdir(parents=True,exist_ok=False)
    scores=defaultdict(list);paired=defaultdict(list)
    with (args.out/'predictions_scored.jsonl').open('x',encoding='utf-8') as stream:
        for profile,rid in identities:
            task,index=rid.split(':');require(task==profile,'unexpected request identifier')
            sample=datasets[profile][int(index)];answers=sample['answers']
            require(isinstance(answers,list) and answers and all(isinstance(a,str) for a in answers),'missing official references')
            expected_hash=digest(build_prompt(profile,sample).encode())
            medians={}
            for method in methods:
                result=[]
                for rep,r in sorted(grouped[profile,rid,method].items()):
                    require(r['prompt_sha256']==expected_hash,'reference/prompt mismatch')
                    text=tokenizer.decode(r['tokens'],skip_special_tokens=True)
                    value=100*max(metrics[profile](text,a,all_classes=sample.get('all_classes',[])) for a in answers)
                    result.append(value)
                    same=r['tokens']==grouped[profile,rid,'ar'][rep]['tokens']
                    stream.write(json.dumps(dict(profile=profile,request_id=rid,method=method,repeat=rep,
                        score=value,same_tokens_as_ar=same,prediction=text),ensure_ascii=False,allow_nan=False)+'\n')
                medians[method]=median(result);scores[profile,method].append(medians[method])
            for method in methods:
                paired[profile,method].append(medians[method]-medians['ar'])
    versions={}
    for package in ['transformers','tokenizers','rouge','fuzzywuzzy','python-Levenshtein','jieba']:
        try:versions[package]=importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:versions[package]=None
    summary=dict(created_utc=utc(),n_unique_requests=len(identities),methods=methods,versions=versions,
        expected_repeats=args.expected_repeats,archive_sha256=digest(args.archive.read_bytes()),
        metrics_sha256=digest(args.metrics_file.read_bytes()),
        tokenizer_config_sha256=digest((args.target/'tokenizer_config.json').read_bytes()),
        reference_files_sha256={profile:digest((args.data_dir/(profile+'.jsonl')).read_bytes()) for profile in datasets},
        score_scale='0-100; within-request repeat median, then task mean',
        comparison='paired quality difference in score points relative to same-batch AR; no non-inferiority guarantee',
        source_model_type=source_manifest.get('model_type') if source_manifest else None,
        by_task={profile:{method:dict(n=len(scores[profile,method]),mean_score=mean(scores[profile,method]),
             mean_difference_from_ar=mean(paired[profile,method])) for method in methods}
             for profile in sorted({p for p,i in identities})})
    write_new(args.out/'quality_summary.json',summary)
    print(json.dumps(summary['by_task'],ensure_ascii=False,indent=2))


if __name__=='__main__':main()
