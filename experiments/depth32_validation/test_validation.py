"""CPU checks of data separation, immutable selection and paired aggregation."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from contextlib import redirect_stdout
import io
from common import freeze_selection, select_caps, summarize
from run import load_config

try:
    import torch
except ImportError:
    torch=None


def fixture():
    cfg=load_config(False)
    cfg.update(profiles=['lcc'],calibration_indices=[0,1],evaluation_indices=[30],bootstrap_samples=0)
    times={str(k):100.0 for k in range(33)}
    times.update({'0':10.0,'8':30.0,'16':11.0,'32':80.0})
    cal=dict(record_type='calibration_state',costs=[dict(profile='lcc',context_bucket=2048,
             costs=dict(target_ms=times,lookup_ms=0.0))],calibration_requests=[
             dict(profile='lcc',request_id=f'lcc:{i}',context_length=100,
                  rounds=[dict(target_forward=True,chosen_k=32,available=32,matched=32,bucket=4)]) for i in [0,1]])
    return cfg,cal


class Checks(unittest.TestCase):
    def test_quality_cli_joins_saved_tokens_without_loading_model(self):
        from types import SimpleNamespace
        from gpu_ablation_reference import build_prompt
        from common import digest
        from score_existing import main
        class Tokenizer:
            def decode(self,tokens,skip_special_tokens=True):return 'answer'
        class AutoTokenizer:
            @staticmethod
            def from_pretrained(path,local_files_only=False):
                self.assertTrue(local_files_only)
                return Tokenizer()
        with tempfile.TemporaryDirectory() as temp,redirect_stdout(io.StringIO()):
            root=Path(temp);target=root/'tokenizer';target.mkdir()
            (target/'tokenizer_config.json').write_text('{}',encoding='utf-8')
            sample=dict(context='code',input='',answers=['answer'])
            (root/'lcc.jsonl').write_text('\n'.join(json.dumps(sample) for _ in range(31)),encoding='utf-8')
            metric=root/'metrics.py'
            metric.write_text('def code_sim_score(pred,ref,**kw): return float(pred==ref)\nrouge_score=code_sim_score\nqa_f1_score=code_sim_score\n',encoding='utf-8')
            rows=[dict(record_type='request',status='ok',profile='lcc',request_id='lcc:30',
                method=method,repeat=rep,tokens=[1],prompt_sha256=digest(build_prompt('lcc',sample).encode()))
                for method in ['ar','fixed8'] for rep in range(3)]
            archive=root/'saved.jsonl';archive.write_text('\n'.join(json.dumps(r) for r in rows),encoding='utf-8')
            argv=['score_existing.py','--archive',str(archive),'--target',str(target),'--data-dir',str(root),
                  '--metrics-file',str(metric),'--methods','ar,fixed8','--out',str(root/'out')]
            with patch('sys.argv',argv),patch.dict('sys.modules',{'transformers':SimpleNamespace(AutoTokenizer=AutoTokenizer)}):main()
            result=json.loads((root/'out/quality_summary.json').read_text())
            self.assertEqual(result['n_unique_requests'],1)
            self.assertEqual(result['by_task']['lcc']['fixed8']['mean_difference_from_ar'],0.)

    @unittest.skipIf(torch is None,'CPU executor integration needs the existing torch installation')
    def test_depth32_executor_budget_eos_and_nested_candidates(self):
        # Deterministic CPU cache/model follows the existing repair-ablation test design.
        from types import SimpleNamespace
        from gpu_ablation_engine import decode_lookup
        from gpu_ablation import audit
        class Cache:
            def __init__(self):self.tokens=[]
            def crop(self,n):self.tokens=self.tokens[:n]
            def get_seq_length(self):return len(self.tokens)
        class Model:
            def __init__(self):self.calls=[]
            def parameters(self):return iter([torch.zeros(1)])
            def __call__(self,input_ids,past_key_values=None,use_cache=True):
                cache=past_key_values if past_key_values is not None else Cache()
                ids=input_ids[0].tolist();self.calls.append(ids)
                logits=torch.zeros(1,len(ids),32)
                for i,token in enumerate(ids):
                    cache.tokens.append(token);logits[0,i,token%16+1]=1.
                return SimpleNamespace(logits=logits,past_key_values=cache)
        prompt=list(range(1,17))*5
        for budget,eos in [(1,()),(2,()),(65,()),(65,(9,))]:
            outputs={};first_candidates={}
            for cap in (0,8,16,32):
                model=Model()
                choose=(lambda available,remaining,match,c=cap:min(c,available,remaining-1)) if cap else None
                row=decode_lookup(model,prompt,max_new_tokens=budget,eos_token_ids=eos,
                                  max_k=32 if cap else 0,choose_k=choose)
                audit(row,'merged' if cap else 'ar',len(prompt),budget,eos)
                self.assertEqual(len(model.calls),row['target_forwards']+1)
                outputs[cap]=row['tokens']
                if budget==65 and not eos and cap:
                    first_candidates[cap]=row['rounds'][0]['candidate_ids']
                    self.assertEqual(row['rounds'][0]['available'],32)
                    if cap==32:self.assertEqual(len(model.calls[1]),33)
            self.assertTrue(all(tokens==outputs[0] for tokens in outputs.values()))
            if first_candidates:
                self.assertEqual(first_candidates[8],first_candidates[32][:8])
                self.assertEqual(first_candidates[16],first_candidates[32][:16])
        # Exercise the complete calibration -> immutable selection -> evaluation ->
        # reduction path with a deterministic CPU model and fixture costs only.
        from run import calibrate,evaluate
        cfg,cal=fixture()
        prompts=[dict(profile='lcc',request_id=f'lcc:{i}',split=split,ids=prompt,
                      context_length=len(prompt),prompt_sha256=str(i),input_ids_sha256='ids'+str(i))
                 for split,indices in [('calib',[0,1]),('eval',[30])] for i in indices]
        measured=dict(costs=cal['costs'][0]['costs'],target_samples_ms={},lookup_samples_ms=[])
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            out=Path(temp)
            with patch('run.measure_costs',return_value=measured),patch('run.device_snapshot',return_value={'fixture':True}):
                selected=calibrate(torch,Model(),prompts,cfg,(),out)
                evaluate(Model(),prompts,cfg,(),selected,out)
            result=json.loads((out/'summary.json').read_text())
            self.assertEqual(result['n_runs'],15)
            self.assertTrue((out/'complete.json').exists())
            self.assertEqual(result['by_task']['all']['fixed32']['same_as_ar_all_repeats'],1)

    def test_nonmonotonic_cost_selection_and_no_forced_sixteen(self):
        cfg,cal=fixture()
        self.assertEqual(select_caps(cal,cfg)['selected_caps']['lcc'],16)
        for k in range(33):cal['costs'][0]['costs']['target_ms'][str(k)]=10.
        self.assertEqual(select_caps(cal,cfg)['selected_caps']['lcc'],32)
        for k in range(1,33):cal['costs'][0]['costs']['target_ms'][str(k)]=1000.
        self.assertEqual(select_caps(cal,cfg)['selected_caps']['lcc'],0)

    def test_reject_evaluation_ids_in_calibration(self):
        cfg,cal=fixture();cal['calibration_requests'][0]['request_id']='lcc:30'
        with self.assertRaises(ValueError):select_caps(cal,cfg)

    def test_reject_duplicate_calibration_and_split_overlap(self):
        cfg,cal=fixture();cal['calibration_requests'][0]=cal['calibration_requests'][1]
        with self.assertRaises(ValueError):select_caps(cal,cfg)
        cfg,cal=fixture();cfg['evaluation_indices']=[0]
        with self.assertRaises(ValueError):select_caps(cal,cfg)

    def test_censoring_does_not_invent_suffix_failures(self):
        cfg,cal=fixture()
        for r in cal['calibration_requests']:r['rounds'][0]['matched']=1
        counts=select_caps(cal,cfg)['estimators']['lcc']['counts']['4']
        self.assertEqual(counts['1'],dict(successes=2,failures=0))
        self.assertEqual(counts['2'],dict(successes=0,failures=2))
        self.assertNotIn('3',counts)

    def test_selection_refuses_overwrite(self):
        cfg,cal=fixture()
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);p=root/'cal.json';p.write_text(json.dumps(cal),encoding='utf-8')
            frozen=freeze_selection(p,cfg,root/'frozen.json')
            self.assertEqual(frozen['selected_caps']['lcc'],16)
            with self.assertRaises(FileExistsError):freeze_selection(p,cfg,root/'frozen.json')

    def test_paired_medians_and_incomplete_run_rejection(self):
        cfg,cal=fixture();sel=select_caps(cal,cfg)
        sel.update(created_utc='2026-01-01T00:00:00+00:00',_file_sha256='frozen')
        rows=[]
        for method in cfg['methods']:
            for repeat in range(3):
                seconds=[100.,2.,3.][repeat] if method=='ar' else 1.
                rows.append(dict(record_type='request',status='ok',profile='lcc',request_id='lcc:30',
                    method=method,repeat=repeat,total_seconds=seconds+1,decode_seconds=seconds,
                    proposed_tokens=0 if method=='ar' else 1,target_forwards=3,tokens=[1,2,3],
                    started_utc='2026-01-01T00:00:01+00:00',selection_sha256='frozen',
                    prompt_sha256='same',input_ids_sha256='same_ids',context_length=100))
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'evaluation.jsonl'
            p.write_text('\n'.join(json.dumps(r) for r in rows),encoding='utf-8')
            result=summarize(p,cfg,sel)
            self.assertEqual(result['n_runs'],15)
            self.assertEqual(result['by_task']['all']['ar']['decode_seconds']['method_seconds'],3.)
            self.assertEqual(result['by_task']['all']['calibrated_cap']['decode_seconds']['method_seconds'],1.)
            rows[-1]['input_ids_sha256']='different'
            p.write_text('\n'.join(json.dumps(r) for r in rows),encoding='utf-8')
            with self.assertRaises(ValueError):summarize(p,cfg,sel)
            p.write_text('\n'.join(json.dumps(r) for r in rows[:-1]),encoding='utf-8')
            with self.assertRaises(ValueError):summarize(p,cfg,sel)


if __name__=='__main__':unittest.main()
