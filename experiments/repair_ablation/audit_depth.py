"""Recompute depth choices on all three archived campaigns (standard library)."""
import argparse,collections,csv,gzip,hashlib,json,random,statistics
from pathlib import Path
from prefix_stop import suffix_minima,decision_table,exhaustive

HERE=Path(__file__).resolve().parent
GROUPS=('main_clean','deep_sweep','llama_layer3')

def project(path):
    """Drop tokens, prompt text, usernames and machine paths. Compare all repeats first."""
    runs=collections.defaultdict(list)
    cal=[]
    with gzip.open(path,'rt',encoding='utf8') as f:
        for z in map(json.loads,f):
            tag=z['record_type']
            if tag=='manifest':
                K=z['args']['max_k']
                assert not z['args']['online_update']
                actions=sorted(int(k[5:]) for k in z['args']['methods'].split(',') if k.startswith('fixed'))
                assert K==max(actions)
            elif tag=='calibration_request':
                cal.append(dict(task=z['profile'],id=z['request_id'],length=z['context_length'],
                    rounds=[[y['bucket'],y['chosen_k'],y['matched']] for y in z['rounds'] if y['target_forward']]))
                assert all(y['chosen_k']==y['available'] for y in z['rounds'] if y['target_forward'])
            elif tag=='calibration_state':
                st=z
            elif tag=='request' and (z['method'].startswith('fixed') or z['method'] in ('ar','cost_aware')):
                runs[z['profile'],z['request_id'],z['method']].append(z)
    clean=[]
    for (task,idx,arm),rep in sorted(runs.items()):
        baseline=runs[task,idx,'ar']
        assert {r['repeat'] for r in rep}=={0,1,2} and len(rep)==3
        assert idx not in {a['id'] for a in cal}
        assert all(x['status']=='ok' and x['tokens']==rep[0]['tokens'] and x['prompt_sha256']==baseline[0]['prompt_sha256'] for x in rep)
        def pack(x):
            return [[y['bucket'],min(y['available'],127-y['output_position']),y['chosen_k'],y['matched']] for y in x['rounds'] if y['target_forward']]
        x=rep[0]
        assert len(x['tokens'])==len(baseline[0]['tokens'])
        seq=[] if arm=='ar' else pack(x)
        if arm!='ar':
            assert all(pack(r)==seq for r in rep)
            assert len(seq)==x['target_forwards'] and sum(y[2] for y in seq)==x['proposed_tokens']
            assert sum(y[3] for y in seq)==x['matched_tokens']
            assert sum(y[3]+1 for y in seq)+sum(1 for y in x['rounds'] if not y['target_forward'])==len(x['tokens'])
        clean.append(dict(task=task,id=idx,arm=arm,context=x['calibration_bucket'],same=x['tokens']==baseline[0]['tokens'],
            n=len(x['tokens']),decode=[r['decode_seconds'] for r in rep],total=[r['total_seconds'] for r in rep],rounds=seq))
    return dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),actions=actions,costs=st['costs'],est=st['estimators'],cal=cal,records=clean)

def counts(cal):
    cs={}
    for r in cal:
        for b,k,m in r['rounds']:
            for j in range(1,min(m+1,k)+1):
                x=cs.setdefault(str(b),{}).setdefault(str(j),dict(successes=0,failures=0))
                x['successes' if j<=m else 'failures']+=1
    return cs

def q(count,b,j):
    x=count.get(str(b),{}).get(str(j),dict(successes=0,failures=0))
    return (x['successes']+1)/(x['successes']+x['failures']+2)

def score(cal,cs,costs,actions):
    """Eq. 9. Task scores use all terms even if the per-round decision is known."""
    score={0:1.}
    for a in actions:
        num=den=0.
        for req in cal:
            V,L=costs[min(x for x in costs if x>=req['length'])]
            for b,k,m in req['rounds']:
                h=min(k,a)
                p=y=1.
                for j in range(1,h+1):
                    p*=q(cs,b,j)
                    y+=p
                num+=V[0]*y
                den+=V[h]+L
        score[a]=num/den
    return min(score,key=lambda a:(-score[a],a)),score

def pct(z,u): return round(100*z/u,6) if u else None

def evaluate(data):
    K=max(data['actions'])
    summary=dict(K=K,sha256=data['sha256'],conditions={},sensitivity={})
    our_tables={}
    nchoices=scored=kept=rise_fail=0
    for task,est in data['est'].items():
        assert est['alpha']==est['beta']==1 and not est['pooled']
        cal=[r for r in data['cal'] if r['task']==task]
        assert len(cal)==8 and counts(cal)==est['counts']
        costs={}
        for row in data['costs']:
            if row['profile']!=task: continue
            cb=row['context_bucket']
            V=[row['costs']['target_ms'][str(i)] for i in range(K+1)]
            L=row['costs']['lookup_ms']
            costs[cb]=V,L
            cost=[v+L for v in V]
            tail=suffix_minima(cost)
            for b in range(2,9):
                fn=lambda j:q(est['counts'],b,j)
                table,h=decision_table(cost,fn,tail)
                reference,scores=exhaustive(cost,fn)
                assert table==reference
                first=next((i for i in range(K) if scores[i+1]>scores[i]),K)
                rise_fail+=first!=table[-1]
                our_tables[task,cb,b]=table
                key=f'{task}_{cb}_{b}'
                summary['conditions'][key]=dict(stop=h,chosen=table[-1],first_rise=first,decisions=table)
                scored+=h
                kept+=len(set(table))
                nchoices+=1
        assert len(costs)>0
        pick,values=score(cal,est['counts'],costs,data['actions'])
        drops=[]
        for i in range(len(cal)):
            subset=cal[:i]+cal[i+1:]
            pk,subvalues=score(subset,counts(subset),costs,data['actions'])
            drops.append(dict(removed=cal[i]['id'],selected=pk,score=subvalues))
        summary['sensitivity'][task]=dict(pick=pick,values=values,drops=drops,stable=sum(z['selected']==pick for z in drops))
    candidate=actual=0
    for r in data['records']:
        if r['arm']!='cost_aware': continue
        for b,d,k,m in r['rounds']:
            actual+=1
            if d: candidate+=1
            choice=our_tables[r['task'],r['context'],b][d] if d else 0
            assert k==choice
    summary.update(nconditions=nchoices,lookup_cells=(K+1)*nchoices,positive_scores=K*nchoices,
        calculated=scored,saved_pct=pct(K*nchoices-scored,K*nchoices),record_minima=kept,
        stop_before_K=sum(v['stop']<K for v in summary['conditions'].values()),first_rise_misses=rise_fail,
        forward_rounds=actual,rounds_with_choices=candidate)
    return summary

def extra(data):
    records=data['records']
    arms=['fixed8','fixed16','fixed32','cost_aware']
    ma={arm:[z for z in records if z['arm']==arm] for arm in arms}
    assert all([v['id'] for v in r]==[v['id'] for v in ma[arms[0]]] for r in ma.values())
    def summary(group):
        r=[x for z in group for x in z['rounds']]
        F=len(r)
        M=sum(x[3] for x in r)
        Q=sum(x[2] for x in r)
        N=sum(x['n'] for x in group)
        Z=N-F-M
        W=F+Q
        assert W==N-Z+Q-M
        return dict(N=N,F=F,proposed=Q,passed=M,discarded=Q-M,W=W,Z=Z,
            time=sum(statistics.median(z['decode']) for z in group),same=sum(z['same'] for z in group))
    facts={a:summary(v) for a,v in ma.items()}
    curves={}
    for task in ['both','lcc','repobench-p']:
        r=[x for z in ma['fixed32'] if task=='both' or z['task']==task for x in z['rounds']]
        curves[task]=[]
        for j in range(1,33):
            proposed=sum(k>=j for b,d,k,m in r)
            reached=sum(k>=j and m>=j-1 for b,d,k,m in r)
            good=sum(m>=j for b,d,k,m in r)
            curves[task].append(dict(position=j,proposed=proposed,reached=reached,passed=good,
                reach_pct=pct(reached,proposed),conditional_pct=pct(good,reached),contribution_pct=pct(good,proposed)))
    assert sum(x['passed'] for x in curves['both'])==facts['fixed32']['passed']
    paired=[]
    for x,y,z in zip(ma['fixed8'],ma['fixed16'],ma['fixed32']):
        a,b,c=map(lambda t:summary([t]),(x,y,z))
        paired.append(dict(id=x['id'],same8=x['same'],same16=y['same'],same32=z['same'],
            t8=a['time'],t16=b['time'],t32=c['time'],Q16=b['proposed'],Q32=c['proposed'],W16=b['W'],W32=c['W'],
            F16=b['F'],F32=c['F'],Z16=b['Z'],Z32=c['Z']))
    return dict(methods=facts,curves=curves,
        W_saved_pct=pct(facts['fixed32']['W']-facts['fixed16']['W'],facts['fixed32']['W']),
        W_lower=sum(z['W16']<z['W32'] for z in paired),Q_lower=sum(z['Q16']<z['Q32'] for z in paired),
        F_equal=sum(z['F16']==z['F32'] for z in paired),Z_equal=sum(z['Z16']==z['Z32'] for z in paired),
        trace_pairs=paired)

def test():
    rng=random.Random(42)
    for _ in range(3000):
        K=rng.randrange(0,65)
        cost=[rng.randrange(1,501)/10 for j in range(K+1)]
        prob=[rng.choice([0.,1.,rng.random()]) for j in range(K+1)]
        assert decision_table(cost,prob.__getitem__)[0]==exhaustive(cost,prob.__getitem__)[0]
    for vals,prob in [([1,2,3,4],1.),([1,1,1,1],0.),([1,5,2,2],1.)]:
        assert decision_table(vals,lambda j:prob)[0]==exhaustive(vals,lambda j:prob)[0]

def main():
    test()
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,default=HERE.parent/'results',help='directory of the three original jsonl.gz archives')
    parser.add_argument('--out',type=Path,default=HERE/'runs'/'depth_audit',help='new directory for offline summaries')
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    out={}
    for name in GROUPS:
        data=project(args.source/(name+'.jsonl.gz'))
        out[name]=evaluate(data)
        print(name,{k:v for k,v in out[name].items() if k not in ['conditions','sensitivity','sha256']})
        for task,row in out[name]['sensitivity'].items():
            print(task,'chosen',row['pick'],'delete-one',row['stable'],'/8')
        if name=='deep_sweep':
            out['details']=extra(data)
            print({k:v for k,v in out['details'].items() if k not in ['curves','trace_pairs']})
            for name2,rows in [('position_counts',out['details']['curves']['both']),('paired_counts',out['details']['trace_pairs'])]:
                with (args.out/(name2+'.csv')).open('w',encoding='utf8',newline='') as f:
                    w=csv.DictWriter(f,fieldnames=list(rows[0]))
                    w.writeheader();w.writerows(rows)
    (args.out/'depth_audit.json').write_text(json.dumps(out,indent=2,ensure_ascii=False),encoding='utf8')
if __name__=='__main__':main()
