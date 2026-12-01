"""Diagnostic only; original MIT sources, solver and corpora remain read-only."""
import argparse, hashlib, json, os, pathlib, random, subprocess, sys
ROOT=pathlib.Path(__file__).resolve().parent
FULL=ROOT/'NeuroDecipher_originale_setup/source/data/linear_b-greek.names.cog'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def split():
    header,*rows=FULL.read_text(encoding='utf8').splitlines()
    rows=[r for r in rows if r.strip()]
    assert len(rows)==919 and len({r.split('\t')[0] for r in rows})==919
    paired=[r for r in rows if r.split('\t')[1]!='_']
    unpaired=[r for r in rows if r.split('\t')[1]=='_']
    assert len(paired)==455 and len(unpaired)==464
    rng=random.Random(20261130)
    chosen=rng.sample(paired,46)+rng.sample(unpaired,46)
    selected=set(chosen)
    sample=[r for r in rows if r in selected]
    return header,sample,{r.split('\t')[0] for r in sample}
def arguments(corpus,total,inc,seed):
    return ['--config','FullData','--lost_lang','linear_b','--known_lang','greek',
      '--cog_path',str(corpus),'--num_cognates',str(total),'--inc',str(inc),
      '--char_emb_dim','250','--hidden_size','250','--universal_charset_size','100',
      '--reg_hyper','0.5','--norms_or_ratios','1.0','0.2','--control_mode','relative',
      '--momentum','0.9','--n_similar','5','--capacity','1','--num_rounds','10',
      '--num_epochs_per_M_step','150','--warm_up_steps','5','--batch_size','500',
      '--dropout','0.5','--learning_rate','0.005','--eval_interval','150',
      '--check_interval','1','--seed',str(seed),'--msg','diagnostic']
def evaluate():
    # Separate process so evaluation cannot perturb training RNG.
    import torch
    from launch_resumable import register_charset, MinoanCharSet, ElCharSet, registry, parse_args, Manager
    from checkpoint import load_local
    from nd.dataset.vocab import is_cognate, has_cognate
    register_charset('linear_b')(MinoanCharSet)
    register_charset('greek')(ElCharSet)
    registry.register('FullData', [])
    parse_args()
    m=Manager()
    out=pathlib.Path(os.environ['ND_OUTPUT'])
    ck=load_local(out/'resume.pt')
    m.model.load_state_dict(ck['model'])
    m.model.eval()
    _,_,sample_lost=split()
    results=[]
    for label,loader in [('all_lost',m.train_data_loader),('upstream_cognate_only',m.eval_data_loader)]:
        batch=loader.entire_batch
        eligible=[w for w in batch.lost.words if has_cognate(w,'greek')]
        assert len(eligible)==455
        for mode,edit in [('mle',False),('flow',False),('flow',True)]:
            with torch.no_grad():
                r=m.model(batch,mode=mode,edit=edit,num_cognates=455,capacity=1)
            t=r.valid_log_probs if mode=='mle' else r.flow
            preds=t.get_best(nonzero=(mode=='flow'))
            hits=[w for w,k in preds.items() if is_cognate(w,k)]
            heldout=[w for w in eligible if w.form not in sample_lost]
            metric=dict(stage=ck['steps'],scope=label,mode=mode,edit=edit,
                correct=len(hits),denominator=455,assigned=len(preds),
                eligible_heldout=len(heldout),
                correct_heldout=sum(w.form not in sample_lost for w in hits),
                solver_cost=int(r.cost) if mode=='flow' else None)
            print('ND_FULL_EVAL '+json.dumps(metric,sort_keys=True),flush=True)
            results.append(metric)
    with (out/'full_eval.jsonl').open('a') as f:
        for metric in results: f.write(json.dumps(metric,sort_keys=True)+'\n')
    m.trainer.tb_writer.close()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--arm',choices=['full','subset'],required=True)
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--threads',type=int,choices=[2,4],default=4)
    a=p.parse_args()
    header,sample,_=split()
    out=ROOT/'diagnostic'/f'{a.arm}-s{a.seed}'
    total,inc=(455,50) if a.arm=='full' else (46,5)
    corpus=FULL if a.arm=='full' else out/'subset.cog'
    cfg=dict(arm=a.arm,seed=a.seed,alignment='lag2',rounds=10,epochs_per_round=150,
       warmup_rounds=5,num_cognates=total,increment=inc,threads=a.threads,interop_threads=1,
       deterministic=True,save_every=5,batch_size=500,embedding=250,hidden=250,
       inventory=100,reg=.5,dropout=.5,lr=.005,momentum=.9,capacity=1,top_k=5,
       eval_interval=150,full_corpus_sha256=sha(FULL),split_seed=20261130,
       source_manifest_sha256=sha(FULL.parents[2]/'source_sha256.json'),
       planned_pilot_rounds=2)
    if a.dry_run:
        print(json.dumps(cfg,indent=2)); print('subset rows:',len(sample)); return
    assert sys.version_info[:2]==(3,8)
    out.mkdir(parents=True,exist_ok=False)
    if a.arm=='subset': corpus.write_text(header+'\n'+'\n'.join(sample)+'\n',encoding='utf8')
    cfg['corpus_sha256']=sha(corpus)
    (out/'config.json').write_text(json.dumps(cfg,indent=2))
    env=os.environ.copy()
    env.pop('CUDA_VISIBLE_DEVICES',None)
    env.update(ND_OUTPUT=str(out),ND_RESUME='0',ND_SAVE_EVERY='5',
       OMP_NUM_THREADS=str(a.threads),MKL_NUM_THREADS=str(a.threads),OPENBLAS_NUM_THREADS='1',
       TF_NUM_INTEROP_THREADS='1',TF_NUM_INTRAOP_THREADS='1',PYTHONHASHSEED='0',
       PYTHONUNBUFFERED='1',ND_DETERMINISTIC='1')
    def execute(command,location,log):
        with log.open('a') as f:
            with subprocess.Popen(command,cwd=str(location),env=env,stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT,text=True,bufsize=1) as proc:
                for line in proc.stdout:
                    print(line,end='',flush=True); f.write(line); f.flush()
                if proc.wait(): raise subprocess.CalledProcessError(proc.returncode,command)
    for r in (1,2):
        env.update(ND_RESUME=str(int(r>1)),ND_STOP_AFTER_STAGE=str(151*r))
        execute([sys.executable,str(ROOT/'launch_resumable.py')]+arguments(corpus,total,inc,a.seed),out,out/'console.log')
        # A separate working directory keeps upstream logger outputs apart.
        ev=out/f'evaluation-round-{r}'; ev.mkdir()
        execute([sys.executable,str(pathlib.Path(__file__).resolve()),'evaluate']+
                arguments(FULL,455,50,a.seed),ev,out/'evaluation.log')
        (out/'CHECKPOINT.sha256').write_text(
            ''.join(sha(out/n)+'  '+n+'\n' for n in ('resume.pt','config.json','full_eval.jsonl')))
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='evaluate':
        del sys.argv[1]; evaluate()
    else: main()
