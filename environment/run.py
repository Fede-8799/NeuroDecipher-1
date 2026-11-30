"""Prespecified experiment runner. Always call with the isolated venv Python."""
import argparse, json, os, pathlib, subprocess, sys, hashlib
ROOT=pathlib.Path(__file__).resolve().parent
p=argparse.ArgumentParser(); p.add_argument('corpus',choices=['names','linear']); p.add_argument('--preset',choices=['smoke','control','extended'],default='extended'); p.add_argument('--seed',type=int,default=1234); p.add_argument('--alignment',choices=['lag1','lag2'],default='lag1'); p.add_argument('--warmup-rounds',type=int,choices=[1,5]); p.add_argument('--resume',action='store_true'); p.add_argument('--stop-after-stage',type=int,default=0); p.add_argument('--save-every',type=int,default=1); p.add_argument('--tag',default='main'); p.add_argument('--threads',type=int,default=2); p.add_argument('--deterministic',action='store_true',help='enable PyTorch deterministic algorithms'); p.add_argument('--dry-run',action='store_true'); a=p.parse_args()
assert a.save_every>=1 and a.threads>=1 and a.stop_after_stage>=0
assert a.tag.isalnum() or all(c.isalnum() or c in '-_' for c in a.tag)
rounds,epochs={'smoke':(2,1),'control':(3,5),'extended':(10,150)}[a.preset]
# Preserve Work's demand increment in the duration-only experiment.
total,inc,file=(455,228,'linear_b-greek.names.cog') if a.corpus=='names' else (919,919,'linear_b-greek.cog')
# Smoke with one epoch per round; evaluate at final round only to demand all Names cognates.
warm=a.warmup_rounds if a.warmup_rounds is not None else 1
assert warm<=rounds
source=ROOT/'NeuroDecipher_originale_setup/source'; corpus=source/'data'/file
cfg=dict(corpus=a.corpus,preset=a.preset,seed=a.seed,alignment=a.alignment,rounds=rounds,epochs_per_round=epochs,warmup_rounds=warm,num_cognates=total,increment=inc,threads=a.threads,interop_threads=1,deterministic=a.deterministic,save_every=a.save_every,batch_size=500,embedding=250,hidden=250,inventory=100,reg=.5,dropout=.5,lr=.005,momentum=.9,capacity=1,top_k=5,eval_interval=epochs if a.preset=='extended' else rounds*epochs,corpus_sha256=hashlib.sha256(corpus.read_bytes()).hexdigest(),source_manifest_sha256=hashlib.sha256((source.parent/'source_sha256.json').read_bytes()).hexdigest())
out=ROOT/'runs'/f'{a.corpus}-{a.preset}-{a.alignment}-w{warm}-s{a.seed}-{a.tag}'
args=[sys.executable,str(ROOT/'launch_resumable.py'),'--config','FullData','--lost_lang','linear_b','--known_lang','greek','--cog_path',str(corpus),'--num_cognates',str(total),'--inc',str(inc),'--char_emb_dim','250','--hidden_size','250','--universal_charset_size','100','--reg_hyper','0.5','--norms_or_ratios','1.0','0.2','--control_mode','relative','--momentum','0.9','--n_similar','5','--capacity','1','--num_rounds',str(rounds),'--num_epochs_per_M_step',str(epochs),'--warm_up_steps',str(warm),'--batch_size','500','--dropout','0.5','--learning_rate','0.005','--eval_interval',str(cfg['eval_interval']),'--check_interval','1','--seed',str(a.seed),'--msg',a.corpus]
if a.dry_run: print(json.dumps(cfg,indent=2)); print(args); sys.exit(0)
assert sys.version_info[:2]==(3,8),'Run with .venv/bin/python (Python 3.8)'
if a.resume:
    assert json.loads((out/'config.json').read_text())==cfg,'Configuration mismatch'
    assert (out/'resume.pt').is_file(),'Missing checkpoint'
else:
    out.mkdir(parents=True,exist_ok=False); (out/'config.json').write_text(json.dumps(cfg,indent=2))
env=os.environ.copy(); env.pop('CUDA_VISIBLE_DEVICES',None)
env.update(ND_OUTPUT=str(out),ND_RESUME=str(int(a.resume)),ND_STOP_AFTER_STAGE=str(a.stop_after_stage),ND_SAVE_EVERY=str(a.save_every),OMP_NUM_THREADS=str(a.threads),MKL_NUM_THREADS=str(a.threads),OPENBLAS_NUM_THREADS='1',TF_NUM_INTEROP_THREADS='1',TF_NUM_INTRAOP_THREADS='1',PYTHONHASHSEED='0',PYTHONUNBUFFERED='1',ND_DETERMINISTIC=str(int(a.deterministic)))
print('ND_RUN_CONFIG '+json.dumps(cfg,sort_keys=True),flush=True)
with (out/'console.log').open('a') as f:
    proc=subprocess.Popen(args,cwd=str(out),env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
    for line in proc.stdout: print(line,end='',flush=True); f.write(line); f.flush()
    sys.exit(proc.wait())
