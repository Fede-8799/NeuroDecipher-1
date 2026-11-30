"""Run upstream trainer with external checkpointing. CPU reference only."""
import os, json, hashlib, sys, random, time
from pathlib import Path
import numpy as np
import torch
from checkpoint import atomic_save, load_local, rng_state, restore_rng, equal
from nd.dataset.charset import ElCharSet, MinoanCharSet, register_charset
from nd.main import parse_args
from nd.config import registry
from nd.train.manager import Manager
from nd.train.trainer import Trainer
from nd.model.trie import Trie
from nd.magic_tensor.core import MagicTensor

OUT=Path(os.environ['ND_OUTPUT']).resolve()
CONFIG=json.loads((OUT/'config.json').read_text())
FINGERPRINT=hashlib.sha256(json.dumps(CONFIG,sort_keys=True).encode()).hexdigest()
RESUME=os.environ.get('ND_RESUME')=='1'
LIMIT=int(os.environ.get('ND_STOP_AFTER_STAGE','0'))
SAVE_EVERY=int(os.environ.get('ND_SAVE_EVERY','1'))
TRACE=OUT/'diagnostics'
TRACE_ON=os.environ.get('ND_TRACE_STAGES')=='1'
torch.set_num_threads(int(CONFIG['threads']))
torch.set_num_interop_threads(int(CONFIG.get('interop_threads',1)))
if os.environ.get('ND_DETERMINISTIC')=='1':
    torch.use_deterministic_algorithms(True)
print('ND_RUNTIME_CONFIG '+json.dumps({'intra_op_threads':torch.get_num_threads(),
      'inter_op_threads':torch.get_num_interop_threads(),
      'deterministic':torch.are_deterministic_algorithms_enabled(),
      'pytorch':torch.__version__},sort_keys=True),flush=True)

# Optional diagnostic variant only. The baseline leaves Trie.analyze untouched.
if CONFIG['alignment']=='lag2':
    original_analyze=Trie.analyze
    def analyze(self, log_probs, almt_distr, words, lost_lengths):
        ret=original_analyze(self,log_probs,almt_distr,words,lost_lengths)
        pos=torch.arange(almt_distr.shape[-1],device=almt_distr.device,dtype=almt_distr.dtype)
        mean=(pos*almt_distr).sum(-1)
        prev=torch.cat([mean.new_full((mean.shape[0],2),-1),mean],dim=1)[:,:-2]
        weight=(lost_lengths.float().view(-1,1)-1-prev).clamp(0,1)
        ret.reg_loss=((mean-prev-1).square()*weight).sum()
        return ret
    Trie.analyze=analyze

class ResumableTrainer(Trainer):
    def _analyze_model_return(self, model_ret, batch):
        metrics=super()._analyze_model_return(model_ret,batch)
        for metric in metrics._metrics.values():
            value=metric.value
            if torch.is_tensor(value) and not torch.isfinite(value).all().item():
                raise FloatingPointError('Non-finite training metric: '+metric.name)
        return metrics

    def _diag_state(self, steps, boundary, stage=None, batches=None):
        if not TRACE_ON:
            return
        state={'steps':steps,'boundary':boundary,'stage':stage,
               'round_num':self.round_num,'stage_step':self.stage.step,
               'stage_name':self.stage.name,'finished':self.tracker.finished,
               'model':self.model.state_dict(),'optim':self.optimizer.state_dict(),
               'flow':self.flow.flow.tensor.detach().cpu(),
               'rows':[w.form for w in self.flow.flow.row_words],
               'cols':[w.form for w in self.flow.flow.col_words],
               'rng':rng_state(),'batches':batches or [],
               'tracker_metrics':self.tracker.metrics,
               'threads':torch.get_num_threads(),
               'deterministic':torch.are_deterministic_algorithms_enabled()}
        TRACE.mkdir(parents=True,exist_ok=True)
        atomic_save(state,TRACE/f'{steps:03d}-{boundary}.pt')

    def _M_step_kernel_loop(self, batch, update=True):
        if TRACE_ON:
            self._diag_batches.extend(list(batch.known.forms))
        return super()._M_step_kernel_loop(batch,update=update)

    def _save_resume(self, steps):
        flow=self.flow.flow
        state={'format':1,'fingerprint':FINGERPRINT,'steps':steps,
               'finished':self.tracker.finished,'model':self.model.state_dict(),
               'optim':self.optimizer.state_dict(), 'flow':flow.tensor.detach().cpu(),
               'rows':[w.form for w in flow.row_words], 'cols':[w.form for w in flow.col_words],
               'rng':rng_state()}
        atomic_save(state,OUT/'resume.pt')
        check=load_local(OUT/'resume.pt')
        if not equal(state,check):
            raise IOError('Checkpoint verification failed after atomic save')
        self._diag_state(steps,'after',self._diag_stage,self._diag_batches)
    def _restore_resume(self):
        s=load_local(OUT/'resume.pt')
        assert s['format']==1 and s['fingerprint']==FINGERPRINT,'Configuration mismatch'
        self.model.load_state_dict(s['model']); self.optimizer.load_state_dict(s['optim'])
        f=self.flow.flow
        row={w.form:w for w in f.row_words}; col={w.form:w for w in f.col_words}
        assert set(row)==set(s['rows']) and set(col)==set(s['cols'])
        self.flow.flow=MagicTensor(s['flow'],[row[x] for x in s['rows']],[col[x] for x in s['cols']])
        # The upstream tracker state does not serialise the active path. Recreate it by advancing the schedule only.
        for _ in range(s['steps']): self.tracker.update()
        assert self.tracker.finished==s['finished']
        restore_rng(s['rng'])
        return s['steps']
    def train(self,evaluator):
        if self.saved_path: raise RuntimeError('Use --resume in run.py, not upstream --saved_path')
        assert self.check_interval==1, 'Metrics must be cleared after each epoch'
        if RESUME: steps=self._restore_resume()
        else: self._init_params(); steps=0
        while not self.tracker.finished:
            stage=self.stage.name; epoch=self.epoch if stage=='M step' else None
            round_num=self.round_num
            self._diag_stage={'name':stage,'epoch':epoch,'round':round_num}
            self._diag_batches=[]
            self._diag_state(steps,'before',self._diag_stage)
            # Unmodified original E and M steps, evaluation, reset, solver, and optimizer.
            stage_started=time.perf_counter()
            self._train_loop(evaluator)
            stage_seconds=time.perf_counter()-stage_started
            steps+=1
            stop=bool(LIMIT and steps>=LIMIT)
            save_due=(stage=='E step' or (stage=='M step' and epoch % SAVE_EVERY==0)
                      or self.tracker.finished or stop)
            if save_due:
                self._save_resume(steps)
            if stage=='M step':
                print('ND_EPOCH_TIME '+json.dumps({'epoch':epoch,'round':round_num,
                      'seconds':stage_seconds,'checkpoint_saved':save_due},sort_keys=True),flush=True)
            print('ND_STAGE '+json.dumps({'step':steps,'round':round_num,'stage':stage,'epoch':epoch,'finished':self.tracker.finished}),flush=True)
            if stop and not self.tracker.finished: break
        self.tb_writer.flush(); self.tb_writer.close()

if __name__=='__main__':
    register_charset('linear_b')(MinoanCharSet); register_charset('greek')(ElCharSet)
    registry.register('FullData', [])
    Manager.trainer_cls=ResumableTrainer
    parse_args(); Manager().train()
