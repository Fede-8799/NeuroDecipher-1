# Lineare B distribuita, finalizzazione

Base Git 6bda89614bf422fb194a1f50ee7f83d290574c58, branch research/linear-b-finalization-replay.
Sorgente Actions 47682376528, tentativo 1. Replay 47705287775, job 146258333675, report 16010794183.
La prima scadenza è 2026-12-09 18:45:05 UTC. I dieci archivi sorgente sono conservati in artifacts/ e i contenuti in exchange/. Tutti gli SHA-256 sono stati verificati con i digest di Actions.

`diagnose_saved.py` ricostruisce Adam dagli shard verificando init_sha, rank, blocchi, step e numero dei worker. Con PyTorch 1.13.1 CPU riproduce esattamente i 776 errori originali e il controllo seriale bit per bit. Accumulare in FP64 lascia 775 errori. Entrambi gli optimizer partono senza momenti e finiscono a step 1. Le differenze sui gradienti FP32 dei pesi fuori tolleranza sono piccole in valore assoluto e concentrate vicino a epsilon di Adam (1e-8); nessuno dei 776 cambia segno o è esattamente zero.
Solo il rank 3 ha score differenti dal riferimento: tutti e 23 i suoi blocchi, 121992 valori, max 3.0517578125e-5. Rank 0, 1, 2 bit-identici al riferimento. Il seed score del VJP cambia; il seed alignment coincide. Modificare l'indicizzazione nell'obiettivo non elimina le differenze, né lo fa cambiare la sola somma FP32 in FP64.

Il gate richiesto è sullo stato finale con atol 1e-6, rtol 1e-5. Non sostituire i gradienti seriali nel percorso distribuito. Risultato di replay e misurazione delle prestazioni sono distinti. Nessun job avviato. Prima di ammettere job verificare paginazione sulle due repo, cap 10 e assenza duplicati Work generale.

## Ripresa

Dalla radice del checkout, con il runtime pinned configurato come in
`.github/actions/linear-b-distributed-runtime/action.yml`:

```sh
export PYTHONPATH="environment/distributed_linear_b/vendor:modern/reproduction:modern/reproduction/diagnostics:.localdeps:local-tacl/xib:local-tacl/upstream/dev_misc"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONHASHSEED=0
export PILOT_REPLAY_RUN=47682376528 PILOT_REPLAY_ATTEMPT=1
local-tacl/venv/bin/python environment/distributed_linear_b/repair_replay.py --source exchange --work nuovo-replay
```

Il rank 3 rigenerato è già in `repaired/score-3/part.pt`. In questa copia
locale `repaired` include anche i link agli altri tre score originali e al
riferimento originale. Il comando completo è stato avviato da `repaired`
verso `replay-verified`. I log sono in `replay-verified/*.log`, con log
del rank 3 in `artifacts/repaired-score-3.log`. Il gate scrive
`replay-verified/result/report.json`; controllare `verified_updates`,
i quattro elenchi di errori e l'hash del checkpoint. Se il processo viene
interrotto, controllare quali file sono arrivati prima di rifare il calcolo.

Il rank 3 rigenerato coincide bit per bit negli score. Le prove sui blocchi 0
e 69 riproducono bit per bit i VJP archiviati quando ricevono il vecchio seed.
Il test del layout, con e senza le patch named-tensor del trainer e
l'indicizzazione del flow, dà gli stessi seed bit per bit. Con questo replay
lo score e il coordinatore operano sul runtime locale compatibile con il
riferimento archiviato. Il motivo esatto della divergenza fra ambienti
hosted resta da attribuire a una libreria o a un'istruzione specifica.
