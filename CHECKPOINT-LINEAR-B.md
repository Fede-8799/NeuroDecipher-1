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

## Evidenza numerica

| Tensore | Indici fuori tolleranza | Errore massimo sui pesi | Differenza massima dei gradienti sugli indici |
| --- | ---: | ---: | ---: |
| conv.weight | 301 | 1.0360591e-4 | 6.3118932e-10 |
| ins_conv.weight | 474 | 6.6962093e-6 | 2.3007374e-11 |
| inventory.free_basis | 1 | 3.8463622e-6 | 3.2504843e-10 |

All'indice piatto 361917 di `conv.weight`, i gradienti dopo clipping sono
−4.4264632e-9 (distribuito) e −4.0077284e-9 (seriale). Con i momenti
inizialmente vuoti, al passo 1 la formula Adam con lr 0.005 ed epsilon 1e-8
prevede una differenza di 1.0360519e-4 prima dell'arrotondamento del peso.
La differenza misurata è 1.0360591e-4. Le norme prima del clipping sono
6.9395385 e 6.9395366 con soglia 5. La sola differenza di scala
produrrebbe una variazione massima di circa 3.4e-10 al passo 1.
Il dettaglio dei 776 indici è in `artifacts/indices-776.csv` nella copia
di lavoro. La somma canonica dei VJP e i gradienti applicati sono FP32.

Lo score riparato contiene 932715 valori identici al riferimento e la
penalità è identica (1421.61865234375). Il nuovo obiettivo si differenzia
da quello archiviato per 381774 elementi del seed score (max 4.3655746e-9).
Il seed alignment è identico. Il test del collettore rifiuta digest
dell'obiettivo errato, PID duplicato, rank errato e blocco scambiato.

Stesso bundle iniziale `f4d57ecefae0c285ba857094fb30ff47dc7b8bf0941a9056c138c4d3a1ae9658`,
stesso riferimento `167b01471d4c489ed4a735b38c4b20638de2e40d6d1a79a71cd48a3b2f1e5ca5`.
Corpus SHA-256 `0e8099cd9f02c36fc14599d9bc12836489816c0b1d17f471e723b98c978b10fa`.
Split train `8c73a693831218770805fec2ecd4c07a4d557588d6291b611afa31ca00778164`,
dev `06582f418b9e7ec16b2e95c8fe0f61f419cff5b4e21ba710e71d0514e75b3300`.
735 tipi train, 92 dev, 92 raggiungibili, 1271 candidati e 1269 forme IPA.
Runtime decoder al commit `34203021a9d0092d3efa3b1baf3bbc47fd37fd91`,
PyTorch 1.13.1 CPU, 4 thread per worker, blocchi da 8, dropout
`portable-inverted-bernoulli-v1`. Il replay conserva il protocollo di
questo pilot.

## Esito del replay

Il gate ha verificato un aggiornamento sul corpus al 100% alle tolleranze
originali (`atol=1e-6`, `rtol=1e-5`). I quattro gruppi di controlli nel
report sono vuoti. Il confronto indipendente dei pesi nel checkpoint ha
dato errore massimo 0 e zero differenze bit per bit.

I rank 0–2 di score provengono dagli artefatti del run 47682376528.
Lo score del rank 3 è stato rigenerato in locale con gli stessi input.
I VJP dei 92 blocchi sono stati rigenerati in quattro processi locali
distinti in due ondate, con 23 blocchi esclusivi ciascuno. Ogni parte è
legata al digest dell'obiettivo ricalcolato dai quattro score. Adam
riceve la somma dei VJP dei worker. Il controllo Adam indipendente usa
i gradienti seriali per il solo confronto.

[Report JSON](environment/distributed_linear_b/evidence/local-replay-47682376528.json)
e [log di verifica](environment/distributed_linear_b/evidence/local-replay-47682376528.log).
Il checkpoint locale è `replay-verified/result/checkpoint.pt`, con SHA-256
`f00cf709973da75015f16b94fd49cda7efdf52a78082b993e2b6c31a4774bd47`.
Nessun job GitHub Actions è stato avviato. La prova valida questo replay
numerico. La riproducibilità fra host diversi e il throughput end-to-end
restano da misurare.
