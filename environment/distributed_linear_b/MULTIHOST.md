# Lineare B 100%, un aggiornamento su quattro runner

Il workflow [Linear B four-runner equivalence gate](../../.github/workflows/linear-b-multihost-gate.yml)
alloca quattro job standard `ubuntu-22.04` nello stesso tentativo. Prima di
calcolare il riferimento raccoglie tutte le impronte e richiede quattro boot
distinti e lo stesso stack numerico. Un'incompatibilità interrompe il
tentativo. Tutti e quattro gli score e i VJP sono prodotti dai rank assegnati
in quella esecuzione.

Il rank 0 calcola il riferimento seriale per il gate e costruisce l'obiettivo
globale dagli score dei quattro rank. Poi applica Adam alla somma dei quattro
VJP ordinati per blocco. Lo SHA-256 dell'archivio, il tentativo, il rank, il
boot, l'init e il digest dell'obiettivo vincolano la provenienza. Un PASS
richiede il confronto dell'intero stato aggiornato col riferimento alle
tolleranze originali (`atol=1e-6`, `rtol=1e-5`). Il controllo Adam con i
gradienti seriali resta in un processo indipendente. Il report di equivalenza
lascia le metriche di velocità end-to-end vuote.

Il controllo iniziale include vendor, modello, stepping, microcode e flag
CPU, libc, Python, NumPy, PyTorch e hash delle librerie CPU, dipendenze,
runtime decoder pinned, thread, dispatch, MKL, determinismo e una sonda
FP32 forward/backward. I runner standard possono avere fingerprint diversi.
In quel caso conservare i quattro fingerprint e l'errore come esito
diagnostico del tentativo.

## Ammissione e lancio

1. Il proprietario della Work coordinatrice riserva il gate Esperanto e
   conferma che il monitor e le altre Work non hanno avviato o prenotato
   questo pilot. Usare un solo operatore di lancio.
2. Sulle repo `Fede-8799/NeuroDecipher-1` e
   `Fede-8799/DecipherUnsegmented`, enumerare con `gh api --paginate`
   le run in `queued`, `in_progress`, `requested`, `waiting` e
   `pending`. Enumerare anche i job di ciascuna run con paginazione.
   Contare i job non conclusi, inclusi quelli in coda. Un run senza job
   ancora materializzati richiede di verificare il suo intero contingente.
   Ammettere i quattro nuovi job solo se il totale, incluso il posto
   Esperanto quando ancora da materializzare e le altre prenotazioni,
   resta al massimo dieci.
3. Ricontrollare che nessun gate multi-host o replay duplicato sia attivo o
   in coda. Sul branch `research/linear-b-finalization-replay` aggiornato
   con un fast-forward, fare un unico commit che aggiunga o aggiorni
   `environment/distributed_linear_b/MULTIHOST_START` con un identificatore
   UTC univoco e il riferimento dell'ammissione. Il push di quel solo
   commit avvia il gate. Il commit di preparazione lascia il marker assente.
4. Verificare che ci sia una sola run per lo SHA del marker e quattro job
   associati. Registrare ID della run, esito, fingerprint e report.
   Rieseguire eventualmente l'intera matrice dopo una nuova ammissione.
   Il trasporto del tentativo impone un unico insieme di quattro shard.

## Prove locali

- [Protocollo](evidence/multihost-protocol-tests.log), otto test su integrità
  ZIP, runner distinti, compatibilità numerica, provenienza e tentativo.
- [Regressione numerica](evidence/multihost-local-regression.log), un
  aggiornamento con il precedente replay locale e lo stesso SHA-256 finale.
  Questa prova usa un solo host.
- [Manifest intermedi](evidence/source-47682376528.sha256), dieci archivi
  sorgente confrontati con i digest GitHub e checkpoint del replay. Gli ZIP
  sono conservati in `artifacts/` nel checkout locale
  `linearb-finalization-work`. La nuova run rigenera i dati intermedi dal
  corpus e dal runtime pinned.

Alla verifica di ammissione del 7 dicembre, l'API paginata ha mostrato
dieci job Esperanto nel run 47647600891 e tre job Lineare B standard nel
run 47642851897, tutti in esecuzione. Nessun nuovo job ammesso.
