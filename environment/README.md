# NeuroDecipher — ambiente Work, Fase I-bis

## Stato
Sorgenti del pacchetto Work precedente: 79/79 hash conformi. Include corpus originali, sottomoduli, estensione Cython/C++, lock completo e wheel OR-Tools 9.3 per Linux x86_64 CPython 3.8. Non include i vecchi checkpoint né l'intero ambiente binario: occorre accesso ai repository Python/PyTorch per installarlo. Ambiente installato e verificato il 30/11/2026. I test MIT originali passano (39/39). Il trainer multi-thread mostra divergenza floating-point nel primo M-step; lo smoke ora usa un thread CPU e algoritmi deterministici, e il confronto interrotto/ripreso passa.

## 1. Installazione e controlli (Linux x86_64, CPU)
Servono uv, GCC/G++, OpenMP, spazio disco e rete. Estrarre l'intero ZIP in una directory persistente. Non modificare i sorgenti MIT, il corpus, gli iperparametri o il solver. La configurazione di smoke usa un thread CPU e algoritmi deterministici PyTorch.

```bash
bash install.sh 2>&1 | tee install.log
source .venv/bin/activate
bash test_original.sh 2>&1 | tee tests.log
bash smoke.sh 2>&1 | tee smoke.log
```
Usare `set -o pipefail` se si invocano i comandi con tee. Non passare all'addestramento se installazione, test o confronto resume falliscono. Smoke: due round da una epoca, Names completo, una esecuzione continua e una interrotta/ripresa; confronta esattamente pesi, Adam, flusso, ordine delle forme e RNG. Se emerge una divergenza, conservare i log; non aggirare il controllo. I 39 test originali sono stati eseguiti: 39 passed. Per i dettagli dell'indagine sulla divergenza, vedere `DIAGNOSTIC_REPORT.md`.

Per l’analisi della divergenza e i confronti controllati, vedere `DIAGNOSTIC_REPORT.md`. `run.py` accetta `--threads N` e `--deterministic`; quest’ultimo abilita gli algoritmi deterministici PyTorch.

Il test di capacità parallela e la valutazione lag2 sono documentati in `PHASE_I_TER_PARALLEL_EVALUATION.md`, con il log sintetico e i tempi CSV associati. Le istanze extended in corso hanno directory e checkpoint distinti.

## 2. Primo test scientifico, dopo lo smoke

```bash
.venv/bin/python run.py names --preset extended --seed 1234 --alignment lag1 --warmup-rounds 1 --save-every 5
```
150 epoche per round, 10 round, 1.500 epoche; primi round senza edit: 1 (come Work). L'incremento della domanda Names resta 228 e la domanda raggiunge 455 al terzo round. Eval dopo ogni round; il Work precedente valutava solo alla fine. Per confronto con uguale frequenza relativa di valutazione si può aggiungere un controllo separato (vedi nota sotto). Il preset extended non è la configurazione Lineare B certificata dal MIT. Conserva il reset della rete previsto dagli autori. Il codice originale usa lag1: il baseline lo conserva. Non usare il gold per tuning o selezione del seed.

Per fermare in modo controllato dopo il primo round, aggiungere `--stop-after-stage 151` al comando iniziale. E step conta come uno stage; ogni M step conta come uno stage. Riprendere con lo stesso comando (senza il limite o con un limite assoluto maggiore) e `--resume`. Dopo crash riprende dall'ultimo checkpoint atomico. Salvare la directory `runs` su storage persistente prima che l'ambiente scada. `--save-every 5` salva ogni cinque epoche M-step, dopo ciascun E-step, ai confini dei round e alla fine; se si vuole la massima granularità, omettere tale opzione (default 1). Non modificare i parametri di un run in corso. Non usare `--saved_path` upstream.

## 3. Test separati, soltanto dopo il primo risultato

```bash
# Durata: controllo breve (3×5; eval finale come Work)
.venv/bin/python run.py names --preset control --seed 1234
# Effetto del lag sillabico (variante esplicita, non sorgente originale)
.venv/bin/python run.py names --preset extended --seed 1234 --alignment lag2 --warmup-rounds 1 --save-every 5
# Effetto dell'introduzione ritardata della edit distance, separato
.venv/bin/python run.py names --preset extended --seed 1234 --alignment lag1 --warmup-rounds 5 --save-every 5
```
La variante lag2 usa la convenzione esplicita sperimentale già adottata nei precedenti test, non pretende di riprodurre il codice non pubblicato. Per isolare causalmente la durata, impostare la medesima cadenza relativa di valutazione nel controllo e nell'esteso (il controllo breve qui replica Work; le chiamate di valutazione possono consumare RNG). Non confrontare come ablation perfetta senza questo accorgimento. Ripetere con seed predefiniti 1234–1238 e riportare tutti i run (non scegliere sulla base del gold). Solo dopo valutare il corpus `linear` con il medesimo protocollo. Non avviare automaticamente tutti gli esperimenti.

## 4. Infrastruttura e risultati
`launch_resumable.py` usa gli E/M step originali e salva separatamente `resume.pt` dopo l'avanzamento del tracker. Ripristina Adam, modello, RNG, matrice di flusso e ordine delle forme, ricostruendo il tracker per numero di stage. Non usa il caricamento difettoso originale; i checkpoint nativi restano disponibili ma non sono checkpoint di ripresa affidabili. `config.json` congela iperparametri e hash; `console.log` include metriche originali e righe ND_STAGE. Lo ZIP non contiene file di ambiente già installato. L'ambiente Python locale è stato installato con le versioni bloccate; `.venv` e cache non vanno committati. La riproducibilità bitwise del trainer va accertata con smoke.sh; la sola verifica locale del helper non la dimostra. I benchmark originali restano non replicati. Conservare install.log, tests.log, smoke.log, tutti i config, console.log e checkpoint; non inviare solamente il miglior punteggio.
