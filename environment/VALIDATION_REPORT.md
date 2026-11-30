# Fase I-bis — installazione e validazione

Data: 2026-11-30 UTC. Linux x86_64, CPython 3.8.20 in ambiente isolato, CPU.

- Integrità archivio e payload: PASS. ZIP SHA-256 `8f22740c2a6f29637b276bd3c337fa24d23eff2a005067921d0f5c75ce566c89`; sorgenti MIT verificati 79/79 prima delle modifiche infrastrutturali.
- Installazione: PASS; 71 dipendenze bloccate installate, `pip check` pulito e import richiesti riusciti.
- Test originali MIT: PASS, 39 passed, 3 warnings in 13.40s.
- Diagnosi resume: non era uno stato di checkpoint mancante. Il primo scarto avviene nel primo M-step su CPU multi-thread; vedi `DIAGNOSTIC_REPORT.md`.
- Controllo due run continui, multi-thread: FAIL bitwise, primo tensore differente `encoder.weight_ih_l0`; flow e RNG finali uguali.
- Due run continui, un thread: PASS bitwise.
- Due run continui, un thread e algoritmi deterministici: PASS bitwise.
- Run continuo contro interrotto/ripreso, un thread deterministico: PASS per tutti i campi del checkpoint.
- `bash smoke.sh` aggiornato: PASS. Usa un thread CPU e algoritmi deterministici PyTorch.
- Benchmark da 1.500 epoche: NON ESEGUITO.

Modificate soltanto le infrastrutture esterne `run.py`, `launch_resumable.py`, `smoke.sh` e la documentazione/manifest di integrità del pacchetto estratto. Nessun sorgente MIT, corpus, iperparametro o solver è stato modificato o sostituito. Nessuna tolleranza numerica è stata rilassata. L'ambiente virtuale già installato è rimasto in uso.
