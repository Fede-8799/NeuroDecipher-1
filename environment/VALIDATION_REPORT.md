# Fase I-bis — installazione e validazione

Data: 2026-11-30 UTC. Sistema Linux x86_64, Python 3.8.20 isolato, CPU.

- Archivio: PASS, SHA-256 `8f22740c2a6f29637b276bd3c337fa24d23eff2a005067921d0f5c75ce566c89`; ZIP integro.
- Payload estratto: PASS, SHA256SUMS interamente conforme; sorgenti originali 79/79.
- Installazione: PASS; ambiente creato, pip check pulito, import di nd.main, editdistance e OR-Tools riusciti.
- Test MIT originali: PASS, 39 passed, 3 warnings in 13.40s.
- Helper checkpoint isolato: PASS, pesi, Adam e RNG CPU identici (split 4+6 rispetto a 10).
- Smoke del trainer completo: FAIL. I run continuo e ripreso terminano i due round, ma compare_resume.py fallisce con `AssertionError: Mismatch: model`. Riproducibilità bitwise non dimostrata.
- Benchmark da 1.500 epoche: non eseguito, come richiesto; smoke fallito.

Warning osservati: librerie CUDA/TensorRT assenti in runtime CPU; VisibleDeprecationWarning NumPy; OR-Tools segnala pruning e aggiunge parole durante smoke. Nessun sorgente, corpus, iperparametro o solver è stato cambiato; nessun errore è stato aggirato.

I log completi sono nella directory environment (integrity.log, install.log, tests.log, smoke.log); i due run con configurazioni e console log sono in validation-runs. I checkpoint completi sono conservati localmente nel workspace, ma non inclusi nel repository.
