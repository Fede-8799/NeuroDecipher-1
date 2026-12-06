"""Train or resume the MIT 2019 integration on two unpaired Linear B vocabularies."""

import argparse
import fcntl
import json
import os
import sys
import tempfile
from collections import defaultdict
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import torch

from linear_b_adapter import GREEK
from linear_b_benchmark import sha
from mit2019.training import FlowTraining, Schedule


def blind_inputs(directory):
    train_path = directory / "train.json"
    vocab_path = directory / "candidate_vocabulary.json"
    sources = json.loads(train_path.read_text(encoding="utf-8"))
    candidates = json.loads(vocab_path.read_text(encoding="utf-8"))
    for forms, valid in ((sources, lambda c: 0x10000 <= ord(c) <= 0x1007F),
                         (candidates, GREEK.__contains__)):
        if (not isinstance(forms, list) or not forms
                or any(not isinstance(w, str) or not w or not all(map(valid, w)) for w in forms)
                or len(forms) != len(set(forms))):
            raise ValueError("Expected unique, nonempty, unpaired word forms in each input file")
    return sorted(sources), sorted(candidates), {
        "train_sha256": sha(train_path), "vocabulary_sha256": sha(vocab_path),
    }


def build_model(args, sources, candidates):
    from dev_misc import g
    from dev_misc.arglib import parse_args
    from dev_misc.devlib import initiate
    from dev_misc.devlib.named_tensor import patch_named_tensors, register_tensor_cls
    from dev_misc.trainlib import set_random_seeds
    from xib.aligned_corpus.char_set import CharSetFactory
    from xib.aligned_corpus.ipa_sequence import IpaSequence
    from xib.aligned_corpus.vocabulary import Vocabulary
    from xib.cfg import reg
    from xib.model.log_tensor import LogTensor
    # Import registers native runtime arguments, including vocabulary path.
    from xib.training.manager import ExtractManager  # noqa: F401
    from mit2019.native import FlowExtractModel

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    transcriptions = {word: "".join(map(GREEK.__getitem__, word)) for word in candidates}
    words_path = args.out / "greek.words"
    words_path.write_text("".join(f"grc;{word};{{{ipa}}}\n" for word, ipa in transcriptions.items()),
                          encoding="utf-8")
    native_args = [
        "mit2019", "--cfg", "FinalPgm", "--vocab_path", str(words_path),
        "--lost_lang", "lb", "--known_lang", "grc", "--input_format", "text", "--no_use_stem",
        "--min_word_length", "1", "--min_segment_length", "1", "--max_word_length", "20",
        "--alignment_band", str(args.band), "--feat_groups", "pcvd",
    ]
    # FinalPgm expects the common dev_misc arguments to be registered.
    native_log_dir = Path(tempfile.mkdtemp(prefix="native-", dir=args.out)) / "log"
    native_args += ["--log_dir", str(native_log_dir)]
    with patch.object(sys, "argv", native_args):
        initiate(reg, logger=True, log_dir=True, log_level=True, gpus=True, random_seed=True, commit_id=True)
        patch_named_tensors()
        register_tensor_cls(LogTensor)
        parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    set_random_seeds(args.seed)
    if any(len(word) > g.max_word_length for word in sources):
        raise ValueError("A Linear B input exceeds the native span length limit")
    if g.use_oracle or g.use_full_oracle or g.use_vc_oracle or g.segmented:
        raise ValueError("Oracle settings are incompatible with blind training")
    charset = CharSetFactory().get_char_set(sources, "lb", False)
    vocab = Vocabulary()
    forms = [tuple(map(str, candidate.units)) for candidate in vocab.vocab]
    aliases = defaultdict(list)
    for word, transcription in transcriptions.items():
        ipa = IpaSequence("grc", transcription)
        aliases[tuple(map(str, ipa.units))].append(word)
    if set(forms) != set(aliases):
        raise ValueError("Native IPA vocabulary filtered one or more candidate forms")
    vocab_identity = {"ipa_forms": forms, "greek_aliases": [aliases[form] for form in forms],
                      "known_charset": list(map(str, vocab.char_set))}
    sequences = [torch.tensor([charset.to_id(c) for c in word]) for word in sources]
    glyph_ids = torch.nn.utils.rnn.pad_sequence(sequences, batch_first=True)
    lengths = torch.tensor(list(map(len, sequences)))
    model = FlowExtractModel(len(charset), len(vocab.char_set), vocab,
                             args.edit_penalty, args.norm_ratio)
    return model, glyph_ids, lengths, vocab_identity, list(map(str, charset))


def prepare_model(args):
    sources, candidates, fingerprints = blind_inputs(args.blind)
    model, glyph_ids, lengths, vocabulary, charset = build_model(args, sources, candidates)
    root = Path(__file__).resolve().parents[1]
    code = [root / "linear_b_adapter.py", root / "syllabic_alignment.py", *sorted(
        path for path in (root / "mit2019").glob("*.py") if not path.name.startswith("test_"))]
    native_sources = [Path(sys.modules[name].__file__) for name in (
        "xib.model.extract_model", "xib.model.modules", "xib.cfg",
        "xib.aligned_corpus.vocabulary", "xib.aligned_corpus.ipa_sequence",
        "dev_misc.devlib.named_tensor",
    )]
    identity = dict(fingerprints, **vocabulary, source_charset=charset, source_words=sources,
                    seed=args.seed, band=args.band, threads=args.threads, norm_ratio=args.norm_ratio,
                    edit_penalty=args.edit_penalty, python=list(sys.version_info[:3]),
                    versions={name: version(name) for name in ("torch", "numpy", "ortools", "rapidfuzz")},
                    code_sha256={str(path.relative_to(root)): sha(path) for path in code},
                    native_sha256={path.name: sha(path) for path in native_sources})
    return model, glyph_ids, lengths, identity


def run(args):
    schedule = Schedule(args.rounds, args.epochs_per_round, args.final_demand, args.increment,
                        args.warmup_rounds, args.known_batch_size, args.source_chunk_size,
                        args.learning_rate, args.lag)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        checkpoint_path = args.out / "checkpoint.pt"
        if checkpoint_path.exists() != args.resume:
            raise ValueError("Use --resume with an existing checkpoint or choose a new output directory")
        model, glyph_ids, lengths, identity = prepare_model(args)

        trainer = FlowTraining(model, glyph_ids, lengths, identity["ipa_forms"], schedule, args.seed)
        if args.resume:
            saved = torch.load(checkpoint_path, map_location="cpu")
            if saved["version"] != 1 or saved["identity"] != identity:
                raise ValueError("Checkpoint version, native identity, code or inputs do not match")
            trainer.load_state_dict(saved["trainer"])

        def persist():
            temporary = checkpoint_path.with_suffix(".tmp")
            torch.save(dict(version=1, identity=identity, trainer=trainer.state_dict()), temporary)
            temporary.replace(checkpoint_path)
            summary = args.out / "status.json"
            pending = summary.with_suffix(".tmp")
            pending.write_text(json.dumps(dict(schedule=asdict(schedule), updates=trainer.updates,
                                               rounds=trainer.rounds_done, epochs=trainer.epochs_done,
                                               flow=trainer.history, checkpoint_sha256=sha(checkpoint_path)),
                                          indent=2) + "\n", encoding="utf-8")
            pending.replace(summary)

        trainer.run(persist, args.until_update)
        persist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("blind", "out"):
        parser.add_argument("--" + name, type=lambda p: Path(p).resolve(), required=True)
    for name in ("rounds", "epochs-per-round", "final-demand", "increment", "warmup-rounds", "seed"):
        parser.add_argument("--" + name, type=int, required=True)
    parser.add_argument("--threads", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--band", type=int, choices=range(1, 21), default=20)
    parser.add_argument("--edit-penalty", type=float, default=3.5)
    parser.add_argument("--norm-ratio", type=float, default=0.2)
    parser.add_argument("--source-chunk-size", type=int, default=8)
    parser.add_argument("--known-batch-size", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=5e-3)
    parser.add_argument("--lag", choices=("off", "lag1", "lag2"), default="lag2")
    parser.add_argument("--until-update", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.edit_penalty < float("inf") or not 0 <= args.norm_ratio <= 1:
        parser.error("Invalid edit penalty or residual norm ratio")
    if args.until_update is not None and args.until_update < 1:
        parser.error("--until-update must be positive")
    run(args)


if __name__ == "__main__":
    main()
