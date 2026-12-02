import argparse
from pathlib import Path
import torch
from tqdm import tqdm
from miditok import REMI, TokenizerConfig

from src.data.proxy_feats import extract_proxy_features


def build_tokenizer() -> REMI:
    """Creates a clean REMI tokenizer suited for expressive solo piano."""
    config = TokenizerConfig(
        pitch_range=(21, 109),
        beat_res={(0, 4): 8, (4, 12): 4},
        num_velocities=32,
        special_tokens=["PAD", "BOS", "EOS", "MASK"],
        use_chords=False,
        use_rests=True,
        use_tempos=True,
        use_time_signatures=False,
        use_programs=False,
    )
    return REMI(config)


def tokenize_midi(tokenizer: REMI, midi_path: Path) -> list[int]:
    """Tokenizes a MIDI file and returns a flat list of integer token IDs."""
    tokens = tokenizer(midi_path)
    # MidiTok v3 returns either a single TokSequence or a list of TokSequences
    if isinstance(tokens, list):
        ids = tokens[0].ids
    else:
        ids = tokens.ids

    bos_id = tokenizer["BOS_None"]
    eos_id = tokenizer["EOS_None"]
    return [bos_id] + list(ids) + [eos_id]


def main():
    parser = argparse.ArgumentParser(description="Preprocess MAESTRO MIDI files.")
    parser.add_argument("--raw_dir", type=str, default="data/raw_maestro")
    parser.add_argument("--out_dir", type=str, default="data/processed")
    parser.add_argument("--num_voices", type=int, default=3)
    parser.add_argument("--dt", type=float, default=0.1, help="Time step in seconds")
    parser.add_argument("--max_files", type=int, default=None, help="Limit for quick testing")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    midi_files = sorted(
        list(raw_dir.rglob("*.midi")) + list(raw_dir.rglob("*.mid"))
    )
    if args.max_files:
        midi_files = midi_files[: args.max_files]

    if not midi_files:
        raise FileNotFoundError(f"No MIDI files found in {raw_dir}")

    tokenizer = build_tokenizer()
    tokenizer.save(out_dir / "tokenizer.json")

    success, failed = 0, 0
    for idx, midi_path in enumerate(tqdm(midi_files, desc="Preprocessing")):
        try:
            feats, duration = extract_proxy_features(
                midi_path, num_voices=args.num_voices, dt=args.dt
            )
            token_ids = tokenize_midi(tokenizer, midi_path)

            payload = {
                "features": torch.from_numpy(feats),          # shape: (T, F)
                "tokens": torch.tensor(token_ids, dtype=torch.long),  # shape: (L,)
                "duration": duration,
                "num_voices": args.num_voices,
                "dt": args.dt,
                "source_file": midi_path.name,
            }
            torch.save(payload, out_dir / f"sample_{idx:05d}.pt")
            success += 1
        except Exception as e:
            failed += 1
            tqdm.write(f"Skipped {midi_path.name}: {e}")

    print(f"Done. Saved {success} samples to {out_dir} ({failed} skipped).")
    print(f"Vocab size: {len(tokenizer)} | Feature dim: {3 * args.num_voices + args.num_voices * (args.num_voices - 1) // 2}")


if __name__ == "__main__":
    main()