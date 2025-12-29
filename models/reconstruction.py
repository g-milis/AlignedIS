import argparse
import os
import glob
import csv
from typing import List
import torch
import numpy as np
import torchaudio
from collections import defaultdict


def list_audio_files(audio_dir: str, exts=("wav", "mp3", "ogg", "flac")) -> List[str]:
    files = []
    for ext in exts:
        files.extend(glob.glob(os.path.join(audio_dir, f"*/*/*.{ext}")))
    return sorted(files)


def resample_if_needed(waveform: torch.Tensor, src_sr: int, dst_sr: int) -> torch.Tensor:
    if src_sr == dst_sr:
        return waveform
    return torchaudio.transforms.Resample(src_sr, dst_sr)(waveform)


def single_channel_best_match(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0 or b.size == 0:
        return 0.0
    if a.shape[0] == b.shape[0]:
        return float((a == b).mean())
    if a.shape[0] < b.shape[0]:
        a, b = b, a
    best = 0.0
    for shift in range(a.shape[0]):
        rolled = np.roll(a, shift)[: b.shape[0]]
        best = max(best, (rolled == b).mean())
    return float(best)


def per_channel_token_match(toks1: torch.LongTensor, toks2: torch.LongTensor):
    if toks1.dim() == 3:
        toks1 = toks1.squeeze(0)
    if toks2.dim() == 3:
        toks2 = toks2.squeeze(0)
    return [
        single_channel_best_match(
            toks1[ch].cpu().numpy().astype(np.int64),
            toks2[ch].cpu().numpy().astype(np.int64),
        )
        for ch in range(toks1.shape[0])
    ]


def save_tokens_txt(path: str, codes: torch.LongTensor):
    if codes.dim() == 3:
        codes = codes.squeeze(0)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for ch in range(codes.shape[0]):
            f.write(" ".join(map(str, codes[ch].tolist())) + "\n")


def run_pipeline(model_name, audio_dir, output_dir, nsamples=0):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(output_dir, exist_ok=True)
    per_channel_matches = defaultdict(list)
    csv_rows = []

    if model_name == "spiritlm":
        from models.spiritlm.model.spiritlm_model import Spiritlm
        model = Spiritlm(model_name, device=str(device))
        sample_rate = 16000

        def encode(wav):
            units = model.speech_tokenizer(wav.squeeze(0))
            ids = model.tokenizer(units).input_ids
            return torch.tensor(ids, device=device).unsqueeze(0).unsqueeze(0)

        def decode(tokens):
            units = model.tokenizer.decode(tokens.squeeze().tolist())
            wav = model.speech_decoder(units)
            return torch.from_numpy(wav).to(device).unsqueeze(0).unsqueeze(0)

    elif model_name == "speechgpt":
        from models.speechgpt import SpeechGPT
        model = SpeechGPT(model_name, device=str(device))
        sample_rate = 16000

        def encode(wav):
            units = model.s2u.from_wav(wav.squeeze(0))
            ids = model.tokenizer(units).input_ids
            return torch.tensor(ids, device=device).unsqueeze(0).unsqueeze(0)

        def decode(tokens):
            units = model.tokenizer.decode(tokens.squeeze().tolist())
            wav = model.u2s(units)
            return torch.from_numpy(wav).to(device).unsqueeze(0).unsqueeze(0)

    else:
        raise ValueError(f"Unknown model: {model_name}")

    audio_files = list_audio_files(audio_dir)
    if nsamples > 0:
        audio_files = audio_files[:nsamples]

    with torch.no_grad():
        for idx, audio_path in enumerate(audio_files):
            wav, sr = torchaudio.load(audio_path)
            if wav.shape[0] > 1:
                wav = wav.mean(dim=0, keepdim=True)
            wav = resample_if_needed(wav, sr, sample_rate)
            wav = wav.unsqueeze(0).to(device)

            orig_tokens = encode(wav)
            decoded_audio = decode(orig_tokens)
            rt_tokens = encode(decoded_audio)

            assert orig_tokens.numel() > 0
            assert rt_tokens.numel() > 0

            if abs(orig_tokens.shape[-1] - rt_tokens.shape[-1]) > 0.5 * orig_tokens.shape[-1]:
                print(
                    f"[WARN] length drift: orig={orig_tokens.shape[-1]} rt={rt_tokens.shape[-1]}"
                )

            base = os.path.splitext(os.path.basename(audio_path))[0]
            out_dir = os.path.join(output_dir, "samples", base)
            os.makedirs(out_dir, exist_ok=True)

            save_tokens_txt(os.path.join(out_dir, "orig_tokens.txt"), orig_tokens[0])
            save_tokens_txt(os.path.join(out_dir, "roundtrip_tokens.txt"), rt_tokens[0])

            rates = per_channel_token_match(orig_tokens[0], rt_tokens[0])
            mean_match = float(np.mean(rates)) if rates else 0.0

            for ch, r in enumerate(rates):
                per_channel_matches[ch].append(r)

            csv_rows.append({
                "idx": idx,
                "audio_file": os.path.basename(audio_path),
                "orig_len": orig_tokens.shape[-1],
                "rt_len": rt_tokens.shape[-1],
                "mean_match": mean_match,
                "rcc_error": 1.0 - mean_match,
                "per_channel": rates,
            })

            print(f"[{idx}] {base} mean_match={mean_match:.4f}")

    max_k = max((len(r["per_channel"]) for r in csv_rows), default=0)
    fieldnames = ["idx", "audio_file", "orig_len", "rt_len", "mean_match", "rcc_error"] + \
                 [f"tm_rate_{i}" for i in range(max_k)]

    csv_path = os.path.join(output_dir, "rcc_summary.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in csv_rows:
            row = {
                "idx": r["idx"],
                "audio_file": r["audio_file"],
                "orig_len": r["orig_len"],
                "rt_len": r["rt_len"],
                "mean_match": f"{r['mean_match']:.4f}",
                "rcc_error": f"{r['rcc_error']:.4f}",
            }
            for i in range(max_k):
                row[f"tm_rate_{i}"] = (
                    f"{r['per_channel'][i]:.4f}" if i < len(r["per_channel"]) else ""
                )
            writer.writerow(row)

    avg_path = os.path.join(output_dir, "avg_per_channel_match.txt")
    with open(avg_path, "w") as f:
        for ch in sorted(per_channel_matches):
            vals = per_channel_matches[ch]
            if vals:
                f.write(f"channel_{ch}: {np.mean(vals):.6f}\n")

    print(f"Done. CSV: {csv_path}")
    print(f"Per-channel stats: {avg_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--model", choices=["spiritlm", "speechgpt"], required=True)
    parser.add_argument("--nsamples", type=int, default=0)
    args = parser.parse_args()

    run_pipeline(
        model_name=args.model,
        audio_dir=args.audio_dir,
        output_dir=args.output_dir,
        nsamples=args.nsamples,
    )
