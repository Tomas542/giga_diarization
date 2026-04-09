import argparse
import gc
from pathlib import Path

import gigaam
import numpy as np
import numpy.typing as npt
import pyctcdecode
import torch
import torchaudio
from sklearn.cluster import SpectralClustering

SAMPLE_RATE = 16_000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wav_path", type=Path, required=True, help="Path to .wav file or a folder with .wav files")
    parser.add_argument("--lm_model", type=str, required=True, help="Path to .gz model for pyctcdecode")
    parser.add_argument("--beam_width", type=int, default=10, help="Number of beams for lm decoding")
    parser.add_argument("--num_speakers", type=int, default=2, help="Number of speakers")
    parser.add_argument("--seed", type=int, default=42, help="Default seed for clustering")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])

    return parser.parse_args()


@torch.inference_mode()
def recognize_giga(
    ctc_model: gigaam.GigaAMASR,
    decoder: pyctcdecode.decoder.BeamSearchDecoderCTC,
    audio_path: Path,
    device: str,
    beam_width: int,
) -> pyctcdecode.decoder.OutputBeam:
    wav, sr = torchaudio.load(audio_path)
    wav = torchaudio.functional.resample(wav, sr, SAMPLE_RATE)
    wav = wav.mean(dim=0, keepdim=True).to(device)

    length = torch.full([1], wav.shape[-1], device=wav.device)
    encoded, _ = ctc_model.forward(wav, length)

    logits = ctc_model.head(encoded).squeeze().numpy()
    transcript = decoder.decode_beams(logits, beam_width=beam_width)[0]

    return transcript, wav, length


@torch.inference_mode()
def get_embedings(
    embed_model: gigaam.GigaAM,
    frames: list[tuple[str, tuple[int, int]]],
    wav: torch.Tensor,
    length: torch.Tensor,
) -> list[npt.NDArray]:

    all_embeds, _ = embed_model(wav, length)  # [ch, emb, frame]
    all_embeds = np.asarray(all_embeds.cpu(), dtype=np.float32)
    word_embeds = []

    for _, (start, end) in frames:
        word_embeds.append(all_embeds[:, :, start : end + 1].mean(axis=(0, -1)))

    return word_embeds


def cluster(vecs: list[npt.NDArray], num_spk: int, seed: int) -> npt.NDArray:
    cluster_model = SpectralClustering(num_spk, random_state=seed)
    clusters = cluster_model.fit_predict(vecs)
    return clusters


def print_diarized(frames: list[tuple[str, tuple[int, int]]], spk: npt.NDArray) -> None:
    prev_spk = -1
    curr_trans = ""
    for i in range(len(frames)):
        curr_spk = spk[i]
        if curr_spk != prev_spk:
            if prev_spk != -1:
                print(f"Speaker {prev_spk}: {curr_trans}")
            curr_trans = ""
            prev_spk = curr_spk
        curr_trans += " " + frames[i][0]


def main() -> None:
    args = parse_args()

    print("Transcription generation...", end="")
    ctc_model = gigaam.load_model("v3_ctc", device=args.device).eval()
    vocab = ctc_model.decoding.tokenizer.vocab
    decoder = pyctcdecode.build_ctcdecoder(vocab, args.lm_model, alpha=0.5, beta=1.0)
    if args.wav_path.suffix == ".wav":
        transcript, wav, length = recognize_giga(ctc_model, decoder, args.wav_path, args.device, args.beam_width)
        frame = transcript.text_frames
        one_file = True
    elif args.wav_path.suffix == "":
        pathes = args.wav_path.glob("*.wav")
        wavs = []
        lengthes = []
        frames = []
        for path in pathes:
            transcript, wav, length = recognize_giga(ctc_model, decoder, path, args.device, args.beam_width)
            wavs.append(wav)
            lengthes.append()
            frames.append(transcript.text_frames)
        one_file = False
    else:
        raise RuntimeError("Wrong path. It should be either .wav file path or a folder path with wav files")
    print("Done!")
    del ctc_model, decoder
    if args.device == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    print("Word embedding generation...", end="")
    embed_model = gigaam.load_model("v3_ssl", device=args.device).eval()
    if one_file:
        embeds = get_embedings(embed_model, frame, wav, length)
    else:
        embeds = []
        wavs = []
        lengthes = []
        frames = []
        for wav, length, frame in zip(wavs, lengthes, frames, strict=True):
            embed = get_embedings(embed_model, frame, wav, length)
            embeds.append(embed)
    print("Done!")
    del embed_model
    if args.device == "cuda":
        torch.cuda.empty_cache()
    gc.collect()

    print("Clusters generation...", end="")
    if one_file:
        spk = cluster(embeds, args.num_speakers, args.seed)
    else:
        spks = []
        for embed in embeds:
            spk = cluster(embed, args.num_speakers, args.seed)
            spks.append(spks)
    print("Done!")
    if one_file:
        print_diarized(frame, spk)
    else:
        for path, frame, spk in zip(pathes, frames, spks, strict=True):
            print("Wav:", path)
            print_diarized(frame, spk)
            print("")


if __name__ == "__main__":
    main()
