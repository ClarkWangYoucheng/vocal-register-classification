"""Audio feature extraction utilities."""

from pathlib import Path

import librosa
import numpy as np


def extract_features(audio_path: str | Path, sample_rate: int = 16_000) -> dict[str, float]:
    """Return simple summary features for one monophonic audio file."""
    audio, _ = librosa.load(audio_path, sr=sample_rate, mono=True)
    if audio.size == 0:
        raise ValueError(f"Audio file is empty: {audio_path}")

    f0, _, _ = librosa.pyin(audio, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C7"), sr=sample_rate)
    voiced_f0 = f0[~np.isnan(f0)]
    mfcc = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=13)

    return {
        "duration_seconds": float(len(audio) / sample_rate),
        "f0_mean_hz": float(np.mean(voiced_f0)) if voiced_f0.size else float("nan"),
        "f0_std_hz": float(np.std(voiced_f0)) if voiced_f0.size else float("nan"),
        "rms_mean": float(np.mean(librosa.feature.rms(y=audio))),
        "spectral_centroid_mean_hz": float(np.mean(librosa.feature.spectral_centroid(y=audio, sr=sample_rate))),
        **{f"mfcc_{i + 1}_mean": float(value) for i, value in enumerate(np.mean(mfcc, axis=1))},
    }
