import numpy as np
import pandas as pd
import config as cfg


def generate_synthetic_data(seed: int | None = None) -> pd.DataFrame:
    """Generate 1000 synthetic audio-feature records (100 per genre)."""
    rng = np.random.default_rng(seed or cfg.RANDOM_SEED)

    records = []
    tid = 0
    for genre in cfg.GENRES:
        fp = cfg.GENRE_FINGERPRINTS[genre]
        for _ in range(cfg.N_SAMPLES_PER_GENRE):
            row = {"track_id": tid, "genre": genre}

            # Duration: 20–60 s, genre-dependent centre
            dur_centres = {
                "classical": 180, "jazz": 200, "metal": 240,
                "blues": 170, "country": 190, "disco": 220,
                "hiphop": 200, "pop": 210, "reggae": 200, "rock": 230,
            }
            row["duration_sec"] = max(30, rng.normal(dur_centres.get(genre, 200), 30))

            # MFCCs - 13 coefficients, genre-shifted means
            mfcc_genre_bias = {
                "classical": np.array([-5, 2, -1, 3, -2, 1, -1, 2, -1, 1, 0, -1, 1]),
                "metal":     np.array([10, -5, 6, -4, 5, -3, 4, -2, 3, -1, 2, -2, 1]),
                "jazz":      np.array([-2, 4, -3, 5, -4, 3, -2, 4, -3, 2, -1, 3, -2]),
                "blues":     np.array([0, 1, -2, 2, -1, 0, -1, 1, -2, 1, 0, -1, 0]),
                "country":   np.array([1, 0, -1, 1, -2, 1, 0, -1, 0, 1, -1, 0, 1]),
                "disco":     np.array([3, -1, 2, -1, 1, 0, 1, -1, 2, 0, 1, -1, 0]),
                "hiphop":    np.array([5, -2, 3, -2, 2, -1, 2, -1, 1, 0, 1, 0, -1]),
                "pop":       np.array([2, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0]),
                "reggae":    np.array([-1, 1, -1, 1, -1, 1, -1, 1, -1, 0, 1, -1, 0]),
                "rock":      np.array([6, -3, 4, -3, 3, -2, 3, -1, 2, 0, 1, -1, 1]),
            }
            base_mfcc = rng.normal(0, 5, 13)
            bias = mfcc_genre_bias.get(genre, np.zeros(13))
            for i, val in enumerate(base_mfcc + bias):
                row[f"mfcc_{i+1}"] = val

            # Spectral features
            row["spectral_centroid"] = rng.normal(*fp["spectral_centroid"])
            row["spectral_bandwidth"] = row["spectral_centroid"] * rng.normal(0.42, 0.05)
            row["spectral_rolloff"] = row["spectral_centroid"] * rng.normal(0.78, 0.04)
            row["spectral_contrast"] = rng.normal(*fp["spectral_contrast"])
            row["spectral_flatness"] = rng.lognormal(-2.5, 0.5)

            # Rhythm
            row["tempo"] = max(40, rng.normal(*fp["tempo"]))
            row["zero_crossing_rate"] = max(0.01, rng.normal(*fp["zero_crossing_rate"]))
            row["rms_energy"] = max(0.01, rng.normal(*fp["rms_energy"]))

            # Chroma (12 bins)
            chroma_mean = fp["chroma_base"][0]
            chroma_std_mult = 1.8 if genre == "jazz" else 1.0
            for c in range(12):
                row[f"chroma_{c+1}"] = max(0, rng.normal(
                    chroma_mean + rng.normal(0, 0.08),
                    0.12 * chroma_std_mult,
                ))

            records.append(row)
            tid += 1

    df = pd.DataFrame(records)
    df["duration_sec"] = df["duration_sec"].round(1)
    return df
