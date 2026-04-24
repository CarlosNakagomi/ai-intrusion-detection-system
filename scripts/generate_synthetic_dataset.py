from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


N_ROWS = 5000
RANDOM_SEED = 42


def _attack_types(rng: np.random.Generator, n_rows: int) -> np.ndarray:
    attack_values = np.array(["normal", "dos", "probe", "r2l", "u2r"])
    # Slightly imbalanced but realistic traffic composition.
    attack_probs = np.array([0.78, 0.10, 0.07, 0.03, 0.02])
    return rng.choice(attack_values, size=n_rows, p=attack_probs)


def _pick(rng: np.random.Generator, values: list[str], probs: list[float]) -> str:
    return str(rng.choice(values, p=probs))


def _generate_row(rng: np.random.Generator, attack_type: str) -> dict:
    if attack_type == "normal":
        protocol_type = _pick(rng, ["tcp", "udp", "icmp"], [0.72, 0.24, 0.04])
        service = _pick(
            rng,
            ["http", "https", "dns", "smtp", "ssh", "ftp", "other"],
            [0.35, 0.20, 0.16, 0.10, 0.08, 0.06, 0.05],
        )
        flag = _pick(rng, ["SF", "S0", "REJ", "RSTO", "RSTR", "SH"], [0.88, 0.05, 0.03, 0.02, 0.01, 0.01])

        duration = float(np.clip(rng.exponential(scale=20.0), 0, 240))
        src_bytes = int(np.clip(rng.lognormal(mean=6.2, sigma=0.8), 20, 120_000))
        dst_bytes = int(np.clip(rng.lognormal(mean=6.4, sigma=0.8), 20, 140_000))
        count = int(np.clip(rng.poisson(lam=18), 1, 120))
        srv_count = int(np.clip(rng.poisson(lam=14), 1, 120))
        same_srv_rate = float(np.clip(rng.normal(loc=0.82, scale=0.10), 0, 1))
        diff_srv_rate = float(np.clip(rng.normal(loc=0.15, scale=0.08), 0, 1))
        dst_host_count = int(np.clip(rng.poisson(lam=150), 1, 255))
        dst_host_srv_count = int(np.clip(rng.poisson(lam=120), 1, 255))
        dst_host_same_srv_rate = float(np.clip(rng.normal(loc=0.80, scale=0.11), 0, 1))
        dst_host_diff_srv_rate = float(np.clip(rng.normal(loc=0.17, scale=0.09), 0, 1))
        failed_logins = int(np.clip(rng.poisson(lam=0.25), 0, 4))
        logged_in = int(rng.random() < 0.88)
        urgent = int(np.clip(rng.poisson(lam=0.01), 0, 1))
        hot = int(np.clip(rng.poisson(lam=0.20), 0, 6))
        num_compromised = int(np.clip(rng.poisson(lam=0.03), 0, 2))
        anomaly_score = float(np.clip(rng.beta(a=2.0, b=8.5), 0, 1))
    else:
        protocol_type = _pick(rng, ["tcp", "udp", "icmp"], [0.58, 0.22, 0.20])
        if attack_type == "dos":
            service = _pick(rng, ["http", "dns", "other", "ftp", "ssh"], [0.34, 0.20, 0.24, 0.12, 0.10])
            flag = _pick(rng, ["S0", "REJ", "RSTO", "RSTR", "SF", "SH"], [0.40, 0.25, 0.15, 0.10, 0.08, 0.02])
        elif attack_type == "probe":
            service = _pick(rng, ["http", "dns", "ssh", "other", "ftp"], [0.28, 0.25, 0.16, 0.21, 0.10])
            flag = _pick(rng, ["REJ", "S0", "SF", "RSTO", "RSTR", "SH"], [0.35, 0.26, 0.18, 0.10, 0.07, 0.04])
        elif attack_type == "r2l":
            service = _pick(rng, ["ssh", "ftp", "smtp", "http", "other"], [0.28, 0.23, 0.18, 0.17, 0.14])
            flag = _pick(rng, ["REJ", "SF", "S0", "RSTO", "RSTR", "SH"], [0.33, 0.25, 0.22, 0.10, 0.06, 0.04])
        else:  # u2r
            service = _pick(rng, ["ssh", "http", "ftp", "other"], [0.34, 0.24, 0.18, 0.24])
            flag = _pick(rng, ["REJ", "SF", "RSTO", "S0", "RSTR", "SH"], [0.34, 0.20, 0.16, 0.16, 0.08, 0.06])

        duration = float(np.clip(rng.exponential(scale=95.0), 0, 1_800))
        if rng.random() < 0.55:
            src_bytes = int(np.clip(rng.lognormal(mean=8.2, sigma=1.2), 5, 2_000_000))
            dst_bytes = int(np.clip(rng.lognormal(mean=4.5, sigma=1.3), 0, 300_000))
        else:
            src_bytes = int(np.clip(rng.lognormal(mean=4.5, sigma=1.3), 0, 300_000))
            dst_bytes = int(np.clip(rng.lognormal(mean=8.2, sigma=1.2), 5, 2_000_000))

        count = int(np.clip(rng.poisson(lam=65), 1, 250))
        srv_count = int(np.clip(rng.poisson(lam=55), 1, 250))
        same_srv_rate = float(np.clip(rng.normal(loc=0.45, scale=0.22), 0, 1))
        diff_srv_rate = float(np.clip(rng.normal(loc=0.55, scale=0.22), 0, 1))
        dst_host_count = int(np.clip(rng.poisson(lam=195), 1, 255))
        dst_host_srv_count = int(np.clip(rng.poisson(lam=78), 1, 255))
        dst_host_same_srv_rate = float(np.clip(rng.normal(loc=0.42, scale=0.24), 0, 1))
        dst_host_diff_srv_rate = float(np.clip(rng.normal(loc=0.58, scale=0.24), 0, 1))
        failed_logins = int(np.clip(rng.poisson(lam=3.2), 0, 15))
        logged_in = int(rng.random() < 0.32)
        urgent = int(np.clip(rng.poisson(lam=0.35), 0, 3))
        hot = int(np.clip(rng.poisson(lam=2.1), 0, 20))
        num_compromised = int(np.clip(rng.poisson(lam=1.1), 0, 15))
        anomaly_score = float(np.clip(rng.beta(a=7.5, b=2.0), 0, 1))

    return {
        "duration": round(duration, 3),
        "protocol_type": protocol_type,
        "service": service,
        "flag": flag,
        "src_bytes": src_bytes,
        "dst_bytes": dst_bytes,
        "count": count,
        "srv_count": srv_count,
        "same_srv_rate": round(same_srv_rate, 4),
        "diff_srv_rate": round(diff_srv_rate, 4),
        "dst_host_count": dst_host_count,
        "dst_host_srv_count": dst_host_srv_count,
        "dst_host_same_srv_rate": round(dst_host_same_srv_rate, 4),
        "dst_host_diff_srv_rate": round(dst_host_diff_srv_rate, 4),
        "failed_logins": failed_logins,
        "logged_in": logged_in,
        "urgent": urgent,
        "hot": hot,
        "num_compromised": num_compromised,
        "anomaly_score": round(anomaly_score, 4),
        "attack_type": attack_type,
        "label": 0 if attack_type == "normal" else 1,
    }


def generate_synthetic_dataset(n_rows: int = N_ROWS, seed: int = RANDOM_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    attacks = _attack_types(rng, n_rows)
    rows = [_generate_row(rng, attack_type) for attack_type in attacks]
    return pd.DataFrame(rows)


def main() -> None:
    output_path = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "processed"
        / "synthetic_intrusion_detection.csv"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = generate_synthetic_dataset()
    df.to_csv(output_path, index=False)

    print("Synthetic dataset generated successfully.")
    print(f"Output: {output_path}")
    print(f"Shape: {df.shape}")
    print("Label distribution:")
    print(df["label"].value_counts().sort_index())
    print("Attack type distribution:")
    print(df["attack_type"].value_counts())


if __name__ == "__main__":
    main()
