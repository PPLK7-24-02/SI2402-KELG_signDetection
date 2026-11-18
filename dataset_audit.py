"""Audit dataset sebelum training: python dataset_audit.py hand_sign_dataset.csv"""
import argparse
from dataset_utils import describe_dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", nargs="?", default="hand_sign_dataset.csv")
    args = parser.parse_args()
    try:
        rows, skipped, counts, sources = describe_dataset(args.dataset)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"ERROR: {exc}\n")
    print(f"DATASET: {args.dataset}\nTOTAL VALID: {len(rows)}\nSKIPPED: {skipped}")
    print(f"B: {counts['B']}\nNOT_B: {counts['NOT_B']}")
    print(f"SOURCE GROUPS: {len(sources)}")
    if counts['B'] < 30 or counts['NOT_B'] < 30:
        print("[BELUM SIAP] Kumpulkan minimal 30 sampel per kelas sebelum training.")
        print("Saran: >=100-300 NOT_B dari beberapa orang, sudut, dan video.")
        return 1
    print("[SIAP SECARA FORMAT] Masih perlu validasi pada video/orang yang berbeda.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
