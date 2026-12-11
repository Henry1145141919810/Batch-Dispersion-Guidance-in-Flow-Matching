"""Download the released checkpoints and the DNA data split into the paths the code expects.

    python bdg/scripts/download_weights.py            # fetch what is missing, then verify everything
    python bdg/scripts/download_weights.py --verify   # verify only; download nothing
    python bdg/scripts/download_weights.py --only qm9 # or: --only dna

Every file is checked against a pinned md5. For the two generators these are the md5s recorded
in every result cell (`prov.gen_md5`); the others are the md5s of the files the runs loaded.
"""
import argparse
import hashlib
import os
import sys
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RELEASE = ("https://github.com/Henry1145141919810/Batch-Dispersion-Guidance-in-Flow-Matching"
           "/releases/download/v1.0/")

# (group, repository path, md5, description)
ASSETS = [
    ("qm9", "weights/fm_ema.pt", "e19ccc06cc1619ab538aaaaed15f08d6", "QM9 flow-matching generator (EMA)"),
    ("qm9", "weights/diff_ema.pt", "8a3390a693ed39ebad154b0640145acc", "QM9 VP-diffusion generator (EMA)"),
    ("qm9", "weights/f_A_mu.pt", "d3b6207ad89701f7bc3d1a1def0ae54f", "guide f_A, dipole moment"),
    ("qm9", "weights/f_A_alpha.pt", "5a955fc74bee917677c52f8644df62d7", "guide f_A, polarizability"),
    ("qm9", "weights/f_A_gap.pt", "451719538e43d6a621a69e7b81952808", "guide f_A, HOMO-LUMO gap"),
    ("qm9", "weights/f_B_mu.pt", "dfec93365e1b8294be0a0c3e8eada188", "evaluator f_B, dipole moment"),
    ("qm9", "weights/f_B_alpha.pt", "1f516ceb304970d923c27a98b4fbd16d", "evaluator f_B, polarizability"),
    ("qm9", "weights/f_B_gap.pt", "030fb8246aa44df0c70e192cec5d5392", "evaluator f_B, HOMO-LUMO gap"),
    ("dna", "bdg/dna/bundle/fm_m2_dfb500.pt", "7f59b60b68b978b380d7376bab2c6bca", "DNA simplex flow-matching generator"),
    ("dna", "bdg/dna/bundle/dfb500.npz", "6d2df4d041a9ed93ee2fc2070cd4538e", "DeepFlyBrain 500 bp train/val/test split"),
    ("dna", "bdg/dna/enhancer_gate.pt", "d2d071cb4a9757ea033732f5f8b2bdbd", "DNA enhancer-activity gate"),
]


def md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def fetch(url, dest, want):
    """Download to a .part file and move it into place only if its md5 is `want`.

    The final path therefore never holds an unverified file. Returns an error string, or None.
    """
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    try:
        with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
            while True:
                block = r.read(1 << 20)
                if not block:
                    break
                f.write(block)
    except (urllib.error.URLError, OSError) as e:
        if os.path.exists(tmp):
            os.remove(tmp)
        return f"download failed: {e}"
    got = md5(tmp)
    if got != want:
        os.remove(tmp)
        return f"downloaded file has md5 {got[:8]}, expected {want[:8]}"
    os.replace(tmp, dest)
    return None


def resolve_mismatch(path, expected, actual):
    """A file already exists at `path` but its md5 is `actual`, not the released `expected`.

    Return True to replace it with the released file, False to leave it in place.
    Policy: keep the local copy under a name that carries its own md5, then replace, so a
    run always ends on the released file and never destroys anything (safe in batch jobs).
    """
    backup = f"{path}.{actual[:8]}.local"
    os.replace(path, backup)
    print(f"kept your copy as {os.path.basename(backup)} (md5 {actual[:8]}; released {expected[:8]})")
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--verify", action="store_true", help="check files only; download nothing")
    ap.add_argument("--only", choices=["qm9", "dna"], help="restrict to one modality")
    args = ap.parse_args()

    bad = 0
    for group, rel, want, what in ASSETS:
        if args.only and group != args.only:
            continue
        path = os.path.join(ROOT, rel)
        if os.path.exists(path):
            got = md5(path)
            if got == want:
                print(f"ok       {rel}")
                continue
            if args.verify or not resolve_mismatch(path, want, got):
                print(f"MISMATCH {rel}  (md5 {got[:8]}, released {want[:8]})")
                bad += 1
                continue
        elif args.verify:
            print(f"missing  {rel}")
            bad += 1
            continue
        print(f"fetch    {rel}  ({what})")
        err = fetch(RELEASE + os.path.basename(rel), path, want)
        if err:
            print(f"FAILED   {rel}: {err}")
            bad += 1
        else:
            print(f"ok       {rel}")
    print("READY" if bad == 0 else f"{bad} file(s) missing or different")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
