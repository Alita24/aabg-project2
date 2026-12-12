import pandas as pd
import gzip
import mmh3, os, sys, time
from sys import argv
SCALE = 1000
MAX_HASH = 2**32 // SCALE
K = 21

def log(msg):
    print(msg, file=sys.stderr, flush=True)   # postęp na stderr, od razu widoczny

def read_csv(file_path, train=False, delimiter="\t"):
    data = pd.read_csv(file_path, header=0, delimiter=delimiter)
    if train:
        return data.iloc[:, 0:2]
    else:
        return data.iloc[:, 0]

def read_fasta(path):
    with gzip.open(path, "rb") as f:          # bytes, nie str
        header, seqs = None, []
        for line in f:
            line = line.rstrip()
            if not line:
                continue
            if line[:1] == b">":              # w bytes line[0] to int, więc porównujemy wycinek
                if header is not None:
                    yield header, b"".join(seqs)
                header, seqs = line[1:], []
            else:
                seqs.append(line)
        if header is not None:
            yield header, b"".join(seqs)

COMP = bytes.maketrans(b"ACGT", b"TGCA")   # A<->T, C<->G

def sketching(seq, k, sketch):
    rc = seq.translate(COMP)[::-1]          # druga nić: komplement odwrócony
    L = len(seq)
    for i in range(L - k + 1):
        fw = seq[i:i+k]
        bw = rc[L-i-k:L-i]                  # ten sam k-mer na drugiej nici
        hashed = mmh3.mmh3_32_uintdigest(min(fw, bw), 0)  # bierzemy mniejszy z dwóch
        if hashed < MAX_HASH:
            sketch.add(hashed)
# idea tworze jakis set zahashowanych kmerow dla danego miejsca

def sketch_file(path, k=K):
    # jedna funkcja dla plików treningowych i testowych
    t_file = time.perf_counter()
    n_reads = 0
    sketch = set()
    for header, seq in read_fasta(path):
        if b"N" not in seq:
            sketching(seq, k, sketch)
        else:
            for piece in seq.split(b"N"):     # k-mery zawierające N pomijamy
                if len(piece) >= k:
                    sketching(piece, k, sketch)
        n_reads += 1
        if n_reads % 100_000 == 0:
            dt = time.perf_counter() - t_file
            log(f"    {n_reads:>9,} reads  {dt:7.1f} s  ({n_reads / dt:,.0f} reads/s)")
    dt = time.perf_counter() - t_file
    per_1M = dt / max(n_reads, 1) * 1e6 / 60
    log(f"    done: {n_reads:,} reads, sketch size {len(sketch):,} in {dt:.2f} s "
        f"-> {per_1M:.2f} min per 1M reads")
    return sketch


def main():
    train_file = read_csv(argv[1], train=True)
    test_file = read_csv(argv[2], train=False)
    t_total = time.perf_counter()

    # trening
    train_sketches = []
    for idx, raw_data in enumerate(train_file.iloc[:, 0]):  # ścieżki do plików fasta
        path = os.path.join(os.path.dirname(argv[1]), raw_data)
        log(f"[train {idx + 1}/{len(train_file)}] Processing file: {path}")
        train_sketches.append((sketch_file(path), train_file.iloc[idx, 1]))
    classes = sorted(set(train_file.iloc[:, 1]))

    # testing
    rows = []
    for idx, raw_data in enumerate(test_file, 1):
        path = os.path.join(os.path.dirname(argv[2]), raw_data)
        log(f"[test {idx}/{len(test_file)}] Processing file: {path}")
        sketch = sketch_file(path)
        scores = dict.fromkeys(classes, 0.0)
        if sketch:
            for ref, city in train_sketches:
                c = len(sketch & ref) / len(sketch)
                if c > scores[city]:
                    scores[city] = c
        best = max(scores, key=scores.get)
        log(f"    predicted: {best} ({scores[best]:.4f})")
        rows.append([raw_data] + [scores[c] for c in classes])

    pd.DataFrame(rows, columns=["fasta_file"] + classes).to_csv(argv[3], sep="\t", index=False)
    log(f"Total: {time.perf_counter() - t_total:.1f} s")

if __name__ == "__main__":
    main()
