
import pandas as pd
import gzip
import mmh3, os, sys
from sys import argv
import numpy as np

SCALE = 100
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

    log(f"    done: {n_reads:,} reads, sketch size {len(sketch):,}")
    return sketch

def to_array(sketch):
    return np.sort(np.fromiter(sketch, dtype=np.uint32, count=len(sketch)))


def build_model(arrays_by_class): 
    #dla kazdego miasta zapisujemy w ilu próbkach pojawil sie dany hash
    model = {}

    for city, sketches in arrays_by_class.items():
        all_hashes = np.concatenate(sketches)
        hashes, counts = np.unique(all_hashes, return_counts=True)
        model[city] = (hashes, counts.astype(np.uint16), len(sketches))

    return model

def calculate_hash_weights(model, classes, test): 
    #dla kazdego hasha z test oblicza: (ile razy pojawia sie w klasie treningowej, czyli miescie)/wielkosc klasy
    weights = np.zeros((len(test), len(classes)), dtype=np.float32)

    if len(test) == 0:
        return weights

    for j, city in enumerate(classes):
        hashes, counts, n_samples = model[city]

        if len(hashes) == 0:
            continue

        # gdzie hashe testowe znajdują się w danych z hashami treningowymi (tablica True False)
        positions = np.searchsorted(hashes, test)
        positions[positions == len(hashes)] = len(hashes) - 1
        found = hashes[positions] == test

        occurrences = np.where(found, counts[positions], 0).astype(np.float32)
        weights[:, j] = occurrences / n_samples

    return weights

def calculate_class_scores(weights):
    # metoda disc_center: ważymy hashe w zależności od tego, jak dobrze rozróżniają miasta
    n_hashes, n_classes = weights.shape

    if n_hashes == 0:
        return np.zeros(n_classes)

    w = weights.max(axis=1) - weights.min(axis=1)
    s = (w[:, None] * weights).sum(axis=0) / (w.sum() + 1e-12)

    return s - s.mean()



def main():
    train_file = read_csv(argv[1], train=True)
    test_file = read_csv(argv[2], train=False)

    classes = sorted(set(train_file.iloc[:, 1]))
    by_class = {city: [] for city in classes}

    # trening
    for idx, (raw_data, city) in enumerate(zip(train_file.iloc[:, 0], train_file.iloc[:, 1])): # ścieżki do plików fasta
        path = os.path.join(os.path.dirname(argv[1]), raw_data)
        log(f"[train {idx + 1}/{len(train_file)}] Processing file: {path}")
        by_class[city].append(to_array(sketch_file(path)))

    model = build_model(by_class)
    del by_class


    # testing
    rows = []
    for idx, raw_data in enumerate(test_file, 1):
        path = os.path.join(os.path.dirname(argv[2]), raw_data)
        log(f"[test {idx}/{len(test_file)}] Processing file: {path}")
        
        sketch = to_array(sketch_file(path))
        weights = calculate_hash_weights(model, classes, sketch)
        scores = calculate_class_scores(weights)
        rows.append([raw_data] + [float(score) for score in scores])

    pd.DataFrame(rows, columns=["fasta_file"] + classes).to_csv(argv[3], sep="\t", index=False)

if __name__ == "__main__":
    main()
