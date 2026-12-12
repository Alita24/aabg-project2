import pandas as pd
import gzip
import mmh3, os
from sys import argv

K = 21 # długość k-meru
SCALE = 1000 # tak jak na wykladach
MAX_HASH = 2**32 // SCALE  # próg: hash < MAX_HASH 


def read_csv(file_path, train=False, delimiter="\t"):
    # kolumny po pozycji: 0 = plik fasta, 1 = miasto 
    data = pd.read_csv(file_path, header=0, delimiter=delimiter)
    if train:
        return data.iloc[:, 0:2]
    else:
        return data.iloc[:, 0]

def read_fasta(path):
    with gzip.open(path, "rb") as f:  # bytes: mmh3 wymaga bytes, bez dekodowania jest szybciej
        header, seqs = None, []
        for line in f:
            line = line.rstrip()
            if not line:
                continue
            if line[:1] == b">": # w bytes line[0] to int, więc porównujemy wycinek
                if header is not None:
                    yield header, b"".join(seqs)
                header, seqs = line[1:], []
            else:
                seqs.append(line)
        if header is not None:
            yield header, b"".join(seqs)

complementarnosc = bytes.maketrans(b"ACGT", b"TGCA")   # A<->T, C<->G

def sketching(seq, k, sketch):
    # hashujemy każdy k-mer, zostawiamy tylko małe hashe (jedna funkcja hashująca)
    nic_odwr = seq.translate(complementarnosc)[::-1] # druga nić: komplement odwrócony
    L = len(seq)
    for i in range(L - k + 1):
        kmer = seq[i:i+k]
        kmer_odwr = nic_odwr[L-i-k:L-i] # ten sam k-mer na drugiej nici
        hashed = mmh3.mmh3_32_uintdigest(min(kmer, kmer_odwr), 0)  # bierzemy mniejszy z dwóch
        if hashed < MAX_HASH:
            sketch.add(hashed) # set: liczy się obecność, nie liczba

def sketch_file(path, k=K):
    # szkic całego pliku = zbiór zachowanych hashy
    sketch = set()
    for header, seq in read_fasta(path):
        if b"N" not in seq: # sprawdzamy raz na odczyt, nie na każdy k-mer
            sketching(seq, k, sketch)
        else:
            for piece in seq.split(b"N"): # tniemy w miejscach N: tracimy tylko k-mery z N
                if len(piece) >= k:
                    sketching(piece, k, sketch)
    return sketch


def main():
    train_file = read_csv(argv[1], train=True)
    test_file = read_csv(argv[2], train=False)

    # trening: lista (sketch, miasto); ścieżki w TSV są względem folderu TSV
    train_sketches = []
    for idx, raw_data in enumerate(train_file.iloc[:, 0]):
        path = os.path.join(os.path.dirname(argv[1]), raw_data)
        train_sketches.append((sketch_file(path), train_file.iloc[idx, 1]))
    classes = sorted(set(train_file.iloc[:, 1]))

    # test: dla każdego miasta max containment po jego próbkach
    rows = []
    for raw_data in test_file:
        path = os.path.join(os.path.dirname(argv[2]), raw_data)
        sketch = sketch_file(path)
        scores = dict.fromkeys(classes, 0.0)
        if sketch:
            for ref, city in train_sketches:
                # containment, nie Jaccard
                c = len(sketch & ref) / len(sketch)
                if c > scores[city]:
                    scores[city] = c
        rows.append([raw_data] + [scores[c] for c in classes])

    # wynik dla każdego miasta (nie jedna predykcja), bo ocena to AUC per miasto
    pd.DataFrame(rows, columns=["fasta_file"] + classes).to_csv(argv[3], sep="\t", index=False)

if __name__ == "__main__":
    main()
