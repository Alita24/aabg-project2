import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

import classifier as clf

CHUNK = 1000                       # reads na kawałek cache
AGGS = ["mean", "center", "zc", "disc", "disc_center"]


#zapisujemy sketche w kawałkach
def cmd_cache(manifest, cache_dir):
    names = pd.read_csv(manifest, sep="\t").iloc[:, 0].astype(str).tolist()
    base = os.path.dirname(manifest)
    os.makedirs(cache_dir, exist_ok=True)

    for i, name in enumerate(names):
        out = os.path.join(cache_dir, f"sample_{i}.npz")

        if os.path.exists(out):
            continue

        clf.log(f"[cache {i + 1}/{len(names)}] {name}")

        arrays = []
        sketch = set()
        n = 0

        for _, seq in clf.read_fasta(os.path.join(base, name)):
            for part in seq.split(b"N"):
                if len(part) >= clf.K:
                    clf.sketching(part, clf.K, sketch)

            n += 1

            if n % CHUNK == 0:
                arrays.append(clf.to_array(sketch))
                sketch = set()

        if sketch:
            arrays.append(clf.to_array(sketch))

        hashes = np.concatenate(arrays)

        # Zapamiętujemy miejsca, w których zaczynają się kawałki
        offsets = np.concatenate([[0], np.cumsum([len(a) for a in arrays])])
        np.savez(out, h=hashes, off=offsets)


def load_cache(cache_dir, n):
    out = []
    for i in range(n):
        z = np.load(os.path.join(cache_dir, f"sample_{i}.npz"))
        h, off = z["h"], z["off"]
        out.append([h[off[c]:off[c + 1]] for c in range(len(off) - 1)])
    return out #lista kawalkow z hashami


def union(chunks, ids, scale):
    a = np.concatenate([chunks[c] for c in ids])
    a = a[a < 2**32 // scale]
    return np.unique(a)


def mean_auc(scores, labels, classes):
    labels = np.array(labels)
    aucs = []
    for j, c in enumerate(classes):
        y = (labels == c).astype(int)
        if 0 < y.sum() < len(y):
            aucs.append(roc_auc_score(y, scores[:, j]))
    return float(np.mean(aucs))


# WALIDACJA KRZYŻOWA
def evaluate(chunks, labels, classes, aggs, scale, train_frac, test_reads, test_frac, seed):
    rng = np.random.default_rng(seed)
    n = len(labels)

    train = []
    test = []

    for i in range(n):
        n_chunks = len(chunks[i])
        train_count = min(n_chunks, max(1, round(n_chunks * train_frac)))
        test_count = min(n_chunks, max(1, round(test_reads * test_frac / CHUNK)))
        train.append(union(chunks[i], rng.choice(n_chunks, train_count, replace=False), scale))
        test.append(union(chunks[i], rng.choice(n_chunks, test_count, replace=False), scale))

    by_class = {c: [train[i] for i in range(n) if labels[i] == c] for c in classes}
    model = clf.build_model(by_class)
    scores = {agg: [] for agg in aggs}

    for i in range(n):
        weights = clf.calculate_hash_weights(model, classes, test[i], exclude=(labels[i], train[i]))

        for agg in aggs:
            scores[agg].append(clf.calculate_class_scores(weights, agg))

    return {agg: mean_auc(np.array(scores[agg]), labels, classes) for agg in aggs}



def cmd_compare(manifest, cache_dir, reps=5):
    #Porównuje metody klasyfikacji dla różnych wartości SCALE.
    train = clf.read_csv(manifest, train=True)
    labels = train.iloc[:, 1].astype(str).tolist()
    classes = sorted(set(labels))
    chunks = load_cache(cache_dir, len(labels))
    rows = []

    for scale in [100, 200]:
        results = {agg: [] for agg in AGGS}
        for seed in range(reps):
            aucs = evaluate(chunks, labels, classes, AGGS, scale, 1.0, 100_000, 1.0, seed)

            for agg in AGGS:
                results[agg].append(aucs[agg])

        for agg in AGGS:
            mean = np.mean(results[agg])
            sd = np.std(results[agg])

            rows.append([scale, agg, mean, sd])
            print(f"SCALE={scale}  {agg}  AUC = {mean:.3f} ± {sd:.3f}", flush=True)

    pd.DataFrame(rows, columns=["scale", "agg", "auc_mean", "auc_sd"]).to_csv("compare.tsv", sep="\t", index=False)

#WYKRESY Z DOWNSAMPLINGIEM
def cmd_real(train_manifest, train_cache, test_manifest, test_cache, gt_file, which, agg, scale, reps=10):
    train = clf.read_csv(train_manifest, train=True)
    labels = train.iloc[:, 1].astype(str).tolist()
    tr_chunks = load_cache(train_cache, len(labels))
    classes = sorted(set(labels))

    test_data = pd.read_csv(test_manifest, sep="\t")
    test_names = test_data.iloc[:, 0].astype(str).tolist()
    te_chunks = load_cache(test_cache, len(test_names))

    gt = pd.read_csv(gt_file, sep="\t")
    gt_names = gt.iloc[:, 0].astype(str).tolist()
    truth = gt.iloc[:, 1].astype(str).tolist()
    assert gt_names == test_names, "inna kolejnosc plikow testu i ground truth"


    ratios = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    means, sds = [], []

    for ratio in ratios:
        if which == "train":
            train_fraction = ratio
            test_fraction = 1.0
            
        else:
            train_fraction = 1.0
            test_fraction = ratio

        auc_results = []
        for seed in range(reps):
            rng = np.random.default_rng(seed)
            train_arr = []
            for chunks in tr_chunks:
                number_of_chunks = max(1, round(len(chunks) * train_fraction))
                selected_chunks = rng.choice(len(chunks), number_of_chunks, replace=False)      
                selected_hashes = union(chunks, selected_chunks, scale)
                train_arr.append(selected_hashes)

            by_class = {c: [train_arr[j] for j in range(len(labels)) if labels[j] == c] for c in classes}
            model = clf.build_model(by_class)
            scores = np.zeros((len(test_names), len(classes)))

            for i, chunks in enumerate(te_chunks):
                number_of_chunks = max(1, round(len(chunks) * test_fraction))
                selected_chunks = rng.choice(len(chunks), number_of_chunks, replace=False)
                selected_hashes = union(chunks, selected_chunks, scale)
                hash_scores = clf.calculate_hash_weights(model, classes, selected_hashes)
                class_scores = clf.calculate_class_scores(hash_scores, agg)
                scores[i] = class_scores

            auc = mean_auc(scores, truth, classes)
            auc_results.append(auc)

        means.append(np.mean(auc_results))
        sds.append(np.std(auc_results))

    results = pd.DataFrame({"ratio": ratios, "auc_mean": means, "auc_sd": sds})
    results.to_csv(f"real_{which}.tsv", sep="\t", index=False)
    plt.errorbar([r * 100 for r in ratios], means, yerr=sds)
    plt.xlabel("% reads każdego pliku " + ("treningowego" if which == "train" else "testowego"))
    plt.ylabel("średnie AUC-ROC (zbiór testowy)")
    plt.title(f"Downsampling {which}\n ({agg}, SCALE={scale}, {reps} powtorzen)")
    plt.grid(alpha=0.3)
    plt.savefig(f"real_{which}.png", dpi=150, bbox_inches="tight")
    plt.close()




if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "cache":
        cmd_cache(sys.argv[2], sys.argv[3])
    elif cmd == "compare":
        cmd_compare(sys.argv[2], sys.argv[3])
    elif cmd == "real":
        cmd_real(*sys.argv[2:8], sys.argv[8], int(sys.argv[9]), int(sys.argv[10]))
