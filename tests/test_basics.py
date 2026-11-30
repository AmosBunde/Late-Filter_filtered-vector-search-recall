import numpy as np
import scipy.sparse as sp

from latefilter.data import Corpus
from latefilter.exact import recall, scan, sqdist


def toy_corpus(n=500, d=16, ntags=20, seed=0):
    rng = np.random.default_rng(seed)
    c = Corpus.__new__(Corpus)
    c.n, c.d = n, d
    c.vectors = rng.integers(0, 256, size=(n, d), dtype=np.uint8)
    m = sp.random(n, ntags, density=0.2, random_state=seed, format="csr").astype(bool)
    m.sort_indices()
    c.tags_by_row = m
    c.rows_by_tag = m.tocsc()
    c.rows_by_tag.sort_indices()
    return c


def test_matching_rows_agrees_with_dense():
    c = toy_corpus()
    dense = c.tags_by_row.toarray()
    for tags in ([3], [3, 7], [0, 1, 2]):
        want = np.flatnonzero(dense[:, tags].all(axis=1))
        assert np.array_equal(c.matching_rows(tags), want)


def test_rows_have_tags_agrees_with_matching_rows():
    c = toy_corpus()
    rows = np.arange(c.n)
    for tags in ([5], [5, 9]):
        ok = c.rows_have_tags(rows, tags)
        assert np.array_equal(rows[ok], c.matching_rows(tags))
    assert c.rows_have_tags(np.empty(0, dtype=np.int64), [1]).shape == (0,)


def test_scan_is_exact():
    c = toy_corpus()
    q = c.vectors[0]
    rows = c.matching_rows([4])
    ids, d = scan(c.vectors, rows, q, k=10)
    full = sqdist(c.vectors[rows], q)
    assert np.allclose(np.sort(full)[:10], d)
    assert set(ids) <= set(rows)


def test_recall_counts_by_distance_and_handles_short_truth():
    truth = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    assert recall(np.array([1.0, 3.0]), truth) == 2 / 3
    assert recall(np.array([1.0, 2.0, 3.0, 3.0]), truth) == 1.0
    assert recall(np.array([]), truth) == 0.0
    assert np.isnan(recall(np.array([1.0]), np.array([])))


def test_ivf_distances_are_exact_and_filters_agree(tmp_path, monkeypatch):
    import faiss

    from latefilter import faiss_methods as fm

    monkeypatch.setattr(fm, "DATA", tmp_path)
    c = toy_corpus(n=3000, d=16, ntags=10, seed=1)
    index, _ = fm.build_ivf(c, nlist=8)
    faiss.omp_set_num_threads(1)
    q = c.vectors[5]
    tags = [2]
    rows = c.matching_rows(tags)
    true_ids, true_d = scan(c.vectors, rows, q, k=10)
    # Probing every list makes the index exhaustive, so both filter orders must be exact.
    ids, d = fm.ivf_filter_during(c, index, q, tags, nprobe=8)
    assert np.allclose(d, true_d)
    ids2, d2 = fm.ivf_filter_after(c, index, q, tags, kprime=3000, nprobe=8)
    assert np.allclose(d2, true_d)
    assert recall(d, true_d) == 1.0


def test_bitmap_selector_same_bits_for_few_and_many_rows():
    from latefilter import faiss_methods as fm

    n = 10_000
    rng = np.random.default_rng(0)
    for size in (3, 50, 5000):
        rows = np.sort(rng.choice(n, size=size, replace=False))
        _, bits = fm.bitmap_selector(n, rows)
        mask = np.zeros(n, dtype=bool)
        mask[rows] = True
        assert np.array_equal(bits, np.packbits(mask, bitorder="little"))


def test_matching_rows_with_a_rare_and_a_common_tag():
    c = toy_corpus(n=4000, ntags=6, seed=3)
    dense = c.tags_by_row.toarray()
    counts = dense.sum(axis=0)
    rare, common = int(np.argmin(counts)), int(np.argmax(counts))
    want = np.flatnonzero(dense[:, [rare, common]].all(axis=1))
    assert np.array_equal(c.matching_rows([common, rare]), want)
    assert np.array_equal(c.matching_rows([rare, common]), want)
