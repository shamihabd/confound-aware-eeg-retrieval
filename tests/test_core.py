"""Fast protocol checks. No EEG data or GPU is needed."""
import numpy as np
import pytest
import torch
from jamia_eeg.within import EEGNetBN, loss_fn, sentence_key
from jamia_eeg.matching import sample_rank_matrix
from jamia_eeg.loso import stable_ranks
from jamia_eeg.report import verify


def test_sentence_identity_canonicalization():
    assert sentence_key("  Alpha\t beta  ") == "Alpha beta"


def test_eegnet_output_and_parameter_count():
    model = EEGNetBN()
    assert sum(p.numel() for p in model.parameters()) == 336736
    with torch.no_grad():
        pred = model(torch.zeros(2, 105, 2500), torch.ones(2, 2500))
    assert pred.shape == (2, 384)
    assert torch.isfinite(pred).all()
    assert torch.isfinite(loss_fn(pred, torch.randn_like(pred)))


def test_matching_rank_and_stable_ties():
    row = np.array([.5, .9, .4, .2, .1, .3, .0, .2, .3, .1, .0])
    ranks, chosen = sample_rank_matrix(row, 0, list(range(1,11)), np.random.default_rng(2026), 50)
    assert ranks.shape == (50,) and chosen.shape == (50,9)
    assert np.all(ranks >= 1)
    assert np.all([len(set(r)) == 9 and 0 not in r for r in chosen])
    assert stable_ranks(np.array([[.9,.9,.4]]), np.array([1])).tolist() == [2]


def test_saved_summary_matches_paper():
    results, failures=verify('reference_results')
    assert not failures, failures
    assert results['human_queries']==15
    assert results['human_pairs']==45
    assert results['human_ratings']==135


def test_mat_reader_and_segment_normalization(tmp_path):
    import h5py
    from jamia_eeg import within

    source = tmp_path / 'task1-NR-2.0'
    source.mkdir()
    (tmp_path / 'task2-TSR-2.0').mkdir()
    with h5py.File(source / 'resultsYAG_NR.mat', 'w') as handle:
        block = handle.create_group('sentenceData')
        raw_refs = np.empty((52, 1), dtype=h5py.ref_dtype)
        text_refs = np.empty((52, 1), dtype=h5py.ref_dtype)
        for i in range(52):
            trial = np.tile(np.arange(60, dtype='float32'), (105, 1)) + float(i)
            eeg = handle.create_dataset(f'segment_{i}', data=trial)
            chars = np.array([ord(c) for c in f'Test sentence {i % 15}'], dtype='uint16')[:, None]
            string = handle.create_dataset(f'text_{i}', data=chars)
            raw_refs[i, 0] = eeg.ref
            text_refs[i, 0] = string.ref
        block.create_dataset('rawData', data=raw_refs)
        block.create_dataset('content', data=text_refs)
    available = within.configure(tmp_path, tmp_path / 'derived')
    assert available == ['YAG']
    meta = within.build_subject_meta('YAG')
    X, M = within.load_subject_eeg('YAG', meta)
    assert len(meta) == 52
    assert meta.sentence_key.nunique() == 15
    assert X.shape == (52, 105, 2500)
    assert (M.sum(axis=1) == 60).all()
    assert np.allclose(X[:, :, :60].mean(axis=-1), 0, atol=2e-6)
    assert np.all(X[:, :, 60:] == 0)
