from types import SimpleNamespace

import torch
from torch.utils.data import Dataset

import data_provider.data_factory as data_factory
import utils.run_apcm_experiments as runner


class CountingDataset(Dataset):
    """Ten samples whose value is their index."""

    def __init__(self, **kwargs):
        pass

    def __len__(self):
        return 10

    def __getitem__(self, index):
        return torch.tensor(index)


def loader_indices(monkeypatch, flag, val_fixed):
    monkeypatch.setitem(data_factory.data_dict, 'ETTh1', CountingDataset)
    args = SimpleNamespace(data='ETTh1', embed='timeF', batch_size=4, freq='h',
                           root_path='', data_path='', seq_len=4, label_len=0,
                           pred_len=2, features='M', target='OT', cycle=24,
                           num_workers=0, val_fixed=val_fixed)
    _, loader = data_factory.data_provider(args, flag)
    return [int(x) for batch in loader for x in batch]


def test_fixed_validation_sees_every_sample_in_order(monkeypatch):
    first = loader_indices(monkeypatch, 'val', 1)
    assert first == list(range(10))
    assert loader_indices(monkeypatch, 'val', 1) == first


def test_original_validation_drops_the_last_batch(monkeypatch):
    assert len(loader_indices(monkeypatch, 'val', 0)) == 8


def test_training_loader_is_unchanged_by_the_validation_flag(monkeypatch):
    assert len(loader_indices(monkeypatch, 'train', 1)) == 8


def test_fixed_protocol_uses_its_own_checkpoints_and_folder():
    try:
        runner.use_protocol('v3')
        path = runner.checkpoint_path('ETTh1', 96, 'GTR-FD5L1', 2024).replace('\\', '/')
        assert path.split('/')[-2].startswith('APCM_VALFIX_ETTh1_96_GTR-FD5L1_s2024')
        assert runner.OUT.endswith('results_valfix')
        assert '--val_fixed 1' in runner.PROTOCOL['flags']
    finally:
        runner.use_protocol('v2')
    assert runner.checkpoint_path('ETTh1', 96, 'GTR-FD5L1', 2024).replace('\\', '/') \
        .split('/')[-2].startswith('APCM_MSESEL_')
    assert runner.OUT.endswith('results_apcm_mse')


def test_intermediate_base_rates_differ_only_in_the_scale():
    base = runner.VARIANTS['APCM-VC4-FD5L1-WS']
    for tag, scale in (('WS3', '0.3'), ('WS5', '0.5')):
        variant = runner.VARIANTS['APCM-VC4-FD5L1-' + tag]
        assert variant == base.replace('--base_lr_scale 0.1', '--base_lr_scale ' + scale)
        assert runner.needs_warm_base('APCM-VC4-FD5L1-' + tag)
