"""Figures for the GTR-SPARC paper that need data and trained checkpoints.

Run from the repository root after the v3 runs, e.g.

    python utils/make_figures.py --dataset PEMS08 --seed 2024

It writes two PDF figures (plus PNG copies) to --out:
  fig_corr_<ds>   correlation between sensors (training split) in the
                  lowest and the highest SPARC frequency band, on the same
                  sensor order: the cross-channel structure differs by band,
                  which is why SPARC mixes each band separately;
  fig_groups_<ds> latent group each sensor reads from, for one window at
                  night and one at the morning peak: groups change with the
                  traffic state.
"""
import argparse
import glob
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'utils'))

import run_apcm_experiments as runner  # noqa: E402
from data_provider.data_factory import data_provider  # noqa: E402
from models import GTR as gtr_module, GTRAPCM as sparc_module  # noqa: E402
from models.GTRAPCM import band_edges, split_components  # noqa: E402


def build_args(dataset, variant, pred_len):
    """run.py arguments of one runner job, without running it."""
    src = open(os.path.join(ROOT, 'run.py'), encoding='utf-8').read()
    scope = {'__name__': 'figures'}
    exec(src[:src.index('if __name__ == "__main__":')], scope)
    cfg = runner.DATA[dataset]
    line = ('--is_training 0 --data_path {path} --model_id fig '
            '--data {data} --features M --seq_len 96 --pred_len {h} --enc_in {enc} '
            '--cycle {cycle} {extra} {model} --val_fixed 1 --num_workers 0').format(
        path=cfg['path'], data=cfg['data'], h=pred_len, enc=cfg['enc'],
        cycle=cfg['cycle'], extra=cfg['extra'],
        model=runner.VARIANTS[variant].replace('--init_from auto', ''))
    # The root path may contain spaces, so it is passed as one argument.
    return scope['parser'].parse_args(line.split() + ['--root_path', os.path.join(ROOT, 'dataset') + os.sep])


def load_model(dataset, variant, pred_len, seed, ckpt_dir):
    args = build_args(dataset, variant, pred_len)
    module = sparc_module if args.model == 'GTRAPCM' else gtr_module
    model = module.Model(args).float().eval()
    pattern = os.path.join(ckpt_dir, '*_{}_{}_{}_s{}_*'.format(dataset, pred_len, variant, seed),
                           'checkpoint.pth')
    found = sorted(glob.glob(pattern))
    if not found:
        raise FileNotFoundError(pattern)
    model.load_state_dict(torch.load(found[-1], map_location='cpu'))
    return model, args


def test_window(args, index):
    dataset, _ = data_provider(args, 'test')
    x, y, _, _, cycle = dataset[index]
    to = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32)[None]
    return to(x), to(y), torch.as_tensor([int(np.asarray(cycle).reshape(-1)[0])]), dataset


def save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(out, name + '.' + ext), dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('wrote', os.path.join(out, name + '.pdf'))


def fig_corr(args, dataset, out, max_sensors):
    train, _ = data_provider(args, 'train')
    data = torch.as_tensor(np.asarray(train.data_x)[:, :max_sensors].T, dtype=torch.float32)
    # Non-overlapping training windows of the model's look-back, split into
    # the SPARC bands; correlations are taken over all windows of one band.
    num = data.shape[1] // args.seq_len
    windows = data[:, :num * args.seq_len].reshape(data.shape[0], num, args.seq_len).transpose(0, 1)
    edges = band_edges(args.seq_len, args.apcm_components)
    parts = split_components(windows, edges)  # (N, C, M, T)
    bands = [(0, 'Dải tần thấp nhất'), (parts.shape[2] - 1, 'Dải tần cao nhất')]
    corrs = [np.corrcoef(parts[:, :, m, :].transpose(0, 1).reshape(parts.shape[1], -1).numpy())
             for m, _ in bands]
    # Order sensors by the leading eigenvectors of the low band.
    _, vecs = np.linalg.eigh(corrs[0])
    order = np.argsort(np.arctan2(vecs[:, -2], vecs[:, -1]))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4))
    for ax, corr, (_, title) in zip(axes, corrs, bands):
        im = ax.imshow(corr[np.ix_(order, order)], cmap='RdBu_r', vmin=-1, vmax=1)
        ax.set_title(title)
        ax.set_xlabel('Cảm biến')
    axes[0].set_ylabel('Cảm biến')
    fig.colorbar(im, ax=axes, fraction=0.046, pad=0.04, label='Hệ số tương quan Pearson')
    save(fig, out, 'fig_corr_' + dataset)


STEPS_PER_DAY = {'PEMS': 288, 'ETTm': 96, 'ETTh': 24, 'Weather': 144, 'Solar': 144,
                 'Electricity': 24, 'Traffic': 24}


def window_at_hour(dataset, hour, seq_len, per_day):
    """First test window whose last input step falls at the given hour."""
    for index in range(len(dataset)):
        start = int(np.asarray(dataset[index][4]).reshape(-1)[0])
        if ((start + seq_len - 1) % per_day) * 24 // per_day == hour:
            return index
    return 0


def fig_groups(model, args, dataset_name, out, band, max_sensors):
    _, _, _, dataset = test_window(args, 0)
    per_day = next(v for k, v in STEPS_PER_DAY.items() if dataset_name.startswith(k))
    panels = []
    for title, hour in (('3 giờ sáng', 3), ('8 giờ sáng', 8)):
        x, _, cycle, _ = test_window(args, window_at_hour(dataset, hour, args.seq_len, per_day))
        with torch.no_grad():
            model(x, cycle)
        read = model.APCM.last_latent_for_channel[0]  # (P, C*M, K)
        bands = model.APCM.band_emb.shape[0]
        read = read[:, band::bands, :][:, :max_sensors]  # tokens of one band
        panels.append((title, read.mean(0).numpy()))  # average over patches
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.6), sharey=True)
    order = np.argsort(panels[0][1].argmax(1), kind='stable')
    for ax, (title, weights) in zip(axes, panels):
        im = ax.imshow(weights[order], aspect='auto', cmap='viridis', vmin=0, vmax=1)
        ax.set_title(title)
        ax.set_xlabel('Nhóm tiềm ẩn $k$')
    axes[0].set_ylabel('Cảm biến')
    fig.colorbar(im, ax=axes, fraction=0.046, pad=0.04, label='Trọng số đọc $\\beta$')
    save(fig, out, 'fig_groups_' + dataset_name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='PEMS08')
    parser.add_argument('--seed', type=int, default=2024)
    parser.add_argument('--sparc_variant', default='APCM-VC4-WSF',
                        help='runner variant of GTR-SPARC trained with MSE')
    parser.add_argument('--group_pred_len', type=int, default=12)
    parser.add_argument('--band', type=int, default=0, help='frequency band shown in the group plot')
    parser.add_argument('--max_sensors', type=int, default=60)
    parser.add_argument('--ckpt_dir', default=os.path.join(ROOT, 'checkpoints'))
    parser.add_argument('--out', default=os.path.join(ROOT, 'figures'))
    opt = parser.parse_args()
    if opt.sparc_variant not in runner.VARIANTS:
        # GTR-SPARC with MSE: four-band mixer warm-started from GTR.
        runner.VARIANTS[opt.sparc_variant] = (runner.VARIANTS['APCM-VC4'] +
                                              ' --init_from auto --freeze_base_epochs 3 --base_lr_scale 1.0')

    sparc, args = load_model(opt.dataset, opt.sparc_variant, opt.group_pred_len,
                             opt.seed, opt.ckpt_dir)
    fig_corr(args, opt.dataset, opt.out, opt.max_sensors)
    fig_groups(sparc, args, opt.dataset, opt.out, opt.band, opt.max_sensors)

if __name__ == '__main__':
    main()
