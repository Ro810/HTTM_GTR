"""Run reproducible GTR vs GTA vs APCM experiments.

Fast screening (one seed, two representative datasets):
    python utils/run_apcm_experiments.py --stage screen

Confirm selected datasets with three seeds and all horizons:
    python utils/run_apcm_experiments.py --stage full --only Electricity,Traffic

Runs are resumable. New, validation-MSE-selected results and logs are stored
under results_apcm_mse/ by default. Set APCM_OUT to use another directory.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, os.environ.get('APCM_OUT', 'results_apcm_mse'))
LOG = os.path.join(OUT, 'logs')

LONG = [96, 192, 336, 720]
SHORT = [12, 24, 48, 96]
SEEDS = [2024, 2025, 2026]

DATA = {
    'ETTh1': dict(data='ETTh1', path='ETTh1.csv', enc=7, cycle=24, horizons=LONG,
                  extra='--batch_size 256 --learning_rate 0.001 --train_epochs 30 --patience 5 --dropout 0.5'),
    'ETTh2': dict(data='ETTh2', path='ETTh2.csv', enc=7, cycle=24, horizons=LONG,
                  extra='--batch_size 256 --learning_rate 0.001 --train_epochs 30 --patience 5 --dropout 0.5'),
    'ETTm1': dict(data='ETTm1', path='ETTm1.csv', enc=7, cycle=96, horizons=LONG,
                  extra='--batch_size 256 --learning_rate 0.001 --train_epochs 30 --patience 5 --dropout 0.5'),
    'ETTm2': dict(data='ETTm2', path='ETTm2.csv', enc=7, cycle=96, horizons=LONG,
                  extra='--batch_size 256 --learning_rate 0.001 --train_epochs 30 --patience 5 --dropout 0.5'),
    'Electricity': dict(data='custom', path='electricity.csv', enc=321, cycle=168, horizons=LONG,
                        extra='--batch_size 32 --learning_rate 0.003 --train_epochs 30 --patience 5'),
    'Traffic': dict(data='custom', path='traffic.csv', enc=862, cycle=168, horizons=LONG,
                    extra='--individual 1 --batch_size 16 --learning_rate 0.003 --train_epochs 30 --patience 5'),
    'Solar': dict(data='Solar', path='solar_AL.txt', enc=137, cycle=144, horizons=LONG,
                  extra='--use_revin 0 --batch_size 64 --learning_rate 0.003 --train_epochs 30 --patience 5'),
    'Weather': dict(data='custom', path='weather.csv', enc=21, cycle=144, horizons=LONG,
                    extra='--batch_size 64 --learning_rate 0.001 --train_epochs 30 --patience 5 --dropout 0.5'),
    'PEMS03': dict(data='PEMS', path='PEMS03.npz', enc=358, cycle=288, horizons=SHORT,
                   extra='--use_revin 0 --batch_size 32 --learning_rate 0.003 --train_epochs 30 --patience 5'),
    'PEMS04': dict(data='PEMS', path='PEMS04.npz', enc=307, cycle=288, horizons=SHORT,
                   extra='--use_revin 0 --batch_size 32 --learning_rate 0.003 --train_epochs 30 --patience 5'),
    'PEMS07': dict(data='PEMS', path='PEMS07.npz', enc=883, cycle=288, horizons=SHORT,
                   extra='--use_revin 0 --batch_size 32 --learning_rate 0.003 --train_epochs 30 --patience 5'),
    'PEMS08': dict(data='PEMS', path='PEMS08.npz', enc=170, cycle=288, horizons=SHORT,
                   extra='--use_revin 1 --batch_size 32 --learning_rate 0.003 --train_epochs 30 --patience 5'),
}

VARIANTS = {
    'GTR': '--model GTR',
    # Author's single-token inter-channel ablation. This is a required control,
    # not the proposed method.
    'GTA': '--model GTR --gtr_agg 1',
    'APCM': ('--model GTRAPCM --apcm_patch_len 16 --apcm_dim 32 '
             '--apcm_latents 8 --apcm_dropout 0.1 --apcm_temperature 0.2 --apcm_spectral 1'),
    # Ablation used to show whether frequency-aware routing contributes.
    'APCM-noFFT': ('--model GTRAPCM --apcm_patch_len 16 --apcm_dim 32 '
                   '--apcm_latents 8 --apcm_dropout 0.1 --apcm_temperature 0.2 --apcm_spectral 0'),
    # APCM plus a learnable per-channel identity in the routing (starts at APCM).
    'APCM-NE': ('--model GTRAPCM --apcm_patch_len 16 --apcm_dim 32 '
                '--apcm_latents 8 --apcm_dropout 0.1 --apcm_temperature 0.2 --apcm_spectral 1 '
                '--apcm_node_emb 1'),
    # RevIN off, following the author's own ablation (paper Table 8, page 18).
    # Placed after the dataset flags, so this --use_revin 0 overrides them.
    'GTR-noRevIN': '--model GTR --use_revin 0',
    'APCM-noRevIN': ('--model GTRAPCM --apcm_patch_len 16 --apcm_dim 32 '
                     '--apcm_latents 8 --apcm_dropout 0.1 --apcm_temperature 0.2 --apcm_spectral 1 '
                     '--use_revin 0'),
}

# 13/11/2026: training-objective and channel-identity variants (see
# docs/APCM_PLUS_RUN_GUIDE.md).  Suffixes are appended to the base APCM / GTR
# flags so every variant differs from its base in exactly the listed flags.
_APCM = VARIANTS['APCM']
_EXTRA = {
    'MAE': '--loss mae',
    'HY': '--loss mse_mae',
    'FD5': '--loss_freq 0.5',
    'FD8': '--loss_freq 0.8',
    'FD5L1': '--loss mae --loss_freq 0.5',
    'CE': '--chan_emb 1',
    'CE-FD5L1': '--chan_emb 1 --loss mae --loss_freq 0.5',
    'CE-FD8': '--chan_emb 1 --loss_freq 0.8',
    'CE-HY': '--chan_emb 1 --loss mse_mae',
    # Channel-time grouping under MSE and under FD-L1: CT replaces the
    # per-patch groups (ablation), CTH adds a window-wide branch to APCM.
    'CT': '--apcm_mix_time 1',
    'CT-FD5L1': '--apcm_mix_time 1 --loss mae --loss_freq 0.5',
    'CTH': '--apcm_mix_time 2',
    'CTH-FD5L1': '--apcm_mix_time 2 --loss mae --loss_freq 0.5',
    # Component-level mixing with the automatic band count (plain APCM on
    # datasets with 64+ channels).
    'VC': '--apcm_components -1',
    'VC-FD5L1': '--apcm_components -1 --loss mae --loss_freq 0.5',
    # Component-level mixing with four bands on every dataset, whatever its
    # number of channels: one configuration for all benchmarks.
    'VC4': '--apcm_components 4',
    'VC4-FD5L1': '--apcm_components 4 --loss mae --loss_freq 0.5',
}
for _name, _flags in _EXTRA.items():
    VARIANTS['APCM-' + _name] = _APCM + ' ' + _flags
    # Same objective on the author's GTR: needed to show how much of the gain
    # comes from the loss alone (fair ablation).  CE needs APCM, so skip it.
    if not _name.startswith(('CE', 'CT', 'VC')):
        VARIANTS['GTR-' + _name] = '--model GTR ' + _flags

# Per-dataset tuning candidates (docs/APCM_RUN_GUIDE.md, section 7). Flags are
# appended after the dataset defaults, so argparse keeps these later values.
# Learning-rate variants are also given to GTR-FD5L1 so the baseline gets the
# same tuning budget as APCM.
for _base in ('GTR-FD5L1', 'APCM-FD5L1', 'APCM-CE-FD5L1'):
    for _tag, _lr in (('LR5e4', '0.0005'), ('LR2e3', '0.002')):
        VARIANTS['{}-{}'.format(_base, _tag)] = VARIANTS[_base] + ' --learning_rate ' + _lr
# RevIN off with the new objective (author's Table 8 favours it on Electricity).
for _base in ('GTR-FD5L1', 'APCM-CE-FD5L1'):
    VARIANTS[_base + '-noRevIN'] = VARIANTS[_base] + ' --use_revin 0'
# APCM capacity: number of latent groups K and patch length.
VARIANTS['APCM-FD5L1-K4'] = VARIANTS['APCM-FD5L1'] + ' --apcm_latents 4'
VARIANTS['APCM-FD5L1-K16'] = VARIANTS['APCM-FD5L1'] + ' --apcm_latents 16'
VARIANTS['APCM-FD5L1-P8'] = VARIANTS['APCM-FD5L1'] + ' --apcm_patch_len 8'
# Method extensions: FC = forecast the residual after removing the retrieved
# cycle and add Q of the forecast window back; EMA = moving average of weights
# used for validation, checkpoint and test. Both start exactly at the base.
for _base in ('GTR-FD5L1', 'APCM-FD5L1', 'APCM-CE-FD5L1'):
    VARIANTS[_base + '-FC'] = VARIANTS[_base] + ' --future_cycle 1'
    VARIANTS[_base + '-EMA'] = VARIANTS[_base] + ' --ema_decay 0.999'
    VARIANTS[_base + '-FC-EMA'] = VARIANTS[_base] + ' --future_cycle 1 --ema_decay 0.999'


# Warm-started staged training (suffix -WS): start from the trained
# GTR-FD5L1 checkpoint of the same dataset, horizon and seed, train only the
# APCM branch for 3 epochs, then the whole model with the base at 0.1x the
# learning rate.  The warm-started model is the first checkpoint candidate, so
# the selected model never has a higher validation MSE than GTR-FD5L1.
WARM_BASE = 'GTR-FD5L1'
for _base in ('APCM-FD5L1', 'APCM-VC-FD5L1', 'APCM-VC4-FD5L1'):
    VARIANTS[_base + '-WS'] = (VARIANTS[_base] +
                               ' --init_from auto --freeze_base_epochs 3 --base_lr_scale 0.1')
# Same warm start and 3 frozen epochs, then the base trains at the full
# learning rate (suffix -WSF), so it can co-adapt with the branch as in joint
# training while the warm-started model stays the first checkpoint candidate.
VARIANTS['APCM-VC4-FD5L1-WSF'] = (VARIANTS['APCM-VC4-FD5L1'] +
                                  ' --init_from auto --freeze_base_epochs 3 --base_lr_scale 1.0')
# Intermediate base learning rates after the freeze (0.3x and 0.5x).
for _tag, _scale in (('WS3', '0.3'), ('WS5', '0.5')):
    VARIANTS['APCM-VC4-FD5L1-' + _tag] = (
        VARIANTS['APCM-VC4-FD5L1'] +
        ' --init_from auto --freeze_base_epochs 3 --base_lr_scale ' + _scale)

# Other GTR hosts (the plug-and-play study of the GTR paper, Table 3): each
# host with the GTR module (H-*) and the same host plus the uniform four-band
# channel-mixing branch, warm-started from the trained H-* checkpoint with the
# base frozen 3 epochs and then trained at the full rate (H-*-SPARC).  Both
# use the MSE loss.  Host settings follow scripts/Ablation/GTR*.sh.
HOST_ARGS = '--e_layers 3 --d_model 512 --d_ff 512'
HOST_LR = {
    ('GTRDLinear', 'PEMS03'): '0.005', ('GTRDLinear', 'PEMS04'): '0.001',
    ('GTRiTransformer', 'PEMS03'): '0.001', ('GTRiTransformer', 'PEMS04'): '0.001',
    ('GTRPatchTST', 'PEMS03'): '0.0003', ('GTRPatchTST', 'PEMS04'): '0.0003',
}
WARM_BASES = {}
for _host in ('DLinear', 'iTransformer', 'PatchTST'):
    _name = 'H-' + _host
    VARIANTS[_name] = '--model GTR{} {}'.format(_host, HOST_ARGS)
    VARIANTS[_name + '-SPARC'] = (
        VARIANTS[_name] + ' --host_apcm 1 --apcm_patch_len 16 --apcm_dim 32 '
        '--apcm_latents 8 --apcm_dropout 0.1 --apcm_temperature 0.2 --apcm_spectral 1 '
        '--apcm_components 4 --init_from auto --freeze_base_epochs 3 --base_lr_scale 1.0')
    WARM_BASES[_name + '-SPARC'] = _name

# Look-back study (the GTR paper, Figure 3): GTR and GTR-SPARC (MSE loss,
# warm-started from the GTR of the same look-back) with shorter windows.
# --seq_len is appended after the default 96, so argparse keeps it.
for _len in (12, 24, 48):
    _gtr = 'GTR-T{}'.format(_len)
    VARIANTS[_gtr] = '--model GTR --seq_len {}'.format(_len)
    VARIANTS['SPARC-T{}'.format(_len)] = (
        VARIANTS['APCM-VC4'] + ' --seq_len {} --init_from auto '
        '--freeze_base_epochs 3 --base_lr_scale 1.0'.format(_len))
    WARM_BASES['SPARC-T{}'.format(_len)] = _gtr


def seq_len_of(variant):
    """Look-back length of a variant (96 unless it sets --seq_len)."""
    found = re.findall(r'--seq_len (\d+)', VARIANTS[variant])
    return int(found[-1]) if found else 96


def warm_base(variant):
    """Variant whose trained checkpoint a warm-started variant loads."""
    return WARM_BASES.get(variant, WARM_BASE)


def host_flags(dataset, variant):
    """Host learning rate for this dataset (appended last, so it wins)."""
    model = re.search(r'--model (\S+)', VARIANTS[variant]).group(1)
    rate = HOST_LR.get((model, dataset))
    return ' --learning_rate ' + rate if rate else ''


# Evaluation protocol.  'v2' is the original shuffled validation loader;
# 'v3' (--val_fixed) evaluates validation in a fixed order without dropping
# the last batch.  v3 runs use their own checkpoint prefix and output folder,
# so v2 results and checkpoints are never reused or overwritten.
PROTOCOLS = {
    'v2': dict(prefix='APCM_MSESEL', name='val_mse_v2', flags='', out='results_apcm_mse'),
    'v3': dict(prefix='APCM_VALFIX', name='val_mse_v3', flags=' --val_fixed 1',
               out='results_valfix'),
}
PROTOCOL = PROTOCOLS['v2']


def use_protocol(name):
    """Select the evaluation protocol and its default output folder."""
    global PROTOCOL, OUT, LOG
    PROTOCOL = PROTOCOLS[name]
    OUT = os.path.join(ROOT, os.environ.get('APCM_OUT', PROTOCOL['out']))
    LOG = os.path.join(OUT, 'logs')


def job_key(dataset, horizon, variant, seed):
    return '{}_{}_{}_s{}'.format(dataset, horizon, variant, seed)


def checkpoint_path(dataset, horizon, variant, seed):
    """Checkpoint written by run.py for one job, relative to ROOT."""
    cfg = DATA[dataset]
    model = re.search(r'--model (\S+)', VARIANTS[variant]).group(1)
    setting = '{}_{}_{}_{}_ftM_sl{}_pl{}_cycle{}_seed{}'.format(
        PROTOCOL['prefix'], job_key(dataset, horizon, variant, seed), model, cfg['data'],
        seq_len_of(variant), horizon, cfg['cycle'], seed)
    return os.path.join('checkpoints', setting, 'checkpoint.pth')


def needs_warm_base(variant):
    return '--init_from auto' in VARIANTS[variant]


def parse_run_output(output):
    """Extract metrics from one corrected run, or return None for legacy logs."""
    test_metrics = re.findall(r'mse:([\d.eE+-]+), mae:([\d.eE+-]+)', output)
    selected_validation = re.findall(
        r'Best checkpoint \| Vali Loss: ([\d.eE+-]+) '
        r'Vali MSE: ([\d.eE+-]+) Vali MAE: ([\d.eE+-]+)',
        output,
    )
    if not test_metrics or not selected_validation:
        return None
    best_vali_loss, best_vali_mse, best_vali_mae = map(float, selected_validation[-1])
    parsed = {
        'mse': float(test_metrics[-1][0]),
        'mae': float(test_metrics[-1][1]),
        'best_vali_loss': best_vali_loss,
        'best_vali_mse': best_vali_mse,
        'best_vali_mae': best_vali_mae,
    }
    # Validation MSE of the warm-started model before any update (equals the
    # baseline it was loaded from).
    warm = re.findall(r'Warm start \| Vali Loss: [\d.eE+-]+ Vali MSE: ([\d.eE+-]+)', output)
    if warm:
        parsed['init_vali_mse'] = float(warm[-1])
    return parsed


def completed_keys():
    path = os.path.join(OUT, 'runs.jsonl')
    if not os.path.exists(path):
        return set()
    with open(path, encoding='utf-8') as handle:
        return {json.loads(line)['key'] for line in handle if line.strip()}


def build_jobs(stage, only, variants, seeds=None, pred_lens=None):
    seeds = seeds or ([2024] if stage == 'screen' else SEEDS)
    pred_lens = set(pred_lens or [])
    selected = list(DATA) if not only else [x for x in only.split(',') if x]
    unknown = sorted(set(selected) - set(DATA))
    if unknown:
        raise ValueError('Unknown datasets: {}'.format(', '.join(unknown)))
    unknown = sorted(set(variants) - set(VARIANTS))
    if unknown:
        raise ValueError('Unknown variants: {}'.format(', '.join(unknown)))

    jobs = []
    if stage == 'screen':
        screen = [('Electricity', 96), ('PEMS08', 12)]
        if only:
            screen = [(ds, h) for ds, h in screen if ds in selected]
        for ds, horizon in screen:
            if pred_lens and horizon not in pred_lens:
                continue
            for variant in variants:
                for seed in seeds:
                    jobs.append((ds, horizon, variant, seed))
    else:
        for ds in selected:
            for horizon in DATA[ds]['horizons']:
                if pred_lens and horizon not in pred_lens:
                    continue
                for variant in variants:
                    for seed in seeds:
                        jobs.append((ds, horizon, variant, seed))
    return jobs


def run_one(dataset, horizon, variant, seed, threads):
    cfg = DATA[dataset]
    key = job_key(dataset, horizon, variant, seed)
    model_args = VARIANTS[variant] + host_flags(dataset, variant)
    if needs_warm_base(variant):
        base = checkpoint_path(dataset, horizon, warm_base(variant), seed)
        if not os.path.exists(os.path.join(ROOT, base)):
            raise FileNotFoundError(base)
        model_args = model_args.replace('--init_from auto', '--init_from ' + base.replace(os.sep, '/'))
    args = (
        '-u run.py --is_training 1 --root_path ./dataset/ --data_path {path} '
        '--model_id {prefix}_{key} --data {data} --features M --seq_len 96 '
        '--pred_len {horizon} --enc_in {enc} --cycle {cycle} {extra} {model_args}{protocol_flags} '
        '--itr 1 --random_seed {seed} --num_workers 0'
    ).format(path=cfg['path'], prefix=PROTOCOL['prefix'], key=key, data=cfg['data'],
             horizon=horizon, enc=cfg['enc'], cycle=cfg['cycle'], extra=cfg['extra'],
             model_args=model_args, protocol_flags=PROTOCOL['flags'], seed=seed)

    env = dict(os.environ, OMP_NUM_THREADS=str(threads),
               MKL_NUM_THREADS=str(threads), PYTHONIOENCODING='utf-8')
    started = time.time()
    process = subprocess.run([sys.executable] + args.split(), cwd=ROOT, env=env,
                             capture_output=True, text=True, encoding='utf-8')
    output = process.stdout + process.stderr
    with open(os.path.join(LOG, key + '.log'), 'w', encoding='utf-8') as handle:
        handle.write(args + '\n' + output)

    parsed = parse_run_output(output)
    if process.returncode != 0 or parsed is None:
        return key, None
    return key, {
        'key': key,
        'dataset': dataset,
        'pred_len': horizon,
        'variant': variant,
        'seed': seed,
        **parsed,
        'selection_metric': 'vali_mse',
        'protocol': PROTOCOL['name'],
        'epochs': len(re.findall(r'Epoch: \d+ cost time', output)),
        'seconds': round(time.time() - started, 1),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['screen', 'full'], default='screen')
    parser.add_argument('--only', default='')
    parser.add_argument('--variants', default='GTR,GTA,APCM')
    parser.add_argument('--seeds', default='',
                        help='comma-separated seeds; default: 2024 for screen, 2024,2025,2026 for full')
    parser.add_argument('--pred_lens', default='',
                        help='optional comma-separated forecast horizons')
    parser.add_argument('--threads', type=int, default=5)
    parser.add_argument('--protocol', choices=sorted(PROTOCOLS), default='v2',
                        help='v2: original shuffled validation (results_apcm_mse); '
                             'v3: fixed-order validation without drop_last (results_valfix)')
    args = parser.parse_args()
    use_protocol(args.protocol)

    variants = [x for x in args.variants.split(',') if x]
    seeds = [int(x) for x in args.seeds.split(',') if x]
    pred_lens = [int(x) for x in args.pred_lens.split(',') if x]
    jobs = build_jobs(args.stage, args.only, variants, seeds or None, pred_lens or None)
    os.makedirs(LOG, exist_ok=True)
    done = completed_keys()
    jobs = [job for job in jobs if job_key(*job) not in done]
    print('{} jobs to run (results are resumable)'.format(len(jobs)), flush=True)

    def record(result):
        with open(os.path.join(OUT, 'runs.jsonl'), 'a', encoding='utf-8', newline='') as handle:
            handle.write(json.dumps(result) + '\n')
        done.add(result['key'])

    for index, job in enumerate(jobs, 1):
        dataset, horizon, variant, seed = job
        if needs_warm_base(variant) and not os.path.exists(
                os.path.join(ROOT, checkpoint_path(dataset, horizon, warm_base(variant), seed))):
            # The warm start needs the trained baseline checkpoint: train it
            # first.  A retrain may differ slightly from an earlier recorded
            # run, so it is recorded under its own key; the paired comparison
            # must use the baseline the warm start actually loaded.
            base_variant = warm_base(variant)
            print('[{}/{}] training missing {} checkpoint first'.format(
                index, len(jobs), base_variant), flush=True)
            base_key, base_result = run_one(dataset, horizon, base_variant, seed, args.threads)
            if base_result is None:
                print('[{}/{}] FAILED {} (see log)'.format(index, len(jobs), base_key), flush=True)
                continue
            if base_key in done:
                base_result['key'] = base_key + '_ckpt'
                base_result['variant'] = base_variant + '-ckpt'
            record(base_result)
        key, result = run_one(*job, args.threads)
        if result is None:
            print('[{}/{}] FAILED {} (see log)'.format(index, len(jobs), key), flush=True)
            continue
        record(result)
        print('[{}/{}] {} mse={:.4f} mae={:.4f}'.format(
            index, len(jobs), key, result['mse'], result['mae']), flush=True)


if __name__ == '__main__':
    main()
