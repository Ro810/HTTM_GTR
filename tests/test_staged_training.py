from types import SimpleNamespace

import torch

from exp.exp_main import Exp_Main
from models import GTR, GTRAPCM
from utils.tools import adjust_learning_rate


def configs(**overrides):
    values = dict(
        model='GTRAPCM', seq_len=24, pred_len=12, enc_in=7, cycle=24, d_model=32,
        dropout=0.0, use_revin=1, individual=0, gtr_agg=0, apcm_patch_len=8,
        apcm_dim=16, apcm_latents=4, apcm_dropout=0.0, apcm_temperature=0.2,
        apcm_spectral=1, apcm_components=-1, learning_rate=0.001, lradj='type3',
        train_epochs=10, init_from='', freeze_base_epochs=3, base_lr_scale=0.1,
        use_gpu=False, use_multi_gpu=False,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def make_exp(cfg):
    exp = Exp_Main.__new__(Exp_Main)
    exp.args = cfg
    exp.device = torch.device('cpu')
    exp.model = GTRAPCM.Model(cfg)
    return exp


def test_warm_start_reproduces_the_baseline(tmp_path):
    cfg = configs()
    baseline = GTR.Model(cfg).eval()
    with torch.no_grad():
        for param in baseline.parameters():
            param.normal_(std=0.1)  # a "trained" baseline, not the seeded init
    path = tmp_path / 'checkpoint.pth'
    torch.save(baseline.state_dict(), path)

    exp = make_exp(configs(init_from=str(path)))
    exp._warm_start()
    exp.model.eval()
    x = torch.randn(3, cfg.seq_len, cfg.enc_in)
    cycle_index = torch.tensor([0, 5, 11])
    with torch.no_grad():
        torch.testing.assert_close(exp.model(x, cycle_index), baseline(x, cycle_index),
                                   rtol=0, atol=0)


def test_warm_start_rejects_a_checkpoint_of_another_model(tmp_path):
    other = GTR.Model(configs(enc_in=5))
    path = tmp_path / 'checkpoint.pth'
    torch.save(other.state_dict(), path)
    exp = make_exp(configs(init_from=str(path)))
    try:
        exp._warm_start()
    except (ValueError, RuntimeError):
        return
    raise AssertionError('expected the mismatched checkpoint to be rejected')


def test_staged_optimizer_freezes_then_scales_the_base():
    exp = make_exp(configs())
    optimizer = exp._select_optimizer()
    branch_group, base_group = optimizer.param_groups
    assert all(exp._is_branch_param(n) for n, p in exp.model.named_parameters()
               if any(p is q for q in branch_group['params']))
    assert not any(exp._is_branch_param(n) for n, p in exp.model.named_parameters()
                   if any(p is q for q in base_group['params']))

    exp._set_base_lr(optimizer, epoch=0)
    assert base_group['lr'] == 0.0 and branch_group['lr'] == 0.001

    # A step while frozen leaves every base parameter unchanged.
    before = {n: p.detach().clone() for n, p in exp.model.named_parameters()}
    x = torch.randn(4, 24, 7)
    exp.model(x, torch.tensor([0, 1, 2, 3])).square().mean().backward()
    optimizer.step()
    for name, param in exp.model.named_parameters():
        if not exp._is_branch_param(name):
            torch.testing.assert_close(param, before[name], rtol=0, atol=0)
    assert not torch.equal(exp.model.APCM.patch_decoder.weight,
                           before['APCM.patch_decoder.weight'])

    exp._set_base_lr(optimizer, epoch=3)
    assert abs(base_group['lr'] - 0.0001) < 1e-12


def test_learning_rate_schedule_keeps_the_group_scale():
    exp = make_exp(configs())
    optimizer = exp._select_optimizer()
    exp._set_base_lr(optimizer, epoch=3)
    adjust_learning_rate(optimizer, None, 4, exp.args, printout=False)
    branch_group, base_group = optimizer.param_groups
    assert abs(branch_group['lr'] - 0.001 * 0.8) < 1e-12
    assert abs(base_group['lr'] - 0.001 * 0.8 * 0.1) < 1e-12


def test_full_rate_base_follows_the_schedule_after_the_freeze():
    exp = make_exp(configs(base_lr_scale=1.0))
    optimizer = exp._select_optimizer()
    branch_group, base_group = optimizer.param_groups
    exp._set_base_lr(optimizer, epoch=2)
    assert base_group['lr'] == 0.0
    exp._set_base_lr(optimizer, epoch=3)
    adjust_learning_rate(optimizer, None, 4, exp.args, printout=False)
    exp._set_base_lr(optimizer, epoch=4)
    assert abs(base_group['lr'] - branch_group['lr']) < 1e-12
    assert abs(base_group['lr'] - 0.001 * 0.8) < 1e-12


def test_plain_training_keeps_a_single_parameter_group():
    exp = make_exp(configs(freeze_base_epochs=0, base_lr_scale=1.0))
    assert len(exp._select_optimizer().param_groups) == 1
