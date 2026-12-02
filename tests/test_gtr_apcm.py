from types import SimpleNamespace

import torch

from models import GTR, GTRAPCM


def configs(**overrides):
    values = dict(
        seq_len=24,
        pred_len=12,
        enc_in=7,
        cycle=24,
        d_model=32,
        dropout=0.0,
        use_revin=1,
        individual=0,
        gtr_agg=0,
        apcm_patch_len=8,
        apcm_dim=16,
        apcm_latents=4,
        apcm_dropout=0.0,
        apcm_temperature=0.2,
        apcm_spectral=1,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def test_apcm_starts_exactly_at_gtr_baseline():
    cfg = configs()
    torch.manual_seed(123)
    baseline = GTR.Model(cfg).eval()
    torch.manual_seed(123)
    proposed = GTRAPCM.Model(cfg).eval()

    x = torch.randn(3, cfg.seq_len, cfg.enc_in)
    cycle_index = torch.tensor([0, 3, 9])
    with torch.no_grad():
        expected = baseline(x, cycle_index)
        actual = proposed(x, cycle_index)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_apcm_shape_and_correction_gradient():
    cfg = configs(seq_len=25, apcm_patch_len=8)
    model = GTRAPCM.Model(cfg).train()
    x = torch.randn(2, cfg.seq_len, cfg.enc_in)
    cycle_index = torch.tensor([0, 4])

    output = model(x, cycle_index)
    assert output.shape == (2, cfg.pred_len, cfg.enc_in)
    output.square().mean().backward()
    gradient = model.APCM.patch_decoder.weight.grad
    assert gradient is not None
    assert torch.isfinite(gradient).all()
    assert gradient.abs().sum() > 0


def test_apcm_node_emb_starts_exactly_at_apcm_and_gtr():
    cfg = configs()
    torch.manual_seed(7)
    baseline = GTR.Model(cfg).eval()
    torch.manual_seed(7)
    plain = GTRAPCM.Model(cfg).eval()
    torch.manual_seed(7)
    with_ne = GTRAPCM.Model(configs(apcm_node_emb=1)).eval()

    # The shared parameters get the same seeded values with and without NE.
    plain_state = plain.state_dict()
    for name, value in with_ne.state_dict().items():
        if name in plain_state:
            torch.testing.assert_close(value, plain_state[name], rtol=0, atol=0)

    x = torch.randn(3, cfg.seq_len, cfg.enc_in)
    cycle_index = torch.tensor([1, 5, 11])
    with torch.no_grad():
        expected = baseline(x, cycle_index)
        torch.testing.assert_close(plain(x, cycle_index), expected, rtol=0, atol=0)
        torch.testing.assert_close(with_ne(x, cycle_index), expected, rtol=0, atol=0)


def test_apcm_node_emb_receives_gradient_once_mixing_is_active():
    cfg = configs(apcm_node_emb=1)
    model = GTRAPCM.Model(cfg).train()
    mixer = model.APCM
    with torch.no_grad():
        # Simulate a few optimizer steps: decoder and static weight move off 0.
        mixer.patch_decoder.weight.normal_(std=0.1)
        mixer.node_weight.fill_(0.5)
    x = torch.randn(2, cfg.seq_len, cfg.enc_in)
    model(x, torch.tensor([0, 4])).square().mean().backward()
    for grad in (mixer.node_emb.grad, mixer.node_weight.grad):
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0


def test_apcm_node_emb_rejects_wrong_channel_count():
    model = GTRAPCM.Model(configs(apcm_node_emb=1))
    try:
        model.APCM(torch.randn(2, 5, 24))
    except ValueError:
        return
    raise AssertionError('expected a ValueError for a channel-count mismatch')


def _activate_time_branch(mixer):
    """Move the decoder(s) of the window-wide grouping off their zero init."""
    with torch.no_grad():
        decoder = mixer.time_decoder if mixer.mix_time == 2 else mixer.patch_decoder
        decoder.weight.normal_(std=0.1)


def test_mix_time_starts_exactly_at_apcm_and_gtr():
    for mode in (1, 2):
        cfg = configs(seq_len=25)
        torch.manual_seed(11)
        baseline = GTR.Model(cfg).eval()
        torch.manual_seed(11)
        plain = GTRAPCM.Model(cfg).eval()
        torch.manual_seed(11)
        with_ct = GTRAPCM.Model(configs(seq_len=25, apcm_mix_time=mode)).eval()

        # The shared parameters get the same seeded values with and without CT.
        plain_state = plain.state_dict()
        for name, value in with_ct.state_dict().items():
            if name in plain_state:
                torch.testing.assert_close(value, plain_state[name], rtol=0, atol=0)

        x = torch.randn(3, cfg.seq_len, cfg.enc_in)
        cycle_index = torch.tensor([2, 6, 10])
        with torch.no_grad():
            expected = baseline(x, cycle_index)
            torch.testing.assert_close(with_ct(x, cycle_index), expected, rtol=0, atol=0)


def test_hybrid_equals_plain_apcm_while_time_branch_is_zero():
    # Even after APCM itself has learned something, the hybrid adds nothing
    # until its own window-wide decoder moves off zero.
    torch.manual_seed(5)
    plain = GTRAPCM.Model(configs()).eval()
    torch.manual_seed(5)
    hybrid = GTRAPCM.Model(configs(apcm_mix_time=2)).eval()
    with torch.no_grad():
        plain.APCM.patch_decoder.weight.normal_(std=0.1)
        plain.APCM.gate.weight.normal_(std=0.1)
    hybrid.load_state_dict(plain.state_dict(), strict=False)

    x = torch.randn(3, 24, 7)
    cycle_index = torch.tensor([0, 7, 13])
    with torch.no_grad():
        torch.testing.assert_close(hybrid(x, cycle_index), plain(x, cycle_index),
                                   rtol=0, atol=0)


def test_mix_time_mixes_across_patches_and_channels():
    for mode in (1, 2):
        cfg = configs(apcm_mix_time=mode)
        mixer = GTRAPCM.Model(cfg).APCM.eval()
        _activate_time_branch(mixer)
        x = torch.randn(1, cfg.enc_in, cfg.seq_len)
        x_changed = x.clone()
        # Change only the first patch of channel 0.
        x_changed[0, 0, :cfg.apcm_patch_len] += 3.0
        with torch.no_grad():
            delta = mixer(x_changed) - mixer(x)
        # The last patch of another channel must react: information crossed
        # both the channel and the time axis.  Plain APCM cannot do this.
        assert delta[0, 1, -cfg.apcm_patch_len:].abs().sum() > 0


def test_plain_apcm_does_not_mix_across_patches():
    cfg = configs()
    mixer = GTRAPCM.Model(cfg).APCM.eval()
    with torch.no_grad():
        mixer.patch_decoder.weight.normal_(std=0.1)
    x = torch.randn(1, cfg.enc_in, cfg.seq_len)
    x_changed = x.clone()
    x_changed[0, 0, :cfg.apcm_patch_len] += 3.0
    with torch.no_grad():
        delta = mixer(x_changed) - mixer(x)
    assert delta[0, 1, -cfg.apcm_patch_len:].abs().sum() == 0


def test_mix_time_is_channel_permutation_equivariant():
    for mode in (1, 2):
        cfg = configs(apcm_mix_time=mode)
        mixer = GTRAPCM.Model(cfg).APCM.eval()
        _activate_time_branch(mixer)
        with torch.no_grad():
            mixer.patch_decoder.weight.normal_(std=0.1)
        x = torch.randn(2, cfg.enc_in, cfg.seq_len)
        perm = torch.randperm(cfg.enc_in)
        with torch.no_grad():
            torch.testing.assert_close(mixer(x[:, perm]), mixer(x)[:, perm],
                                       rtol=1e-5, atol=1e-6)


def test_mix_time_receives_gradient_once_mixing_is_active():
    for mode in (1, 2):
        cfg = configs(apcm_mix_time=mode)
        model = GTRAPCM.Model(cfg).train()
        _activate_time_branch(model.APCM)
        x = torch.randn(2, cfg.seq_len, cfg.enc_in)
        model(x, torch.tensor([0, 4])).square().mean().backward()
        params = [model.APCM.patch_pos]
        if mode == 2:
            params.append(model.APCM.time_queries)
        for param in params:
            grad = param.grad
            assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0


def test_component_rule_is_shared_by_all_datasets():
    rule = GTRAPCM.resolve_components
    # ETT (7), Weather (21): four bands; Solar (137), PEMS, Traffic: plain APCM.
    assert [rule(-1, c) for c in (7, 21, 137, 170, 862, 883)] == [4, 4, 1, 1, 1, 1]
    assert rule(0, 7) == 1 and rule(3, 7) == 3


def test_components_sum_back_to_the_input():
    x = torch.randn(2, 5, 96, dtype=torch.float64)
    edges = GTRAPCM.band_edges(96, 4)
    assert edges[0] == 0 and edges[-1] == 49 and len(edges) == 5
    parts = GTRAPCM.split_components(x, edges)
    assert parts.shape == (2, 5, 4, 96)
    torch.testing.assert_close(parts.sum(dim=2), x, rtol=0, atol=1e-10)


def test_components_start_exactly_at_gtr():
    cfg = configs(apcm_components=-1)
    torch.manual_seed(21)
    baseline = GTR.Model(configs()).eval()
    torch.manual_seed(21)
    plain = GTRAPCM.Model(configs()).eval()
    torch.manual_seed(21)
    model = GTRAPCM.Model(cfg).eval()
    assert model.APCM.band_emb is not None

    plain_state = plain.state_dict()
    for name, value in model.state_dict().items():
        if name in plain_state:
            torch.testing.assert_close(value, plain_state[name], rtol=0, atol=0)

    x = torch.randn(3, cfg.seq_len, cfg.enc_in)
    cycle_index = torch.tensor([1, 4, 9])
    with torch.no_grad():
        torch.testing.assert_close(model(x, cycle_index), baseline(x, cycle_index),
                                   rtol=0, atol=0)


def test_components_auto_is_plain_apcm_on_many_channels():
    torch.manual_seed(3)
    plain = GTRAPCM.Model(configs(enc_in=70)).eval()
    torch.manual_seed(3)
    auto = GTRAPCM.Model(configs(enc_in=70, apcm_components=-1)).eval()
    assert auto.APCM.band_emb is None
    with torch.no_grad():
        plain.APCM.patch_decoder.weight.normal_(std=0.1)
    auto.load_state_dict(plain.state_dict())
    x = torch.randn(2, 24, 70)
    cycle_index = torch.tensor([0, 5])
    with torch.no_grad():
        torch.testing.assert_close(auto(x, cycle_index), plain(x, cycle_index),
                                   rtol=0, atol=0)


def test_fixed_components_apply_and_start_at_gtr_on_many_channels():
    torch.manual_seed(8)
    baseline = GTR.Model(configs(enc_in=70)).eval()
    torch.manual_seed(8)
    model = GTRAPCM.Model(configs(enc_in=70, apcm_components=4)).eval()
    assert model.APCM.band_emb is not None and model.APCM.band_emb.shape[0] == 4
    x = torch.randn(2, 24, 70)
    cycle_index = torch.tensor([0, 5])
    with torch.no_grad():
        torch.testing.assert_close(model(x, cycle_index), baseline(x, cycle_index),
                                   rtol=0, atol=0)


def test_components_are_channel_permutation_equivariant():
    cfg = configs(apcm_components=-1)
    mixer = GTRAPCM.Model(cfg).APCM.eval()
    with torch.no_grad():
        mixer.patch_decoder.weight.normal_(std=0.1)
    x = torch.randn(2, cfg.enc_in, cfg.seq_len)
    perm = torch.randperm(cfg.enc_in)
    with torch.no_grad():
        torch.testing.assert_close(mixer(x[:, perm]), mixer(x)[:, perm],
                                   rtol=1e-5, atol=1e-6)


def test_components_receive_gradient_once_mixing_is_active():
    cfg = configs(apcm_components=-1)
    model = GTRAPCM.Model(cfg).train()
    with torch.no_grad():
        model.APCM.patch_decoder.weight.normal_(std=0.1)
    x = torch.randn(2, cfg.seq_len, cfg.enc_in)
    model(x, torch.tensor([0, 4])).square().mean().backward()
    grad = model.APCM.band_emb.grad
    assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0


def test_components_reject_node_embedding():
    try:
        GTRAPCM.Model(configs(apcm_components=-1, apcm_node_emb=1))
    except ValueError:
        return
    raise AssertionError('expected a ValueError for components with node_emb')


def test_default_loss_matches_author_mse():
    import torch.nn as nn
    from utils.losses import ForecastLoss
    pred, true = torch.randn(4, 12, 7), torch.randn(4, 12, 7)
    assert torch.allclose(ForecastLoss('mse', 0.0)(pred, true), nn.MSELoss()(pred, true))
    # Pure frequency loss and mixed losses are finite and differentiable.
    pred.requires_grad_(True)
    for kind in ('mae', 'huber', 'mse_mae'):
        loss = ForecastLoss(kind, 0.5)(pred, true)
        loss.backward()
        assert torch.isfinite(loss)


def test_channel_embedding_starts_at_apcm():
    cfg = configs()
    torch.manual_seed(7)
    plain = GTRAPCM.Model(cfg).eval()
    torch.manual_seed(7)
    with_ce = GTRAPCM.Model(configs(chan_emb=1)).eval()
    x = torch.randn(2, cfg.seq_len, cfg.enc_in)
    idx = torch.tensor([1, 5])
    with torch.no_grad():
        assert torch.allclose(plain(x, idx), with_ce(x, idx))
    assert with_ce.channel_emb.shape == (cfg.enc_in, cfg.d_model)


def test_future_cycle_starts_exactly_at_gtr_baseline():
    torch.manual_seed(11)
    baseline = GTR.Model(configs()).eval()
    x = torch.randn(3, 24, 7)
    idx = torch.tensor([0, 7, 23])
    for model_cls in (GTR, GTRAPCM):
        torch.manual_seed(11)
        model = model_cls.Model(configs(future_cycle=1)).eval()
        with torch.no_grad():
            torch.testing.assert_close(model(x, idx), baseline(x, idx), rtol=0, atol=0)


def test_future_cycle_adds_q_of_the_forecast_window():
    # With the forecasting head silenced the output must be exactly the
    # retrieved cycle at positions cycle_index + seq_len ... + seq_len + pred_len.
    cfg = configs(future_cycle=1, use_revin=0)
    for model_cls in (GTR, GTRAPCM):
        model = model_cls.Model(cfg).eval()
        with torch.no_grad():
            model.Q.copy_(torch.randn_like(model.Q))
            model.output_proj[1].weight.zero_()
            model.output_proj[1].bias.zero_()
        idx = torch.tensor([0, 5])
        with torch.no_grad():
            out = model(torch.randn(2, cfg.seq_len, cfg.enc_in), idx)
        for b, start in enumerate(idx.tolist()):
            rows = [(start + cfg.seq_len + t) % cfg.cycle for t in range(cfg.pred_len)]
            torch.testing.assert_close(out[b], model.Q[rows])


def test_future_cycle_gives_q_a_gradient_through_the_output():
    model = GTR.Model(configs(future_cycle=1)).train()
    model(torch.randn(2, 24, 7), torch.tensor([0, 4])).square().mean().backward()
    assert model.Q.grad is not None and model.Q.grad.abs().sum() > 0


def test_model_ema_averages_and_swaps_back():
    from utils.tools import ModelEMA
    model = torch.nn.Linear(2, 1)
    with torch.no_grad():
        model.weight.fill_(1.0)
    ema = ModelEMA(model, decay=0.5)
    with torch.no_grad():
        model.weight.fill_(3.0)
    ema.update(model)  # warm-up decay = min(0.5, 2/11) = 2/11
    expected = 1.0 * 2 / 11 + 3.0 * 9 / 11
    torch.testing.assert_close(ema.shadow['weight'], torch.full((1, 2), expected))
    ema.swap(model)
    torch.testing.assert_close(model.weight.data, torch.full((1, 2), expected))
    ema.swap(model)
    torch.testing.assert_close(model.weight.data, torch.full((1, 2), 3.0))
