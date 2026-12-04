"""GTR with Adaptive Partial Channel Mixing (APCM).

APCM keeps the original GTR path unchanged and adds a lightweight, patch-wise
channel correction.  Unlike the single-token GTA ablation from the GTR paper,
APCM uses multiple latent channel groups and assigns channels to groups for each
sample and temporal patch.  Its cost is O(B * P * C * K * D), linear in the
number of channels C, rather than the O(C^2) cost of full channel attention.

The final correction projection is zero-initialized.  Therefore a newly created
GTRAPCM model starts with exactly the same function as GTR (given the same base
parameters), and the extra branch only departs from the baseline when training
finds a useful cross-channel signal.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.GTR import GTR, future_cycle


# Component-level mixing: with few channels, APCM mixes M frequency
# components of every channel ("virtual channels") instead of the raw series.
# The automatic rule targets at least COMPONENT_TOKENS tokens per patch and is
# shared by every dataset, so datasets with many channels get M = 1 and run
# exactly plain APCM.
COMPONENT_TOKENS = 64
MAX_COMPONENTS = 4


def resolve_components(setting, channels):
    """Number of frequency components per channel.

    setting = 0 disables the decomposition, a positive value fixes M, and -1
    applies the automatic rule M = min(MAX_COMPONENTS, ceil(COMPONENT_TOKENS / C)).
    """
    if setting == 0:
        return 1
    if setting > 0:
        return int(setting)
    if setting == -1:
        return max(1, min(MAX_COMPONENTS, -(-COMPONENT_TOKENS // channels)))
    raise ValueError('apcm_components must be -1, 0 or positive')


def band_edges(length, num_components):
    """Log-spaced rFFT bin edges that split [0, length // 2] into bands.

    The lowest band holds the mean and the trend, the highest one the
    short-period variation.  Duplicate edges are merged, so very short inputs
    may produce fewer bands than requested.
    """
    num_bins = length // 2 + 1
    edges = [0]
    for m in range(1, num_components):
        edge = int(round(num_bins ** (m / num_components)))
        if edges[-1] < edge < num_bins:
            edges.append(edge)
    edges.append(num_bins)
    return edges


def split_components(x, edges):
    """Split x (B, C, T) into band-limited components (B, C, M, T).

    The bands partition the rFFT bins, so the components sum back to x.
    """
    length = x.shape[-1]
    spectrum = torch.fft.rfft(x, dim=-1)
    parts = []
    for start, stop in zip(edges[:-1], edges[1:]):
        band = torch.zeros_like(spectrum)
        band[..., start:stop] = spectrum[..., start:stop]
        parts.append(torch.fft.irfft(band, n=length, dim=-1))
    return torch.stack(parts, dim=2)


class AdaptivePartialChannelMixer(nn.Module):
    """Patch-wise, permutation-equivariant channel mixer with latent groups."""

    def __init__(self, patch_len=16, hidden_dim=32, num_latents=8,
                 dropout=0.1, temperature=0.2, spectral=True, num_channels=0,
                 mix_time=0, num_patches=0, num_components=1, seq_len=0):
        super().__init__()
        if patch_len <= 0:
            raise ValueError('apcm_patch_len must be positive')
        if hidden_dim <= 0:
            raise ValueError('apcm_dim must be positive')
        if num_latents <= 0:
            raise ValueError('apcm_latents must be positive')
        if temperature <= 0:
            raise ValueError('apcm_temperature must be positive')

        self.patch_len = patch_len
        self.hidden_dim = hidden_dim
        self.num_latents = num_latents
        self.temperature = temperature
        self.spectral = spectral

        spectral_dim = patch_len // 2 + 1 if spectral else 0
        self.patch_encoder = nn.Sequential(
            nn.Linear(patch_len + spectral_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.latent_queries = nn.Parameter(torch.empty(num_latents, hidden_dim))
        nn.init.normal_(self.latent_queries, std=hidden_dim ** -0.5)

        # A sample/patch/channel-specific gate prevents forced channel mixing.
        self.gate = nn.Linear(hidden_dim, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

        self.dropout = nn.Dropout(dropout)
        self.patch_decoder = nn.Linear(hidden_dim, patch_len)
        # Baseline-preserving initialization: APCM initially contributes zero.
        nn.init.zeros_(self.patch_decoder.weight)
        nn.init.zeros_(self.patch_decoder.bias)

        # Optional channel identity (APCM-NE).  Plain APCM is permutation-
        # equivariant: it groups channels only by how a patch looks, so it cannot
        # learn fixed relations such as "sensor A feeds sensor B".  Each channel
        # gets a learnable embedding that adds a static routing score, in the
        # spirit of the adaptive adjacency of Graph WaveNet and the spatial
        # identity of STID.  The mixing weight starts at 0, so APCM-NE begins
        # exactly at plain APCM.  Created last so the parameters above keep the
        # same seeded initialization as plain APCM.
        self.node_emb = None
        if num_channels > 0:
            self.node_emb = nn.Parameter(torch.empty(num_channels, hidden_dim))
            nn.init.normal_(self.node_emb, std=hidden_dim ** -0.5)
            self.node_weight = nn.Parameter(torch.zeros(1))

        # Optional channel-time grouping.  Plain APCM groups the C channels of
        # each patch separately, so with few channels (C <= K) the grouping
        # degenerates and lagged relations ("load now, oil temperature later")
        # are invisible.  Channel-time grouping pools all C*P channel-patch
        # tokens of the look-back window into K latent groups, with a learnable
        # patch position so a group can tell early patches from late ones.
        # Only the observed window is mixed, so no future information leaks.
        #   mix_time=0: plain APCM (per-patch groups only).
        #   mix_time=1: CT-APCM, the per-patch groups are replaced by
        #               window-wide groups.
        #   mix_time=2: CT-APCM hybrid, plain APCM plus a second, window-wide
        #               branch with its own queries and zero-initialized
        #               decoder, so it starts exactly at plain APCM.
        # Created last to keep the seeded initialization above unchanged.
        if mix_time not in (0, 1, 2):
            raise ValueError('apcm_mix_time must be 0, 1 or 2')
        self.mix_time = int(mix_time)
        self.patch_pos = None
        self.time_queries = None
        self.time_decoder = None
        if self.mix_time:
            if num_patches <= 0:
                raise ValueError('apcm_mix_time needs the number of patches')
            self.patch_pos = nn.Parameter(torch.empty(num_patches, hidden_dim))
            nn.init.normal_(self.patch_pos, std=hidden_dim ** -0.5)
        if self.mix_time == 2:
            self.time_queries = nn.Parameter(torch.empty(num_latents, hidden_dim))
            nn.init.normal_(self.time_queries, std=hidden_dim ** -0.5)
            self.time_decoder = nn.Linear(hidden_dim, patch_len)
            nn.init.zeros_(self.time_decoder.weight)
            nn.init.zeros_(self.time_decoder.bias)

        # Optional component-level mixing.  Each channel is split into M
        # frequency bands; the C*M band signals are mixed as tokens, and the
        # corrections of a channel's bands are summed back.  A learnable band
        # embedding tells the groups which band a token carries.  With M = 1
        # nothing is created and the mixer is exactly plain APCM.  Created last
        # to keep the seeded initialization above unchanged.
        self.band_edges = None
        self.band_emb = None
        if num_components > 1:
            if num_channels > 0:
                raise ValueError('apcm_components cannot be combined with apcm_node_emb')
            if seq_len <= 0:
                raise ValueError('apcm_components needs the input length')
            self.band_edges = band_edges(seq_len, num_components)
            self.band_emb = nn.Parameter(
                torch.empty(len(self.band_edges) - 1, hidden_dim))
            nn.init.normal_(self.band_emb, std=hidden_dim ** -0.5)

        # Kept for post-hoc analysis; populated with detached tensors in forward.
        self.last_channel_to_latent = None
        self.last_gate = None

    def _group(self, h, queries, window):
        """Soft-group the tokens h (B, P, C, D) with K latent queries.

        window=False writes the C channels of each patch into that patch's own
        K groups; window=True writes all P*C channel-patch tokens into K groups
        shared by the whole window.  Each token then reads back from the groups
        it matches best.  Returns the read-back tokens and the write weights.
        """
        batch, num_patches, channels, _ = h.shape
        # Soft clustering: every latent selects relevant channel tokens.
        h_norm = F.normalize(h, dim=-1)
        q_norm = F.normalize(queries, dim=-1)
        scores = torch.einsum('bpcd,kd->bpck', h_norm, q_norm)
        # h and q are unit-normalized already; temperature alone controls the
        # softness.  A second sqrt(D) scale would make large-C assignments
        # almost uniform and collapse the latent groups.
        if self.node_emb is not None:
            if self.node_emb.shape[0] != channels:
                raise ValueError('apcm_node_emb was built for {} channels, got {}'.format(
                    self.node_emb.shape[0], channels))
            # Static channel-to-group affinity, shared by all samples and patches.
            static = F.normalize(self.node_emb, dim=-1) @ q_norm.t()  # (C, K)
            scores = scores + self.node_weight * static
        scores = scores / self.temperature
        # Each token reads from the latent groups it most closely matches.
        latent_for_channel = F.softmax(scores, dim=-1)  # normalize over groups
        self.last_latent_for_channel = latent_for_channel.detach()  # read weights, for plots
        if window:
            flat = scores.reshape(batch, num_patches * channels, -1)
            channel_to_latent = F.softmax(flat, dim=1).view_as(scores)
            latent_tokens = torch.einsum('bpck,bpcd->bkd', channel_to_latent, h)
            mixed = torch.einsum('bpck,bkd->bpcd', latent_for_channel, latent_tokens)
        else:
            channel_to_latent = F.softmax(scores, dim=2)  # normalize over channels
            latent_tokens = torch.einsum('bpck,bpcd->bpkd', channel_to_latent, h)
            mixed = torch.einsum('bpck,bpkd->bpcd', latent_for_channel, latent_tokens)
        return mixed, channel_to_latent

    def forward(self, x):
        """Return a cross-channel correction for x shaped (B, C, T)."""
        if self.band_edges is not None:
            batch, channels, length = x.shape
            components = split_components(x, self.band_edges)  # (B, C, M, T)
            num_bands = components.shape[2]
            correction = self._mix(components.reshape(batch, channels * num_bands, length))
            return correction.view(batch, channels, num_bands, length).sum(dim=2)
        return self._mix(x)

    def _mix(self, x):
        """Mix the tokens of x shaped (B, N, T); N is C or C*M."""
        batch, channels, length = x.shape
        pad = (-length) % self.patch_len
        if pad:
            # Replication avoids injecting artificial zeros at the final patch.
            x = F.pad(x, (0, pad), mode='replicate')

        patches = x.unfold(-1, self.patch_len, self.patch_len)
        # (B, C, P, L) -> (B, P, C, L)
        patches = patches.permute(0, 2, 1, 3).contiguous()

        if self.spectral:
            spectrum = torch.log1p(torch.abs(torch.fft.rfft(patches, dim=-1)))
            encoded_input = torch.cat([patches, spectrum], dim=-1)
        else:
            encoded_input = patches
        h = self.patch_encoder(encoded_input)  # (B, P, C, D)
        if self.band_emb is not None:
            # Tokens are ordered channel-major: (c0 b0, c0 b1, ..., c1 b0, ...).
            num_bands = self.band_emb.shape[0]
            h = h + self.band_emb.repeat(channels // num_bands, 1)[None, None]
        h_time = None
        if self.patch_pos is not None:
            if self.patch_pos.shape[0] != h.shape[1]:
                raise ValueError('apcm_mix_time was built for {} patches, got {}'.format(
                    self.patch_pos.shape[0], h.shape[1]))
            h_time = h + self.patch_pos[None, :, None, :]
        if self.mix_time == 1:
            h = h_time

        # The window-wide branch replaces (mix_time=1) or complements
        # (mix_time=2) the per-patch grouping.
        mixed, channel_to_latent = self._group(h, self.latent_queries,
                                               window=self.mix_time == 1)
        gate = torch.sigmoid(self.gate(h))
        correction = self.patch_decoder(self.dropout((mixed - h) * gate))
        if self.mix_time == 2:
            mixed_time, _ = self._group(h_time, self.time_queries, window=True)
            correction = correction + self.time_decoder(
                self.dropout((mixed_time - h_time) * gate))
        # (B, P, C, L) -> (B, C, P*L) -> original length
        correction = correction.permute(0, 2, 1, 3).contiguous()
        correction = correction.view(batch, channels, -1)[..., :length]

        self.last_channel_to_latent = channel_to_latent.detach()
        self.last_gate = gate.detach()
        return correction


def build_branch(configs, channels, seq_len):
    """Channel-mixing branch configured by the --apcm_* flags.

    Shared by GTR-APCM and by the other GTR hosts (DLinear, PatchTST,
    iTransformer) so every host gets the identical correction module.
    """
    patch_len = getattr(configs, 'apcm_patch_len', 16)
    return AdaptivePartialChannelMixer(
        patch_len=patch_len,
        hidden_dim=getattr(configs, 'apcm_dim', 32),
        num_latents=getattr(configs, 'apcm_latents', 8),
        dropout=getattr(configs, 'apcm_dropout', 0.1),
        temperature=getattr(configs, 'apcm_temperature', 0.2),
        spectral=bool(getattr(configs, 'apcm_spectral', 1)),
        num_channels=channels if getattr(configs, 'apcm_node_emb', 0) else 0,
        mix_time=int(getattr(configs, 'apcm_mix_time', 0)),
        num_patches=-(-seq_len // patch_len),
        num_components=resolve_components(
            int(getattr(configs, 'apcm_components', 0)), channels),
        seq_len=seq_len,
    )


class Model(nn.Module):
    """Original GTR backbone plus a baseline-preserving APCM correction."""

    def __init__(self, configs):
        super().__init__()

        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.cycle_len = configs.cycle
        self.d_model = configs.d_model
        self.dropout = configs.dropout
        self.use_revin = configs.use_revin
        self.individual = configs.individual
        self.future_cycle = bool(getattr(configs, 'future_cycle', 0))

        # Keep this construction order identical to models/GTR.py so the base
        # parameters have identical initialization for the same random seed.
        self.Q = nn.Parameter(torch.zeros(self.cycle_len, self.enc_in), requires_grad=True)
        self.GTR = GTR(d_series=self.seq_len, c=self.enc_in, CI=self.individual)
        self.GTR.agg = bool(getattr(configs, 'gtr_agg', 0))
        self.input_proj = nn.Linear(self.seq_len, self.d_model)
        self.model = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
        )
        self.output_proj = nn.Sequential(
            nn.Dropout(self.dropout),
            nn.Linear(self.d_model, self.pred_len),
        )

        # Construct APCM last so it cannot perturb the seeded initialization of
        # the original GTR parameters above.
        self.APCM = build_branch(configs, self.enc_in, self.seq_len)

        # Optional channel identity in the forecasting head (APCM-CE).  GTR
        # shares one MLP across all channels, so two sensors with the same
        # normalized window must get the same forecast.  A learnable per-channel
        # offset in the d_model space lets the shared head specialize per
        # channel (as in STID / channel-identity embeddings).  Zero init keeps
        # the start point identical to plain APCM; created last to keep the
        # seeded initialization of everything above unchanged.
        self.channel_emb = None
        if getattr(configs, 'chan_emb', 0):
            self.channel_emb = nn.Parameter(torch.zeros(self.enc_in, self.d_model))

    def forward(self, x, cycle_index):
        if self.use_revin:
            seq_mean = torch.mean(x, dim=1, keepdim=True)
            seq_var = torch.var(x, dim=1, keepdim=True) + 1e-5
            x = (x - seq_mean) / torch.sqrt(seq_var)

        gather_index = (cycle_index.view(-1, 1) +
                        torch.arange(self.seq_len, device=cycle_index.device).view(1, -1)) % self.cycle_len
        query_input = self.Q[gather_index].permute(0, 2, 1)

        x_input = x.permute(0, 2, 1)  # (B, C, T)
        if self.future_cycle:
            # Model only what the retrieved cycle does not explain (see GTR.py).
            x_input = x_input - query_input
        global_information = self.GTR(x_input, query_input)

        gtr_features = x_input + global_information
        enhanced_features = gtr_features + self.APCM(gtr_features)

        input_proj = self.input_proj(enhanced_features)
        if self.channel_emb is not None:
            input_proj = input_proj + self.channel_emb  # (B, C, D) + (C, D)
        hidden = self.model(input_proj)
        output = self.output_proj(hidden + input_proj).permute(0, 2, 1)
        if self.future_cycle:
            output = output + future_cycle(self.Q, cycle_index, self.seq_len, self.pred_len)

        if self.use_revin:
            output = output * torch.sqrt(seq_var) + seq_mean
        return output
