"""BF16 MOSS-Image calibration only. No image decoder or ComfyUI imports."""
import math
import json
import inspect as introspection
from functools import lru_cache
from contextlib import nullcontext
import torch as t
from torch import nn
from torch.nn import functional as F
import comfy_kitchen as ck
from safetensors import safe_open

from baseline import inspect
from codec import open_weights
from calibration import collect
from settings import CAL, EMBEDDINGS, check_embeddings


# Match the reference worker's kernel selection, scoped to this conversion process.
def configure():
    ck.registry.disable('triton')
    if t.version.cuda and int(t.version.cuda.split('.')[0]) < 13:
        ck.registry.disable('cuda')


@lru_cache(maxsize=1)
def supports_priority():
    from torch.nn.attention import sdpa_kernel
    return 'set_priority' in introspection.signature(sdpa_kernel).parameters


def attention_context():
    from torch.nn.attention import SDPBackend as backend, sdpa_kernel
    if not supports_priority():
        return nullcontext()
    return sdpa_kernel([backend.FLASH_ATTENTION, backend.CUDNN_ATTENTION,
                        backend.EFFICIENT_ATTENTION, backend.MATH], set_priority=True)


def execution_info():
    return dict(attention='torch SDPA', calibration_backend='native-v1',
                matmul=t.get_float32_matmul_precision())


def release():
    t.cuda.empty_cache()


def encode_text(c, texts, progress):
    check_embeddings(texts)
    out = {}
    with safe_open(str(EMBEDDINGS), framework='pt') as data:
        prompts = json.loads(data.metadata()['prompts'])
        if prompts != ['', *CAL]:
            raise ValueError('Prompt data mismatch / 標準プロンプトと同梱データが一致しません')
        for n, text in enumerate(texts, 1):
            out[text] = data.get_tensor(str(prompts.index(text))).to(device='cuda', dtype=t.bfloat16)
            progress('text', n, len(texts), 'Qwen3.5 · cached')
    return out


def positions(side, length, device):
    # Four rotary axes: reference, sequence, centered row and centered column.
    count = side ** 2
    xy = t.arange(side, device=device) - (side - 1) / 2
    coords = t.zeros(count + length, 4, device=device)
    coords[:count, 1] = length
    coords[:count, 2] = xy.repeat_interleave(side)
    coords[:count, 3] = xy.repeat(side)
    coords[count:, 1] = t.arange(length, device=device)
    freq = 1 / (10000 ** (t.arange(16, device=device, dtype=t.float64) / 16))
    phase = (coords.double().unsqueeze(-1) * freq).flatten(1)
    cs, sn = phase.cos(), phase.sin()
    return t.stack((cs, -sn, sn, cs), -1).float().view(1, -1, 1, 64, 2, 2)


def modulate(x, norm, scale, shift):
    return ck.rms_adaln(x, norm.weight * (1 + scale) - 1, shift, norm.eps)


def situ(up, gate):
    return (4 * t.tanh(gate / 4) * gate.sigmoid()) * (25 * t.tanh(up / 25))


class Block(nn.Module):
    def __init__(self, text=False):
        super().__init__()
        self.norm1 = nn.RMSNorm(3072, eps=1e-6)
        self.norm2 = nn.RMSNorm(3072, eps=1e-6)
        self.q_norm = nn.RMSNorm(128, eps=1e-6)
        self.k_norm = nn.RMSNorm(128, eps=1e-6)
        if text:
            self.qkv = nn.Linear(3072, 9216)
            self.proj = nn.Linear(3072, 3072)
            self.ffn_up = nn.Linear(3072, 8192)
            self.ffn_gate = nn.Linear(3072, 8192)
            self.ffn_down = nn.Linear(8192, 3072)
        else:
            self.proj = nn.ModuleDict(dict(qkv=nn.Linear(3072, 9216, bias=False),
                o=nn.Linear(3072, 3072, bias=False), ffn_up_gate=nn.Linear(3072, 16384, bias=False),
                ffn_down=nn.Linear(8192, 3072, bias=False)))

    def attend(self, packed, pe):
        q, k, v = packed.unflatten(-1, (3, 24, 128)).unbind(2)
        q, k = ck.rms_rope_split_half(q, k, pe, self.q_norm.weight, self.k_norm.weight, 1e-6)
        with attention_context() if q.numel() >= 131072 else nullcontext():
            y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        return y.transpose(1, 2).flatten(2)

    def text_features(self, x, pe):
        x = x + self.proj(self.attend(self.qkv(self.norm1(x)), pe))
        y = self.norm2(x)
        up, gate = self.ffn_up(y), self.ffn_gate(y)
        return x + self.ffn_down(situ(up, gate))

    def forward(self, x, mod, pe, options):
        shift, scale, gate, shift2, scale2, gate2 = mod
        qkv = self.proj['qkv'](modulate(x, self.norm1, scale, shift))
        x.addcmul_(self.proj['o'](self.attend(qkv, pe)), gate)
        del qkv
        pair = self.proj['ffn_up_gate'](modulate(x, self.norm2, scale2, shift2))
        return x.addcmul_(self.proj['ffn_down'](situ(*pair.chunk(2, dim=-1))), gate2)


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.video_embedder = nn.Linear(128, 3072)
        self.text_embedder = nn.Module()
        self.text_embedder.proj = nn.Linear(4096, 3072)
        self.text_embedder.blocks = nn.ModuleList(Block(True) for _ in range(2))
        self.time_embedding = nn.Sequential(nn.Linear(256, 3072), nn.SiLU(), nn.Linear(3072, 3072))
        self.shared_block_modulation = nn.Linear(3072, 18432)
        self.video_head_modulation = nn.Linear(3072, 6144)
        self.layers = nn.ModuleList(Block() for _ in range(42))
        self.final_norm_video = nn.RMSNorm(3072, eps=1e-6)
        self.final_linear_video = nn.Linear(3072, 128, bias=False)

    def prepare(self, side, context):
        pe = positions(side, context.shape[1], context.device)
        y = self.text_embedder.proj(context)
        for block in self.text_embedder.blocks:
            y = block.text_features(y, pe[:, side**2:])
        return y, pe

    def forward(self, latent, time, prepared, options):
        text, pe = prepared
        video = self.video_embedder(latent.flatten(2).transpose(1, 2))
        x = t.cat((video, text), dim=1)
        mod = self.shared_block_modulation(time).view(1, 6, 1, -1).unbind(1)
        shift, scale = self.video_head_modulation(time).view(1, 2, 1, -1).unbind(1)
        for layer in self.layers:
            x = layer(x, mod, pe, options)
        y = modulate(x[:, :video.size(1)], self.final_norm_video, scale, shift)
        return self.final_linear_video(y).transpose(1, 2).reshape_as(latent)


def schedule(steps):
    # FLOW shift 5, simple scheduler on the 1000-point grid.
    u = t.tensor([1000 - int(i * (1000 / steps)) for i in range(steps)] + [0]) / 1000
    return 5 * u / (1 + 4 * u)


def trajectory(net, cond, prompt, c, size, steps, seed, callback):
    side = size // 16
    x = t.randn(1, 128, side, side, generator=t.Generator().manual_seed(seed)).cuda()
    cfg = c['cfg']
    inputs = [net.prepare(side, cond[p]) for p in ([prompt] if cfg == 1 else [prompt, ''])]
    sigmas = schedule(steps).cuda()
    freq = t.exp(-math.log(10000) * t.arange(128, device='cuda', dtype=t.float32) / 128)
    phase = (1000 * sigmas[:-1, None]) * freq
    times = t.cat((phase.cos(), phase.sin()), dim=1).bfloat16()
    for i in range(steps):
        time = net.time_embedding(times[i:i+1])
        sigma = sigmas[i]
        latent = x.bfloat16()
        pred = [x - net(latent, time, value, {'cond_or_uncond':[j]}).float() * sigma
                for j, value in enumerate(inputs)]
        denoised = pred[0] if cfg == 1 else pred[1] + (pred[0] - pred[1]) * cfg
        x = x + (x - denoised) / sigma * (sigmas[i+1] - sigma)
        callback(i)


def calibrate(c, cond, progress, *, rank):
    progress('load', 0, 1, 'BF16')
    configure()
    prefix = inspect(c['source'])
    with t.device('meta'):
        net = Network()
    with open_weights(c['source']) as f:
        # Read one tensor at a time, without allocating a second model on CPU or GPU.
        state = {k:f.get_tensor(prefix+k).to(device='cuda', dtype=t.bfloat16) for k in net.state_dict()}
        net.load_state_dict(state, assign=True)
    return collect(net, net, cond, c, progress, rank, trajectory, modulate)
