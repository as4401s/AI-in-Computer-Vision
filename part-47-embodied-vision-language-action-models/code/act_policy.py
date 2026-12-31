"""ACT, written out in plain PyTorch: one picture and the angles of the arms go in, the next 100 actions come out.
(Action Chunking with Transformers: Zhao and others, RSS 2023)

  picture 480 x 640 ->  ResNet-18  ->  15 x 20 = 300 tokens with 512 numbers
  14 angles         ->  1 token
  style             ->  1 token   (only zeros when the robot works; in the training it says how the person did it)
  302 tokens        ->  encoder, 4 layers
  100 empty tokens  ->  decoder, looks at the 302 tokens  ->  100 actions with 14 numbers

The weights come from the LeRobot project (Hugging Face, Apache 2.0): lerobot/act_aloha_sim_transfer_cube_human, 0.2 GB.
"""
import json
import math
import os

import torch
import torchvision
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from torch import nn

NAME = "lerobot/act_aloha_sim_transfer_cube_human"


def places(h, w, dim=256):
    """Where is a token in the picture? Waves for the row and for the column, 256 numbers each."""
    row = torch.arange(1, h + 1)[:, None].expand(h, w) / (h + 1e-6) * 2 * math.pi
    col = torch.arange(1, w + 1)[None].expand(h, w) / (w + 1e-6) * 2 * math.pi
    speed = 10000 ** (2 * (torch.arange(dim) // 2) / dim)
    waves = lambda v: torch.stack([(v[..., None] / speed)[..., 0::2].sin(), (v[..., None] / speed)[..., 1::2].cos()], -1).flatten(2)
    return torch.cat([waves(row), waves(col)], -1).flatten(0, 1)


class EncoderLayer(nn.Module):
    def __init__(self, d=512, heads=8, wide=3200):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.linear1, self.linear2, self.norm1, self.norm2 = nn.Linear(d, wide), nn.Linear(wide, d), nn.LayerNorm(d), nn.LayerNorm(d)

    def forward(self, x, pos):
        x = self.norm1(x + self.self_attn(x + pos, x + pos, x, need_weights=False)[0])
        return self.norm2(x + self.linear2(self.linear1(x).relu()))


class DecoderLayer(EncoderLayer):
    def __init__(self, d=512, heads=8, wide=3200):
        super().__init__(d, heads, wide)
        self.multihead_attn, self.norm3 = nn.MultiheadAttention(d, heads, batch_first=True), nn.LayerNorm(d)

    def forward(self, x, seen, pos, seen_pos):
        x = self.norm1(x + self.self_attn(x + pos, x + pos, x, need_weights=False)[0])
        look, self.where = self.multihead_attn(x + pos, seen + seen_pos, seen)
        x = self.norm2(x + look)
        return self.norm3(x + self.linear2(self.linear1(x).relu()))


class ACT(nn.Module):
    def __init__(self, d=512, angles=14, chunk=100):
        super().__init__()
        self.backbone = torchvision.models.resnet18(weights=None)
        self.backbone.fc = nn.Identity()
        self.encoder_img_feat_input_proj = nn.Conv2d(512, d, 1)
        self.encoder_robot_state_input_proj, self.encoder_latent_input_proj = nn.Linear(angles, d), nn.Linear(32, d)
        self.encoder_1d_feature_pos_embed, self.decoder_pos_embed = nn.Embedding(2, d), nn.Embedding(chunk, d)
        self.encoder = nn.ModuleDict({"layers": nn.ModuleList([EncoderLayer() for _ in range(4)])})
        self.decoder = nn.ModuleDict({"layers": nn.ModuleList([DecoderLayer()]), "norm": nn.LayerNorm(d)})
        self.action_head = nn.Linear(d, angles)

    def forward(self, picture, angles):
        b = self.backbone
        f = b.layer4(b.layer3(b.layer2(b.layer1(b.maxpool(b.relu(b.bn1(b.conv1(picture))))))))
        f = self.encoder_img_feat_input_proj(f)
        h, w = f.shape[-2:]
        style = self.encoder_latent_input_proj(torch.zeros(len(picture), 32))
        x = torch.cat([style[:, None], self.encoder_robot_state_input_proj(angles)[:, None], f.flatten(2).transpose(1, 2)], 1)
        pos = torch.cat([self.encoder_1d_feature_pos_embed.weight, places(h, w)])[None]
        for layer in self.encoder["layers"]:
            x = layer(x, pos)
        plan, when = torch.zeros(len(picture), 100, 512), self.decoder_pos_embed.weight[None]
        for layer in self.decoder["layers"]:
            plan = layer(plan, x, when, pos)
        return self.action_head(self.decoder["norm"](plan))


class Policy:
    """The model with its measures: average and spread of the pictures, the angles and the actions."""

    def __init__(self, folder=None):
        folder = folder or snapshot_download(NAME)
        self.net = ACT().eval()
        w = {k[len("model."):]: v for k, v in load_file(os.path.join(folder, "model.safetensors")).items() if k.startswith("model.") and "vae" not in k}
        missing, extra = self.net.load_state_dict(w, strict=False)
        assert not extra and all("num_batches" in k for k in missing), (missing, extra)
        s = load_file(os.path.join(folder, "policy_preprocessor_step_3_normalizer_processor.safetensors"))
        self.s = {k.replace("observation.", "").replace("images.", ""): v.float() for k, v in s.items()}

    @torch.inference_mode()
    def plan(self, picture, angles):
        """picture: 480 x 640 x 3, 0 to 255. angles: 14 numbers. Gives back the next 100 actions."""
        s, p = self.s, torch.from_numpy(picture.copy()).permute(2, 0, 1)[None].float() / 255
        a = (torch.as_tensor(angles, dtype=torch.float32)[None] - s["state.mean"]) / (s["state.std"] + 1e-8)
        out = self.net((p - s["top.mean"]) / (s["top.std"] + 1e-8), a)[0]
        return (out * s["action.std"] + s["action.mean"]).numpy()


if __name__ == "__main__":
    net = ACT()
    parts = {"the eye (ResNet-18)": net.backbone, "encoder, 4 layers": net.encoder, "decoder, 1 layer": net.decoder}
    for name, m in parts.items():
        print(f"{name:22s}{sum(p.numel() for p in m.parameters()) / 1e6:6.1f} million numbers")
    print(f"{'all together':22s}{sum(p.numel() for p in net.parameters()) / 1e6:6.1f} million numbers")
    out = net(torch.zeros(1, 3, 480, 640), torch.zeros(1, 14))
    print("one picture + 14 angles ->", tuple(out.shape), "= 1 x 100 actions x 14 numbers")
