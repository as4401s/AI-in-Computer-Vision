"""ip_adapter.py : an example picture instead of many words.

  1. CLIP turns the example picture into 512 numbers.
  2. A small projection turns them into 4 tokens.
  3. In every block, the painter looks at its own tokens as before. And next to it, there is a second attention:
     the same question, but new keys and new values from the 4 picture tokens. Both results are added.

           new = Attention(Q, K, V) + strength * Attention(Q, K', V')

  Only the projection and the new keys and values learn. In the paper, the first attention looks at the text.
  Our painter hears the text through adaLN, so here the second attention stands next to the attention between the tokens.

What it needs:   torch, data/out/painter.pt
"""
import torch
from torch import nn

from controlnet import Controlled, painter
from dit import count


class IPAdapter(nn.Module):
    def __init__(self, painter, tokens=4, n=256, words=512):
        super().__init__()
        self.tokens, self.heads = tokens, painter.blocks[0].heads
        self.project, self.norm = nn.Linear(words, tokens * n), nn.LayerNorm(n)
        self.keys = nn.ModuleList([nn.Linear(n, n, bias=False) for _ in painter.blocks])
        self.values = nn.ModuleList([nn.Linear(n, n, bias=False) for _ in painter.blocks])
        for block, k, v in zip(painter.blocks, self.keys, self.values):           # start with the keys and values of the painter
            _, key, value = block.ask.weight.detach().chunk(3)
            k.weight.data.copy_(key), v.weight.data.copy_(value)

    def forward(self, example, strength=1.):
        """For every block: keys, values, and how much we listen to them."""
        b = len(example)
        x = self.norm(self.project(example).reshape(b, self.tokens, -1))          # 512 numbers become 4 tokens
        split = lambda y: y.reshape(b, self.tokens, self.heads, -1).transpose(1, 2)
        return [(split(k(x)), split(v(x)), strength) for k, v in zip(self.keys, self.values)]


if __name__ == "__main__":
    net, size = painter()
    adapter = IPAdapter(net)
    x, t, text, example = torch.randn(1, 4, 16, 16), torch.tensor([.5]), torch.randn(1, 512), torch.randn(1, 512)
    print(f"the painter: {count(net):,} numbers, frozen. The IP-Adapter: {count(adapter):,} numbers, they learn.")
    k, v, _ = adapter(example)[0]
    print(f"keys and values for block 1: {tuple(k.shape)} = pictures, heads, tokens, numbers")
    alone = net(x, t, text)
    print(f"with strength 0, the painter paints as before: {(Controlled(net, adapter=adapter, example=example, like=0.)(x, t, text) - alone).abs().max():.6f}")
