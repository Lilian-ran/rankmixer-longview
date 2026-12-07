"""Sample true pre-step gradients and post-step parameter changes without modifying training."""
import json
import torch
from torch import nn


class FlatMLP(nn.Module):
    """A fully connected replacement for just the four-token interaction block."""
    def __init__(self, width):
        super().__init__()
        size = 4 * width
        self.layers = nn.Sequential(nn.Flatten(1), nn.Linear(size, 33), nn.GELU(),
                                    nn.Linear(33, size), nn.Unflatten(1, (4, width)))

    def forward(self, tokens):
        return self.layers(tokens)


def sampled(step, total):
    return step in (1, 2, 3, 10, 50, total) or step % 200 == 0


@torch.no_grad()
def tracked_step(optimizer, module, path, epoch, step, loss):
    params = dict(module.named_parameters())
    old = {k:p.detach().clone() for k,p in params.items() if p.grad is not None}
    optimizer.step()
    stats = {}
    for k,p in params.items():
        if k not in old:
            stats[k] = None
            continue
        stats[k] = [p.grad.norm().item(), (p - old[k]).norm().item(), old[k].norm().item()]
    with path.open("a",encoding="utf8") as f:
        f.write(json.dumps(dict(epoch=epoch,step=step,loss=loss.item(),layers=stats),allow_nan=False)+"\n")
