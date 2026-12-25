"""LeNet-5, AlexNet, VGG-16 and ResNet-18 next to each other: layers with weights, all weights, and ResNet-18 step by step.

What it needs: numpy, torch, torchvision. Nothing is downloaded
Run          : python code/compare_networks.py
"""
import torch
from torch import nn
from torchvision.models import alexnet, resnet18, vgg16

from lenet import lenet
from small_cnn import count


def layers(model):
    """Counts the layers with weights on the main way (the shortcuts of ResNet are not counted)."""
    return sum(isinstance(m, (nn.Conv2d, nn.Linear)) and "downsample" not in n for n, m in model.named_modules())


if __name__ == "__main__":
    nets = {"LeNet-5": lenet(), "AlexNet": alexnet(weights=None), "VGG-16": vgg16(weights=None), "ResNet-18": resnet18(weights=None)}
    for name, net in nets.items():
        full = sum(count(m) for m in net.modules() if isinstance(m, nn.Linear))
        print(f"{name:10s} layers {layers(net):2d}   weights {count(net):>11,}   in the full layers {100 * full / count(net):.0f} %")
    net, x = nets["ResNet-18"].eval(), torch.zeros(1, 3, 224, 224)
    print("ResNet-18, one photo", tuple(x.shape))
    with torch.no_grad():
        for name, part in net.named_children():
            x = part(x.flatten(1) if name == "fc" else x)
            print(f"  {name:8s} -> {str(tuple(x.shape)):20s} weights {count(part):,}")
