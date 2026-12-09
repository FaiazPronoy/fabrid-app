from collections import OrderedDict

from torch import nn
from torchvision.models import resnet50
from torchvision.models._utils import IntermediateLayerGetter
from torchvision.models.detection import MaskRCNN
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.ops import FeaturePyramidNetwork, MultiScaleRoIAlign

from defects.fabrimssa import ANCHOR_RATIOS, ANCHOR_SIZES, MSSA, N_OUTPUTS, conv_bn_silu

LEVELS = ("p2", "p3", "p4", "p5")
STAGES = {"layer1": "p2", "layer2": "p3", "layer3": "p4", "layer4": "p5"}
STAGE_CHANNELS = (256, 512, 1024, 2048)
CHANNELS = 256


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = IntermediateLayerGetter(resnet50(weights=None), return_layers=STAGES)
        self.fpn = FeaturePyramidNetwork(list(STAGE_CHANNELS), CHANNELS)
        self.attn = nn.ModuleDict({level: MSSA(CHANNELS) for level in LEVELS})
        self.out_channels = CHANNELS

    def forward(self, x) -> OrderedDict:
        features = self.fpn(self.body(x))
        return OrderedDict((key, self.attn[key](value)) for key, value in features.items())


class HybridNet(MaskRCNN):
    def __init__(self, imgsz: int, score_floor: float):
        ratios = (ANCHOR_RATIOS,) * len(ANCHOR_SIZES)
        super().__init__(
            Backbone(),
            num_classes=N_OUTPUTS,
            rpn_anchor_generator=AnchorGenerator(ANCHOR_SIZES, ratios),
            box_roi_pool=MultiScaleRoIAlign(list(LEVELS), output_size=7, sampling_ratio=2),
            mask_roi_pool=MultiScaleRoIAlign(list(LEVELS), output_size=14, sampling_ratio=2),
            min_size=(imgsz,),
            max_size=imgsz,
            box_score_thresh=score_floor,
            box_detections_per_img=100,
        )
        self.semantic_head = nn.Sequential(
            *conv_bn_silu(CHANNELS, 128, 3, 1), nn.Conv2d(128, N_OUTPUTS, 1)
        )
        self.boundary_head = nn.Sequential(*conv_bn_silu(CHANNELS, 64, 3, 1), nn.Conv2d(64, 1, 1))

    def forward(self, images, targets=None):
        if self.training:
            raise RuntimeError("this copy of the model is for inference only")
        return super().forward(images, targets)


def build(settings: dict) -> HybridNet:
    return HybridNet(settings["imgsz"], settings["score_floor"])
