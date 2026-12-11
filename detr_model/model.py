"""DETR-style red-cube center detection from a single RGB image."""

import math

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.nn import functional as F

from prepare import HEIGHT, WIDTH


STRIDE = 8
ROWS, COLS = HEIGHT // STRIDE, WIDTH // STRIDE
QUERIES = 64


def feature_grid(rows, cols):
    y, x = torch.meshgrid(torch.arange(rows), torch.arange(cols), indexing="ij")
    return (torch.stack((x, y), dim=-1).flatten(0, 1) + 0.5) / torch.tensor([cols, rows])


def fit_cameras(records):
    """Fit normalized pinhole intrinsics and a depth prior using training centers."""
    cameras = []
    for view in ("nadir", "side"):
        rows = [row for row in records if row["camera_position"] == view]
        uv = np.concatenate([row["uv"] for row in rows])
        xyz = np.concatenate([row["xyz"] for row in rows])
        z = xyz[:, 2]
        ratios = xyz[:, :2] / z[:, None]
        x_params = np.linalg.lstsq(np.column_stack((ratios[:, 0], np.ones(len(z)))), uv[:, 0], rcond=None)[0]
        y_params = np.linalg.lstsq(np.column_stack((ratios[:, 1], np.ones(len(z)))), uv[:, 1], rcond=None)[0]
        design = np.column_stack((np.ones(len(z)), uv))
        inverse_z = np.linalg.lstsq(design, 1 / z, rcond=None)[0]
        cameras.append([x_params[0], y_params[0], x_params[1], y_params[1], *inverse_z])
    return torch.tensor(cameras, dtype=torch.float32)


def conv(inputs, outputs, stride=1):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, stride, padding=1, bias=False),
        nn.BatchNorm2d(outputs),
        nn.SiLU(inplace=True),
    )


class ImageNetFeatures(nn.Module):
    def __init__(self, backbone, weights):
        super().__init__()
        from torchvision.models import mobilenet_v3_small, resnet50

        network = {"mobilenet_v3_small": mobilenet_v3_small, "resnet50": resnet50}[backbone](weights=None)
        if weights is not None:
            network.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        # Both backbones supply stride-8 proposals and stride-16 decoder memory.
        if backbone == "resnet50":
            self.fine = nn.Sequential(network.conv1, network.bn1, network.relu, network.maxpool,
                                      network.layer1, network.layer2)
            self.coarse = network.layer3
            fine_channels, coarse_channels = 512, 1024
        else:
            self.fine = network.features[:4]
            self.coarse = network.features[4:9]
            fine_channels, coarse_channels = 24, 48
        self.fine_projection = nn.Conv2d(fine_channels, 48, kernel_size=1)
        self.coarse_projection = nn.Conv2d(coarse_channels, 64, kernel_size=1)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None], persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None], persistent=False)

    def forward(self, images):
        normalized = ((images - self.mean) / self.std).contiguous(memory_format=torch.channels_last)
        fine = self.fine(normalized)
        coarse = self.coarse(fine)
        return self.fine_projection(fine), self.coarse_projection(coarse)


class DepthAnythingFeatures(nn.Module):
    """Fuse depth-trained patch features and relative depth into the detector."""

    def __init__(self, weights=None):
        super().__init__()
        from depth_anything_v2.dpt import DepthAnythingV2

        self.prior = DepthAnythingV2(encoder="vits", features=64, out_channels=[48, 96, 192, 384])
        if weights is not None:
            self.prior.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.prior.requires_grad_(False)
        self.prior.pretrained.blocks[-2:].requires_grad_(True)
        self.prior.pretrained.norm.requires_grad_(True)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None], persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None], persistent=False)
        self.fine_projection = nn.Conv2d(385, 48, kernel_size=1)
        self.coarse_projection = nn.Conv2d(385, 64, kernel_size=1)
        for projection in (self.fine_projection, self.coarse_projection):
            nn.init.zeros_(projection.weight)
            nn.init.zeros_(projection.bias)

    def forward(self, images, fine_size, coarse_size):
        # The depth encoder uses 14-pixel patches. Resize without cropping.
        height, width = 168, 294
        patch_h, patch_w = height // 14, width // 14
        rgb = F.interpolate(images, size=(height, width), mode="bilinear", align_corners=False)
        rgb = (rgb - self.mean) / self.std
        features = self.prior.pretrained.get_intermediate_layers(rgb, [2, 5, 8, 11], return_class_token=True)
        # Keep the pretrained depth head fixed while adapting the final encoder blocks.
        with torch.no_grad():
            depth = self.prior.depth_head(features, patch_h, patch_w).float().clamp_min_(0)
            depth = F.adaptive_avg_pool2d(depth, (patch_h, patch_w))
            depth = (depth - depth.mean(dim=(2, 3), keepdim=True)) / depth.std(
                dim=(2, 3), keepdim=True, correction=0,
            ).clamp_min(0.01)
            depth = depth.clamp(-4, 4)

        def spatial_feature(tokens):
            patches = tokens.transpose(1, 2).reshape(len(images), -1, patch_h, patch_w)
            return torch.cat((patches, depth.to(patches.dtype)), dim=1)

        fine = self.fine_projection(spatial_feature(features[1][0]))
        coarse = self.coarse_projection(spatial_feature(features[-1][0]))
        return (F.interpolate(fine, size=fine_size, mode="bilinear", align_corners=False),
                F.interpolate(coarse, size=coarse_size, mode="bilinear", align_corners=False))


class CubeDETR(nn.Module):
    def __init__(self, cameras, backbone="custom", backbone_weights=None, predict_boxes=False,
                 depth_features=False, depth_weights=None):
        super().__init__()
        dim = 64
        self.register_buffer("cameras", cameras)
        self.register_buffer("grid", feature_grid(ROWS, COLS), persistent=False)
        self.register_buffer("memory_grid", feature_grid(ROWS // 2, COLS // 2), persistent=False)
        self.register_buffer("cell", torch.tensor([1 / COLS, 1 / ROWS]), persistent=False)
        self.backbone_kind = backbone
        if backbone in ("mobilenet_v3_small", "resnet50"):
            self.backbone = ImageNetFeatures(backbone, backbone_weights)
        elif backbone == "custom" and backbone_weights is None:
            self.backbone = nn.Sequential(conv(4, 16, 2), conv(16, 24, 2), conv(24, 48, 2), conv(48, 48))
            self.context = nn.Sequential(conv(48, dim, 2), conv(dim, dim))
        else:
            raise ValueError(f"Unsupported backbone configuration: {backbone}")
        self.features = nn.Sequential(conv(48 + dim, dim), nn.Conv2d(dim, dim, 1))
        self.proposal = nn.Conv2d(dim, 3, 1)
        self.view = nn.Linear(dim, 2)
        self.position = nn.Sequential(nn.Linear(10, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.decoder = nn.TransformerDecoderLayer(
            d_model=dim, nhead=4, dim_feedforward=128, batch_first=True, dropout=0.0,
        )
        self.output = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, 4))
        nn.init.constant_(self.proposal.bias[0], -4)
        nn.init.zeros_(self.proposal.bias[1:])
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)
        self.box_head = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, 4)) if predict_boxes else None
        if self.box_head is not None:
            nn.init.zeros_(self.box_head[-1].weight)
            nn.init.zeros_(self.box_head[-1].bias)
        self.depth_features = DepthAnythingFeatures(depth_weights) if depth_features else None

    def position_embedding(self, points):
        angle = math.pi * points
        return self.position(torch.cat((points, angle.sin(), angle.cos(), (2 * angle).sin(), (2 * angle).cos()), -1))

    def forward(self, images, view_labels=None):
        if self.backbone_kind != "custom":
            fine, coarse = self.backbone(images)
        else:
            red = images[:, :1] - images[:, 1:].mean(dim=1, keepdim=True)
            pixels = torch.cat((2 * images - 1, 4 * red), dim=1)
            fine = self.backbone(pixels.contiguous(memory_format=torch.channels_last))
            coarse = self.context(fine)
        if self.depth_features is not None:
            fine_depth, coarse_depth = self.depth_features(images, fine.shape[-2:], coarse.shape[-2:])
            fine = fine + fine_depth
            coarse = coarse + coarse_depth
        view_logits = self.view(coarse.mean(dim=(2, 3)))
        fine = self.features(torch.cat((fine, F.interpolate(coarse, size=fine.shape[-2:], mode="nearest")), dim=1))

        dense = self.proposal(fine).flatten(2).transpose(1, 2).float()
        proposal_logits = dense[..., 0]
        proposal_uv = self.grid + 2 * self.cell * dense[..., 1:].tanh()
        logits, indices = proposal_logits.topk(QUERIES, dim=1)
        uv = proposal_uv.gather(1, indices[..., None].expand(-1, -1, 2))
        fine_tokens = fine.flatten(2).transpose(1, 2)
        queries = fine_tokens.gather(1, indices[..., None].expand(-1, -1, fine_tokens.size(-1)))
        memory = coarse.flatten(2).transpose(1, 2) + self.position_embedding(self.memory_grid)
        queries = self.decoder(queries + self.position_embedding(uv.detach()), memory)
        correction = self.output(queries).float()
        uv = uv + 2 * self.cell * correction[..., :2].tanh()

        camera_ids = view_logits.argmax(dim=1) if view_labels is None else view_labels
        camera = self.cameras[camera_ids]
        inverse_depth = camera[:, 4:5] + (uv * camera[:, None, 5:]).sum(dim=-1)
        depth = inverse_depth.clamp(min=0.01).reciprocal() + 4 * correction[..., 2].tanh()
        xyz = torch.cat(((uv - camera[:, None, 2:4]) / camera[:, None, :2] * depth[..., None],
                         depth[..., None]), dim=-1)
        output = {
            "logits": logits + correction[..., 3],
            "uv": uv,
            "xyz": xyz,
            "view_logits": view_logits,
            "proposal_logits": proposal_logits,
            "proposal_uv": proposal_uv,
        }
        if self.box_head is not None:
            # Predict four positive distances from the projected 3D center to the box edges.
            left_top, right_bottom = F.softplus(self.box_head(queries).float()).split(2, dim=-1)
            output["boxes"] = torch.cat((uv - 1.5 * self.cell * left_top, uv + 1.5 * self.cell * right_bottom), dim=-1)
        return output


def focal_loss(logits, labels, normalizer):
    probability_wrong = (labels - logits.sigmoid()).abs()
    return (F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
            * probability_wrong.square()).sum() / normalizer


def training_loss(output, targets, view_labels):
    all_uv = targets["uv"]
    all_xyz = targets["xyz"]
    valid = targets["valid"]
    normalizer = valid.sum().clamp(min=1)
    labels = torch.zeros_like(output["logits"])
    scale = torch.tensor([WIDTH / HEIGHT, 1.0], device=all_uv.device)
    with torch.no_grad():
        distance = torch.cdist(output["uv"] * scale, all_uv * scale, p=1)
        depth_difference = (output["xyz"][..., 2:3] - all_xyz[:, None, :, 2]).abs()
        cost = 16 * distance + 0.05 * depth_difference - 2 * output["logits"].sigmoid()[..., None]
        if "boxes" in output:
            box_scale = scale.repeat(2)
            cost += 8 * torch.cdist(output["boxes"] * box_scale, targets["boxes"] * box_scale, p=1)
        cost = cost.cpu().numpy()
    batch, query, target = [], [], []
    for index, count in enumerate(targets["counts"]):
        assigned_queries, assigned_targets = linear_sum_assignment(cost[index, :, :count])
        batch.extend([index] * len(assigned_queries))
        query.extend(assigned_queries)
        target.extend(assigned_targets)
    labels[batch, query] = 1
    center_loss = ((output["uv"][batch, query] - all_uv[batch, target]) * scale).abs().sum() / normalizer
    depth_loss = F.smooth_l1_loss(output["xyz"][batch, query, 2], all_xyz[batch, target, 2],
                                 reduction="sum") / normalizer

    anchors = targets["anchors"]
    proposal_logits = output["proposal_logits"]
    dense_labels = torch.zeros_like(proposal_logits)
    row_ids = torch.arange(len(anchors), device=anchors.device)[:, None].expand_as(anchors)
    dense_labels[row_ids[valid], anchors[valid]] = 1
    dense_uv = output["proposal_uv"][row_ids[valid], anchors[valid]]
    proposal_loss = ((dense_uv - all_uv[valid]) * scale).abs().sum() / normalizer
    count_loss = F.smooth_l1_loss(output["logits"].sigmoid().sum(dim=1).log1p(), valid.sum(dim=1).float().log1p())
    loss = (focal_loss(output["logits"], labels, normalizer)
            + 24 * center_loss + 0.3 * depth_loss + 0.5 * count_loss
            + focal_loss(proposal_logits, dense_labels, normalizer) + 24 * proposal_loss
            + 0.25 * F.cross_entropy(output["view_logits"], view_labels))
    if "boxes" in output:
        from torchvision.ops import generalized_box_iou_loss

        predicted_boxes = output["boxes"][batch, query]
        true_boxes = targets["boxes"][batch, target]
        l1 = ((predicted_boxes - true_boxes) * box_scale).abs().sum()
        giou = generalized_box_iou_loss(predicted_boxes, true_boxes, reduction="sum")
        loss = loss + (12 * l1 + 0.8 * giou) / normalizer
    return loss
