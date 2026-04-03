from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageDraw
from torchvision import transforms

from anima_manip_raap.config import load_settings
from anima_manip_raap.execution import lift_affordance
from anima_manip_raap.models import RAAPAlignmentModel, SiglipPatchEncoder
from anima_manip_raap.retrieval import CLIPRetriever
from anima_manip_raap.vision import SDContactTransfer
from anima_manip_raap.vision.segmentation import GroundedSAMSegmenter


class RAAPInferencePipeline:
    def __init__(self) -> None:
        self.settings = load_settings("configs/raap/default.toml")
        data_root = self.settings.data.resolved_reference_subset()
        self.segmenter = GroundedSAMSegmenter()
        self.retriever = CLIPRetriever(data_root=data_root, img_size=self.settings.data.img_size)
        self.contact_transfer = SDContactTransfer()
        self.encoder = SiglipPatchEncoder(
            token_dim=self.settings.model.img_feature_dim,
            vision_tower_name=self.settings.model.vision_tower_name,
            load_pretrained=False,
        )
        self.model = RAAPAlignmentModel(
            token_dim=self.settings.model.img_feature_dim,
            hidden_dim=self.settings.model.hidden_dim,
            num_layers=self.settings.model.num_layers,
            num_heads=self.settings.model.num_heads,
            dropout=self.settings.model.dropout,
            k_retrieval=self.settings.model.k_retrieval,
        )
        self.to_tensor = transforms.Compose(
            [
                transforms.Resize((self.settings.data.img_size, self.settings.data.img_size)),
                transforms.ToTensor(),
            ]
        )

    def _default_intrinsics(self, image: Image.Image) -> dict[str, float]:
        return {
            "fx": float(image.width),
            "fy": float(image.height),
            "cx": float(image.width / 2),
            "cy": float(image.height / 2),
        }

    def _predict_direction(self, crop: Image.Image, references: list[Any]) -> torch.Tensor:
        query_tensor = self.to_tensor(crop).unsqueeze(0)
        q_tokens = self.encoder(query_tensor)
        if not references:
            return self.model(q_tokens)[0].detach().cpu()

        ref_images = torch.stack([self.to_tensor(Image.open(ref.image_path).convert("RGB")) for ref in references])
        ref_tokens = self.encoder(ref_images).unsqueeze(0)
        ref_theta = torch.tensor([[ref.theta for ref in references]], dtype=torch.float32)
        sim_scores = torch.tensor([[ref.score for ref in references]], dtype=torch.float32)
        return self.model(q_tokens, ref_tokens, ref_theta, sim_scores)[0].detach().cpu()

    def render_overlay(
        self,
        image: Image.Image,
        result: dict[str, Any],
        output_path: str | Path,
    ) -> Path:
        canvas = image.convert("RGB").copy()
        draw = ImageDraw.Draw(canvas)
        u, v = result["contact_uv"]
        dx, dy = result["direction_xy"]
        draw.ellipse((u - 5, v - 5, u + 5, v + 5), fill="red")
        draw.line((u, v, u + dx * 40, v + dy * 40), fill="lime", width=4)
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(path)
        return path

    def run(
        self,
        rgb: Image.Image,
        depth: torch.Tensor,
        task: str,
        segment_prompt: str,
        intrinsics: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        segmentation = self.segmenter.crop(rgb, segment_prompt)
        crop = segmentation["crop"]
        references = self.retriever.topk(crop, task, self.settings.model.k_retrieval)

        if references and references[0].contact_uv is not None:
            bbox = segmentation["bbox"]
            crop_contact = self.contact_transfer.transfer(
                Image.open(references[0].image_path).convert("RGB"),
                crop,
                references[0].contact_uv,
            )
            contact_uv = (bbox[0] + crop_contact[0], bbox[1] + crop_contact[1])
        else:
            bbox = segmentation["bbox"]
            contact_uv = ((bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2)

        direction_xy = self._predict_direction(crop, references)
        geometry = lift_affordance(
            contact_uv=contact_uv,
            direction_xy=direction_xy,
            depth=depth,
            intrinsics=intrinsics or self._default_intrinsics(rgb),
        )

        return {
            "contact_uv": contact_uv,
            "direction_xy": direction_xy,
            "references": references,
            "segmentation": segmentation,
            **geometry,
        }
