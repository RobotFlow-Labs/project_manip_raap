from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torch import optim
from torch.utils.data import DataLoader
from torchvision import transforms

from anima_manip_raap.config import Settings, load_settings
from anima_manip_raap.data.dataset import RAAPDataset
from anima_manip_raap.models import RAAPAlignmentModel, SiglipPatchEncoder
from anima_manip_raap.training import normalized_mse


@dataclass(slots=True)
class TrainArtifacts:
    checkpoint_path: Path
    loss: float
    steps_run: int


def _load_reference_images(
    batch_references: list[list[object]],
    img_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    image_transform = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
        ]
    )
    tensors = []
    thetas = []
    for references in batch_references:
        sample_tensors = []
        sample_thetas = []
        for reference in references:
            tensor = image_transform(Image.open(reference.image_path).convert("RGB"))
            sample_tensors.append(tensor)
            sample_thetas.append(torch.tensor(reference.theta, dtype=torch.float32))
        if not sample_tensors:
            sample_tensors.append(torch.zeros(3, img_size, img_size))
            sample_thetas.append(torch.tensor([1.0, 0.0], dtype=torch.float32))
        tensors.append(torch.stack(sample_tensors))
        thetas.append(torch.stack(sample_thetas))
    return torch.stack(tensors).to(device), torch.stack(thetas).to(device)


def _collate(batch: list[dict[str, object]]) -> dict[str, object]:
    return {
        "image": torch.stack([sample["image"] for sample in batch]),
        "theta": torch.stack([sample["theta"] for sample in batch]),
        "references": [sample["references"] for sample in batch],
        "task": [sample["task"] for sample in batch],
    }


def checkpoint_path(settings: Settings, task_name: str) -> Path:
    return Path("artifacts") / "checkpoints" / f"{task_name}_k{settings.model.k_retrieval}.pt"


def train_one_step(
    encoder: SiglipPatchEncoder,
    model: RAAPAlignmentModel,
    optimizer: optim.Optimizer,
    batch: dict[str, object],
    img_size: int,
    device: torch.device,
) -> torch.Tensor:
    images = batch["image"].to(device)  # type: ignore[union-attr]
    theta = batch["theta"].to(device)  # type: ignore[union-attr]
    ref_images, ref_theta = _load_reference_images(batch["references"], img_size, device)  # type: ignore[arg-type]
    optimizer.zero_grad(set_to_none=True)
    q_tokens = encoder(images)
    ref_tokens = encoder(ref_images.flatten(0, 1)).view(
        images.shape[0],
        ref_images.shape[1],
        -1,
        encoder.token_dim,
    )
    sim_scores = torch.ones(images.shape[0], ref_images.shape[1], device=device)
    pred = model(q_tokens, ref_tokens, ref_theta, sim_scores)
    loss = normalized_mse(pred, theta)
    loss.backward()
    optimizer.step()
    return loss.detach()


def run_training(settings: Settings, task_name: str, max_steps: int) -> TrainArtifacts:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = RAAPDataset(
        data_root=settings.data.resolved_reference_subset(),
        split="train",
        img_size=settings.data.img_size,
        task_filter=[task_name],
        retrieval_k=settings.model.k_retrieval,
        top_k_within=settings.data.top_k_within,
        top_k_cross=settings.data.top_k_cross,
    )
    loader = DataLoader(dataset, batch_size=2, shuffle=True, collate_fn=_collate)

    encoder = SiglipPatchEncoder(
        token_dim=settings.model.img_feature_dim,
        vision_tower_name=settings.model.vision_tower_name,
        load_pretrained=False,
    ).to(device)
    model = RAAPAlignmentModel(
        token_dim=settings.model.img_feature_dim,
        hidden_dim=settings.model.hidden_dim,
        num_layers=settings.model.num_layers,
        num_heads=settings.model.num_heads,
        dropout=settings.model.dropout,
        k_retrieval=settings.model.k_retrieval,
    ).to(device)
    optimizer = optim.AdamW(
        list(model.parameters()) + list(encoder.parameters()),
        lr=settings.training.learning_rate,
        weight_decay=settings.training.weight_decay,
    )

    last_loss = torch.tensor(0.0)
    for step, batch in enumerate(loader, start=1):
        last_loss = train_one_step(encoder, model, optimizer, batch, settings.data.img_size, device)
        if step >= max_steps:
            break

    checkpoint = checkpoint_path(settings, task_name)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "encoder": encoder.state_dict(),
            "model": model.state_dict(),
            "task": task_name,
            "steps_run": max_steps,
            "loss": float(last_loss.item()),
        },
        checkpoint,
    )
    return TrainArtifacts(checkpoint_path=checkpoint, loss=float(last_loss.item()), steps_run=max_steps)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/raap/default.toml")
    parser.add_argument("--task", type=str, default="open_the_drawer")
    parser.add_argument("--max-steps", type=int, default=1)
    args = parser.parse_args()

    settings = load_settings(args.config)
    artifacts = run_training(settings, task_name=args.task, max_steps=args.max_steps)
    print(
        f"checkpoint={artifacts.checkpoint_path} loss={artifacts.loss:.6f} steps={artifacts.steps_run}"
    )


if __name__ == "__main__":
    main()
