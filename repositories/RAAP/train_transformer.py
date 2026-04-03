import argparse
from pathlib import Path

import torch
from torch.optim import AdamW
from torch.cuda.amp.grad_scaler import GradScaler
from torch.cuda.amp.autocast_mode import autocast
from torch.utils.tensorboard.writer import SummaryWriter
from tqdm import tqdm

import random
import numpy as np

from raap.config import get_default_config, Config
from raap.dataset import create_dataloaders
from raap.models.patch_encoder import PatchFeatureEncoder
from raap.models.transformer_regressor import TransformerRegressor
from raap.utils.train_utils import encode_retrieved_images, log_ablation_mode


def evaluate(loader, model, vision, device, K, use_contact_point):
    model.eval()
    vision.eval()
    total_l1 = 0.0
    total_ang = 0.0
    n = 0
    with torch.no_grad():
        for batch in tqdm(loader, desc='Val'):
            images = batch['image'].to(device)
            target = batch['theta'].to(device)
            contact_point = batch.get('contact_point', None)
            if use_contact_point and contact_point is not None:
                contact_point = contact_point.to(device)
            else:
                contact_point = None

            tokens = vision(images)
            similar_tokens, similar_thetas, sim_scores = encode_retrieved_images(
                batch, vision, device, K
            )
            pred = model(tokens, similar_tokens, similar_thetas, sim_scores, contact_point)

            l1 = torch.mean(torch.abs(pred - target)).item()
            pred_u = pred / (pred.norm(dim=1, keepdim=True) + 1e-8)
            tgt_u = target / (target.norm(dim=1, keepdim=True) + 1e-8)
            dots = (pred_u * tgt_u).sum(dim=1).clamp(-1.0, 1.0)
            ang = torch.acos(dots).mean().item()
            total_l1 += l1
            total_ang += ang
            n += 1
    return total_l1 / n, total_ang / n


def train_main(config: Config):
    seed = getattr(config, 'seed', 42)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if config.data.task_filter and len(config.data.task_filter) > 0:
        if len(config.data.task_filter) == 1:
            print(f"single task training: {config.data.task_filter[0]}")
        else:
            print(f"multi task training ({len(config.data.task_filter)} tasks):")
            for i, task in enumerate(config.data.task_filter, 1):
                print(f"   {i}. {task}")
    else:
        print("no task_filter specified, will load all tasks")

    ablation_mode = getattr(config.model, 'ablation_mode', 'full')
    log_ablation_mode(ablation_mode)

    K = getattr(config.model, 'K', 0)
    use_contact_point = getattr(config.model, 'use_contact_point', False)
    train_loader, val_loader = create_dataloaders(
        data_path=config.data.data_path,
        batch_size=config.data.batch_size,
        img_size=config.data.img_size,
        num_workers=config.data.num_workers,
        augment=config.data.augment,
        task_filter=config.data.task_filter,
        K=K,
        samples_per_image=config.data.samples_per_image,
        top_k_within=config.data.top_k_within,
        top_k_cross=config.data.top_k_cross,
        val_samples_per_image=config.data.val_samples_per_image,
        include_similar_tasks=getattr(config.data, 'include_similar_tasks', False),
        deterministic_val_similar=True,
        use_contact_point=use_contact_point,
    )

    token_dim = config.model.img_feature_dim
    freeze_vision = getattr(config.model, 'freeze_vision_tower', False)
    vision = PatchFeatureEncoder(
        vision_tower_name=config.model.vision_tower_name,
        out_dim=token_dim,
        freeze_vision_tower=freeze_vision,
    ).to(device)
    model = TransformerRegressor(
        token_dim=token_dim,
        d_model=config.model.hidden_dim,
        num_layers=config.model.num_layers,
        num_heads=config.model.num_heads,
        dim_feedforward=config.model.hidden_dim * 4,
        dropout=config.model.dropout,
        normalize_output=True,
        K=K,
        use_contact_point=use_contact_point,
        ablation_mode=ablation_mode,
    ).to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    if not freeze_vision:
        params += [p for p in vision.parameters() if p.requires_grad]
    optimizer = AdamW(params, lr=config.training.learning_rate, weight_decay=config.training.weight_decay)
    scaler = GradScaler()

    log_dir = Path(config.logging.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    if config.data.task_filter and len(config.data.task_filter) > 0:
        if len(config.data.task_filter) == 1:
            log_suffix = config.data.task_filter[0]
        else:
            log_suffix = f"multi_task_{len(config.data.task_filter)}tasks"
    else:
        log_suffix = "all_tasks"

    writer = SummaryWriter(log_dir / f'run_tf_{log_suffix}_{ablation_mode}')

    best_val = float('inf')
    best_train = float('inf')
    no_improve_epochs = 0

    for epoch in range(config.training.num_epochs):
        model.train()
        if not freeze_vision:
            vision.train()
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{config.training.num_epochs} [TF]')
        total_loss = 0.0
        for i, batch in enumerate(pbar):
            images = batch['image'].to(device)
            target = batch['theta'].to(device)
            contact_point = batch.get('contact_point', None)
            if use_contact_point and contact_point is not None:
                contact_point = contact_point.to(device)
            else:
                contact_point = None

            optimizer.zero_grad()
            with autocast():
                tokens = vision(images)
                similar_tokens, similar_thetas, sim_scores = encode_retrieved_images(
                    batch, vision, device, K
                )
                pred = model(tokens, similar_tokens, similar_thetas, sim_scores, contact_point)

                pred_u = pred / (pred.norm(dim=1, keepdim=True) + 1e-8)
                tgt_u = target / (target.norm(dim=1, keepdim=True) + 1e-8)
                loss: torch.Tensor = torch.mean((pred_u - tgt_u) ** 2)

            scaler.scale(loss).backward()  # type: ignore
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
            if i % config.logging.log_every_n_steps == 0:
                step = epoch * len(train_loader) + i
                writer.add_scalar('TF/Loss_Train_Batch', loss.item(), step)

        avg_train = total_loss / max(1, len(train_loader))
        writer.add_scalar('TF/Loss_Train_Epoch', avg_train, epoch)
        if avg_train < best_train:
            best_train = avg_train
            if config.data.task_filter and len(config.data.task_filter) > 0:
                if len(config.data.task_filter) == 1:
                    task_name = config.data.task_filter[0]
                else:
                    task_name = f"multi_task_{len(config.data.task_filter)}tasks"
                    print(f"multi-task training: {config.data.task_filter}")
            else:
                task_name = "unknown_task"
            ckpt = {
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'vision_state_dict': vision.state_dict(),
                'config': config,
            }
            out = Path(config.logging.checkpoint_dir) / f'{task_name}_K{K}_{ablation_mode}_50.pt'
            out.parent.mkdir(parents=True, exist_ok=True)
            torch.save(ckpt, out)
            print("Train loss: ", avg_train)
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1
            if no_improve_epochs >= 5:
                print("Early stopping: train loss did not improve for 5 epochs")
                break

        if (epoch + 1) % config.training.eval_every_n_epochs == 0:
            val_l1, val_ang = evaluate(val_loader, model, vision, device, K, use_contact_point)
            writer.add_scalar('TF/L1_Val', val_l1, epoch)
            writer.add_scalar('TF/Angle_Val', val_ang, epoch)
            if val_l1 < best_val:
                best_val = val_l1
                print("best valid loss: ", best_val)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, help='config file path')
    parser.add_argument('--task', type=str, help='single task name')
    parser.add_argument('--tasks', type=str, nargs='+', help='multiple task names (space-separated)')
    parser.add_argument(
        '--ablation',
        type=str,
        choices=['full', 'sim_only', 'gating_only', 'uniform'],
        help='ablation mode',
    )
    args = parser.parse_args()

    if args.config:
        cfg = Config.from_yaml(args.config)
    else:
        cfg = get_default_config()

    if args.task and args.tasks:
        raise ValueError("cannot use both --task and --tasks; please choose one")

    if args.task:
        print(f"set single task training: [{args.task}]")
        cfg.data.task_filter = [args.task]
    elif args.tasks:
        print(f"set multi-task training: {args.tasks}")
        cfg.data.task_filter = args.tasks

    if args.ablation:
        print(f"set ablation mode: {args.ablation}")
        cfg.model.ablation_mode = args.ablation

    train_main(cfg)


if __name__ == '__main__':
    main()
