import argparse
from pathlib import Path
import numpy as np
import torch
from tqdm import tqdm
from PIL import Image, ImageDraw
import torchvision.transforms as T

from raap.config import get_default_config, Config
from raap.dataset import create_dataloaders
from raap.models.patch_encoder import PatchFeatureEncoder
from raap.models.transformer_regressor import TransformerRegressor
from raap.utils.train_utils import encode_retrieved_images, log_ablation_mode


def draw_arrow(img: Image.Image, vec_xy, color='red') -> Image.Image:
    draw = ImageDraw.Draw(img)
    w, h = img.size
    cx, cy = w // 2, h // 2
    length = min(w, h) * 0.3

    x, y = float(vec_xy[0]), float(vec_xy[1])
    norm = float(np.sqrt(x * x + y * y))
    if norm > 1e-8:
        x = x / norm * length
        y = y / norm * length

    ex = cx + x
    ey = cy + y
    draw.line([(cx, cy), (ex, ey)], fill=color, width=4)
    head_len = length * 0.2
    arrow_angle = np.arctan2(y, x)
    draw.line([(ex, ey), (ex - head_len * np.cos(arrow_angle - 0.5), ey - head_len * np.sin(arrow_angle - 0.5))], fill=color, width=4)
    draw.line([(ex, ey), (ex - head_len * np.cos(arrow_angle + 0.5), ey - head_len * np.sin(arrow_angle + 0.5))], fill=color, width=4)
    return img


def evaluate(loader, vision, model, device, K=0, save_dir: Path | None = None, max_viz: int = 0, split_name: str = "val"):
    model.eval()
    vision.eval()
    total_vec_mae = 0.0
    total_vec_mse = 0.0
    total_ang = 0.0
    n = 0
    saved = 0
    to_pil = T.ToPILImage()
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for batch in tqdm(loader, desc=f'ValTF[{split_name}]'):
            x = batch['image'].to(device)
            y = batch['theta'].to(device)

            tokens = vision(x)
            similar_tokens, similar_thetas, sim_scores = encode_retrieved_images(
                batch, vision, device, K
            )
            pred = model(tokens, similar_tokens, similar_thetas, sim_scores, contact_point=None)

            mae = torch.mean(torch.abs(pred - y)).item()
            mse = torch.mean((pred - y) ** 2).item()
            pred_u = pred / (pred.norm(dim=1, keepdim=True) + 1e-8)
            y_u = y / (y.norm(dim=1, keepdim=True) + 1e-8)
            dots = (pred_u * y_u).sum(dim=1).clamp(-1.0, 1.0)
            ang = torch.acos(dots).mean().item()
            total_vec_mae += mae
            total_vec_mse += mse
            total_ang += ang
            n += 1

            if save_dir is not None and max_viz > 0 and saved < max_viz:
                bs = x.shape[0]
                for i in range(bs):
                    if saved >= max_viz:
                        break
                    img_pil = to_pil(x[i].cpu().clamp(0, 1))
                    img_pil = draw_arrow(img_pil, pred_u[i].cpu().tolist(), color='red')
                    img_pil = draw_arrow(img_pil, y_u[i].cpu().tolist(), color='green')
                    task = batch.get('task', None)
                    img_key = batch.get('img_key', None)
                    name = f"{split_name}_{i+saved}"
                    try:
                        if isinstance(task, list) and isinstance(img_key, list):
                            name = f"{split_name}_{task[i]}_{img_key[i]}"
                    except Exception:
                        pass
                    img_pil.save(save_dir / f"{name}.png")
                    saved += 1
    return total_vec_mae / max(1, n), total_vec_mse / max(1, n), total_ang / max(1, n)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str)
    parser.add_argument('--split', type=str, default='test', choices=['train', 'test', 'both'])
    parser.add_argument('--save_dir', type=str, default='val')
    parser.add_argument('--max-viz', type=int, default=100, help='max visualization images')
    parser.add_argument(
        '--ablation',
        type=str,
        choices=['full', 'sim_only', 'gating_only', 'uniform'],
        help='ablation mode (overrides config)',
    )
    args = parser.parse_args()

    if args.config:
        cfg = Config.from_yaml(args.config)
    else:
        cfg = get_default_config()

    K = getattr(cfg.model, 'K', 0)
    ablation_mode = getattr(cfg.model, 'ablation_mode', 'full')
    if args.ablation:
        print(f"set ablation mode via command line: {args.ablation}")
        ablation_mode = args.ablation

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    log_ablation_mode(ablation_mode)

    train_loader, val_loader = create_dataloaders(
        data_path=cfg.data.data_path,
        batch_size=cfg.data.batch_size,
        img_size=cfg.data.img_size,
        num_workers=cfg.data.num_workers,
        augment=False,
        task_filter=cfg.data.task_filter,
        K=K,
        samples_per_image=cfg.data.samples_per_image,
        top_k_within=cfg.data.top_k_within,
        top_k_cross=cfg.data.top_k_cross,
        val_samples_per_image=cfg.data.val_samples_per_image,
        include_similar_tasks=getattr(cfg.data, 'include_similar_tasks', False),
        deterministic_val_similar=True,
    )

    freeze_vision = getattr(cfg.model, 'freeze_vision_tower', True)
    vision = PatchFeatureEncoder(
        vision_tower_name=cfg.model.vision_tower_name,
        out_dim=cfg.model.img_feature_dim,
        freeze_vision_tower=freeze_vision,
    ).to(device)
    model = TransformerRegressor(
        token_dim=cfg.model.img_feature_dim,
        d_model=cfg.model.hidden_dim,
        num_layers=cfg.model.num_layers,
        num_heads=cfg.model.num_heads,
        dim_feedforward=cfg.model.hidden_dim * 4,
        dropout=cfg.model.dropout,
        K=K,
        ablation_mode=ablation_mode,
    ).to(device)

    task_name = "unknown_task"
    if cfg.data.task_filter and len(cfg.data.task_filter) > 0:
        task_name = cfg.data.task_filter[0]

    ckpt_path = Path(cfg.logging.checkpoint_dir) / f'{task_name}_K{K}_{ablation_mode}_50.pt'
    ckpt = torch.load(str(ckpt_path), map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    if not freeze_vision and 'vision_state_dict' in ckpt:
        vision.load_state_dict(ckpt['vision_state_dict'])
    model.eval()

    base_dir = Path(args.save_dir) if args.save_dir else (
        Path(cfg.logging.inference_output_dir) / f'{task_name}_K{K}_{ablation_mode}_tf'
    )

    if args.split in ['test', 'both']:
        val_dir = base_dir / 'test'
        mae_v, mse_v, ang_v = evaluate(val_loader, vision, model, device, K=K, save_dir=val_dir, max_viz=args.max_viz, split_name='test')
        print(f'[test] Vec MAE: {mae_v:.4f}, Vec MSE: {mse_v:.4f}, Angle(deg): {np.degrees(ang_v):.2f}')

    if args.split in ['train', 'both']:
        train_dir = base_dir / 'train'
        mae_t, mse_t, ang_t = evaluate(train_loader, vision, model, device, K=K, save_dir=train_dir, max_viz=args.max_viz, split_name='train')
        print(f'[train] Vec MAE: {mae_t:.4f}, Vec MSE: {mse_t:.4f}, Angle(deg): {np.degrees(ang_t):.2f}')


if __name__ == '__main__':
    main()
