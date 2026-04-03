"""
single image inference script (compatible with K in config, with segmentation and affordance transfer functionality)
- when K=0: only use target image
- when K>0: can retrieve similar images from within-task and cross-task based on CLIP/SigLIP features and h5 library
- support two retrieval methods:
  * --retrieval-method clip: use CLIP features for retrieval (default)
  * --retrieval-method siglip: use SigLIP features for retrieval
- support GroundedSAM segmentation:
  * --segment-object: specify the object name to segment
  * --save-segmented: save the segmented image
- support affordance transfer:
  * --enable-affordance: enable affordance transfer to get contact point
  * --prompt: text prompt for affordance transfer
- provide --retrieve-only: only do retrieval and print results

usage examples:
python inference.py --image demo/kettle.png --task pickup_the_mug_hoi --segment-object kettle --retrieval-method clip --enable-affordance --prompt "pickup the kettle"
python inference.py --image demo/TRI_success_2023-11-14_Tue_Nov_14_10_59_19_2023_post_traj_2.png --task close_the_drawer --retrieval-method clip --enable-affordance --prompt "close drawer"
python inference.py --image demo/drawer.jpg --task open_the_drawer --segment-object drawer --retrieval-method clip --enable-affordance --prompt "open drawer"
python inference.py --image demo/test.png --task open_the_microwave --segment-object drawer --save-segmented demo/segmented.png
python inference.py --image demo/test.png --task open_the_microwave --enable-affordance --prompt "open drawer"
python inference.py --image demo/test.png --task open_the_microwave --segment-object microwave --enable-affordance --prompt "open microwave"
"""

import argparse
import json
import math
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image, ImageDraw

from raap.config import Config, get_default_config
from raap.dataset import AffordanceRetrievalDataset
from raap.models.patch_encoder import PatchFeatureEncoder
from raap.models.transformer_regressor import TransformerRegressor
from raap.utils.transform_traj import fit_theta_and_curvature
from vision.featurizer.run_featurizer import transfer_affordance
from vision.featurizer.utils.visualization import IMG_SIZE
from vision.GroundedSAM.grounded_sam_utils import prepare_gsam_model, inference_one_image

# ========== segmentation ==========

def segment_object(img: Image.Image, obj_name: str, device: torch.device):
    """
    use GroundedSAM to segment the image
    """
    print(f"start segmenting object: {obj_name}")
    
    # load model
    grounded_dino_model, sam_predictor = prepare_gsam_model(device=str(device))
    
    # segment
    rgb = np.array(img)
    seg_begin = time.time()
    
    tgt_masks = inference_one_image(
        rgb, 
        grounded_dino_model, 
        sam_predictor, 
        box_threshold=0.3, 
        text_threshold=0.25, 
        text_prompt=obj_name, 
        device=str(device)
    ).cpu().numpy()
    
    # apply mask
    tgt_mask = np.repeat(tgt_masks[0,0][:, :, np.newaxis], 3, axis=2).astype(np.uint8)
    tgt_img_masked = rgb * tgt_mask + 255 * (1 - tgt_mask)
    
    print("segment time: ", time.time() - seg_begin)
    return Image.fromarray(tgt_img_masked).convert('RGB')


# ========== affordance transfer ==========

def load_trajectory_from_json(src_img_path: str, data_root: Path) -> Optional[list]:
    """
    load real trajectory data from JSON file
    format: {data_root}/{task}/{task}_traj.json
    """
    try:
        # parse task name and image name
        task = get_task_from_path(src_img_path)
        if not task:
            print(f'Cannot parse task name from path: {src_img_path}')
            return None
            
        img_name = Path(src_img_path).name
        # extract the keyword of the image, remove the extension
        key_wo_ext = img_name.replace('.png', '').replace('.jpg', '').replace('.jpeg', '')
        
        # load trajectory JSON file
        traj_json = data_root / task / f'{task}_traj.json'
        if not traj_json.exists():
            print(f'Cannot find trajectory file: {traj_json}')
            return None
            
        with open(traj_json, 'r') as f:
            traj_data = json.load(f)
            
        print(f'Trajectory file contains {len(traj_data)} trajectories')
        
        # find matching trajectory key
        possible_keys = [
            key_wo_ext,  # direct match
        ]
        
        # try to find the key containing the image name in all keys
        matching_keys = []
        for traj_key in traj_data.keys():
            if key_wo_ext in traj_key or traj_key in key_wo_ext:
                matching_keys.append(traj_key)
        
        # use exact match first, then use partial match
        target_key = None
        for key in possible_keys:
            if key in traj_data:
                target_key = key
                break
        
        if not target_key and matching_keys:
            target_key = matching_keys[0]  # use the first matching key
            print(f'Use partial matching trajectory key: {target_key}')
        
        if target_key and target_key in traj_data:
            traj = traj_data[target_key]
            print(f'Find trajectory "{target_key}", contains {len(traj)} points')
            return traj
        else:
            print(f'Cannot find trajectory data for image "{key_wo_ext}"')
            print(f'available trajectory keys: {list(traj_data.keys())[:5]}...')
            return None
        
    except Exception as e:
        print(f'Load trajectory failed: {e}')
        return None


def trajectory_to_pos_list(traj: list, img_size: int = IMG_SIZE, src_img_size: Optional[tuple] = None) -> list:
    """
    convert trajectory data to position point list, and scale to specified image size
    
    Args:
        traj: trajectory point list [[x1, y1], [x2, y2], ...]
        img_size: target image size (usually IMG_SIZE=224)
        src_img_size: source image size (width, height), for scaling coordinates
    """
    if not traj:
        return [(img_size // 2, img_size // 2)]  # default center point
    
    pos_list = []
    for point in traj:
        if len(point) >= 2:
            x, y = float(point[0]), float(point[1])
            
            # if provided source image size, scale
            if src_img_size:
                src_w, src_h = src_img_size
                # scale from source image coordinates to target size
                x = x * img_size / src_w
                y = y * img_size / src_h
            
            # convert to integer and ensure coordinates are within reasonable range
            x = int(max(0, min(img_size - 1, x)))
            y = int(max(0, min(img_size - 1, y)))
            pos_list.append((x, y))
    
    if not pos_list:
        pos_list = [(img_size // 2, img_size // 2)]  # default center point
        
    print(f'Converted position list contains {len(pos_list)} points, range: ({min(p[0] for p in pos_list)}, {min(p[1] for p in pos_list)}) to ({max(p[0] for p in pos_list)}, {max(p[1] for p in pos_list)})')
    return pos_list


def get_contact_point_from_affordance(src_img_path: str, tgt_img: Image.Image, prompt: str, 
                                    data_root: Optional[Path] = None, use_real_traj: bool = True):
    """
    use affordance transfer to get contact point
    
    Args:
        src_img_path: source image path
        tgt_img: target image
        prompt: text prompt
        data_root: data root directory, for loading trajectory
        use_real_traj: whether to use real trajectory (otherwise use center point)
    """
    try:
        # load source image
        src_img = Image.open(src_img_path).convert('RGB')
        
        # load source trajectory
        if use_real_traj and data_root:
            # try to load real trajectory from JSON file
            traj = load_trajectory_from_json(src_img_path, data_root)
            if traj:
                # get original size of source image, for scaling coordinates
                src_img_size = src_img.size  # (width, height)
                src_pos_list = trajectory_to_pos_list(traj, IMG_SIZE, src_img_size)
                print(f'Use real trajectory, contains {len(src_pos_list)} points')
                print(f'source image size: {src_img_size}, scaled to: {IMG_SIZE}x{IMG_SIZE}')
            else:
                print('Load real trajectory failed, use default center point')
                src_pos_list = [(IMG_SIZE // 2, IMG_SIZE // 2)]
        else:
            # use default center point
            print('use default center point as source position')
            src_pos_list = [(IMG_SIZE // 2, IMG_SIZE // 2)]
        
        # call transfer_affordance to get contact point
        contact_point = transfer_affordance(
            src_img, tgt_img, prompt, src_pos_list, 
            save_root="demo", ftype='sd'
        )
        
        print(f'use affordance transfer to get contact point: {contact_point}')
        return contact_point
        
    except Exception as e:
        print(f'Affordance transfer failed: {e}')
        return None

# ========== draw arrow ==========

def draw_arrow(img: Image.Image, vec_xy, color='red', start_point=None) -> Image.Image:
    draw = ImageDraw.Draw(img)
    w, h = img.size
    
    # use custom start point or default center point
    if start_point is not None:
        cx, cy = int(start_point[0]), int(start_point[1])
    else:
        cx, cy = w // 2, h // 2
    
    length = min(w, h) * 0.3

    x, y = float(vec_xy[0]), float(vec_xy[1])
    norm = math.sqrt(x * x + y * y)
    if norm > 0:
        x = x / norm * length
        y = y / norm * length

    ex = cx + x
    ey = cy + y
    draw.line([(cx, cy), (ex, ey)], fill=color, width=4)
    head_len = length * 0.2
    arrow_angle = math.atan2(y, x)
    draw.line([(ex, ey), (ex - head_len * math.cos(arrow_angle - 0.5), ey - head_len * math.sin(arrow_angle - 0.5))], fill=color, width=4)
    draw.line([(ex, ey), (ex - head_len * math.cos(arrow_angle + 0.5), ey - head_len * math.sin(arrow_angle + 0.5))], fill=color, width=4)
    return img


# ========== CLIP retrieval ==========



def load_h5_gallery(h5_path: Path):
    """Load feature gallery from H5 (new keys from Feature_extraction.py or legacy keys)."""
    import h5py

    with h5py.File(str(h5_path), 'r') as h5f:
        keys = set(h5f.keys())
        if 'image_features' in keys and 'image_paths' in keys:
            feats = np.array(h5f['image_features'], dtype=np.float32)
            paths_raw = np.array(h5f['image_paths'])
        elif 'droid_images_features' in keys and 'droid_images_filenames' in keys:
            feats = np.array(h5f['droid_images_features'], dtype=np.float32)
            paths_raw = np.array(h5f['droid_images_filenames'])
        else:
            raise KeyError(
                'H5 must contain either (image_features, image_paths) or '
                f'(droid_images_features, droid_images_filenames); got: {sorted(keys)}'
            )
    paths: list[str] = []
    for x in paths_raw:
        if isinstance(x, bytes):
            paths.append(x.decode('utf-8'))
        else:
            paths.append(str(x))
    return feats, paths


def get_task_from_path(filepath: str) -> str:
    """Infer task name from an H5-stored path (absolute legacy or relative to droid_masked_images)."""
    p = Path(filepath)
    parts = p.parts
    for i, part in enumerate(parts):
        if part == 'droid_masked_images' and i + 1 < len(parts):
            return parts[i + 1]
    if len(parts) >= 2 and parts[1] == 'images':
        return parts[0]
    if len(parts) >= 1:
        return parts[0]
    return ''


def resolve_gallery_image_path(stored: str, data_root: Path) -> str:
    """Map H5 path entry to an absolute path for file I/O (relative or broken absolute)."""
    data_root = data_root.resolve()
    raw = stored.strip()
    p = Path(raw)
    if not p.is_absolute():
        return str((data_root / p).resolve())
    if p.is_file():
        return str(p.resolve())
    parts = p.parts
    for i, part in enumerate(parts):
        if part == 'droid_masked_images' and i + 1 < len(parts):
            suffix = Path(*parts[i + 1:])
            cand = data_root / suffix
            if cand.is_file():
                return str(cand.resolve())
            break
    task = get_task_from_path(raw)
    if task:
        cand = data_root / task / 'images' / p.name
        if cand.is_file():
            return str(cand.resolve())
    return str(p)


def build_task_indices(filenames: list):
    task_to_indices = {}
    for idx, fp in enumerate(filenames):
        task = get_task_from_path(fp)
        if not task:
            continue
        task_to_indices.setdefault(task, []).append(idx)
    return task_to_indices


def load_clip_model(device: torch.device):
    from transformers import CLIPModel
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")

    clip_model = clip_model.to(device)  # type: ignore
    clip_model.eval()  # type: ignore
    return clip_model

def clip_preprocess():
    # same as Feature_extraction.py
    return T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])


def compute_clip_feature(img: Image.Image, clip_model, device: torch.device):
    with torch.no_grad():
        tensor = clip_preprocess()(img)
        if not isinstance(tensor, torch.Tensor):
            tensor = T.ToTensor()(img)
        tensor = tensor.unsqueeze(0).to(device)
        out = clip_model.get_image_features(pixel_values=tensor)
        out = out / (out.norm(dim=-1, keepdim=True) + 1e-8)
        return out.squeeze(0).detach().cpu().numpy().astype(np.float32)


def load_siglip_model(device: torch.device):
    """load SigLIP model for feature extraction"""
    from raap.models.siglip_encoder import SiglipVisionTower
    from raap.models.components import SimpleArgs
    
    # create simple args object
    args = SimpleArgs()
    args.mm_vision_select_feature = 'patch'
    args.unfreeze_mm_vision_tower = False
    
    siglip_model = SiglipVisionTower(
        vision_tower="google/siglip2-base-patch16-384",
        args=args,
        delay_load=False
    )
    siglip_model.to(device)
    siglip_model.eval()
    return siglip_model


def siglip_preprocess():
    """SigLIP image preprocessing"""
    return T.Compose([
        T.Resize((384, 384)),  # input size of SigLIP2-base-patch16-384
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])


def compute_siglip_feature(img: Image.Image, siglip_model, device: torch.device):
    """use SigLIP to extract image feature"""
    with torch.no_grad():
        tensor = siglip_preprocess()(img)
        if not isinstance(tensor, torch.Tensor):
            tensor = T.ToTensor()(img)
        tensor = tensor.unsqueeze(0).to(device)
        # SigLIP returns patch features, we take CLS token or average pooling
        features = siglip_model(tensor)  # (1, N+1, D) or (1, N, D)
        if features.dim() == 3:
            # if there is CLS token, use it; otherwise use average pooling
            if features.shape[1] > 1:  # there is CLS token
                cls_feature = features[:, 0, :]  # (1, D)
            else:
                cls_feature = features.mean(dim=1)  # (1, D)
        else:
            cls_feature = features  # (1, D)
        
        # L2 normalization
        cls_feature = cls_feature / (cls_feature.norm(dim=-1, keepdim=True) + 1e-8)
        return cls_feature.squeeze(0).detach().cpu().numpy().astype(np.float32)


def angle_to_vector(theta: float):
    return [math.cos(theta), math.sin(theta)]


def get_theta_for_image(file_path: str, data_root: Path) -> Optional[float]:
    # file_path: absolute path or relative path, need to parse out task and image name
    task = get_task_from_path(file_path)
    if not task:
        return None
    img_name = Path(file_path).name
    split_json = data_root / task / 'train_test_split.json'
    if not split_json.exists():
        return None
    with open(split_json, 'r') as f:
        split_data = json.load(f)
    for split in ['train', 'test']:
        if split not in split_data:
            continue
        images = split_data[split]['images']
        trajs = split_data[split]['trajectories']
        key_wo_png = img_name.replace('.png', '')
        if key_wo_png in images and key_wo_png in trajs:
            try:
                theta_kappa = fit_theta_and_curvature(trajs[key_wo_png])
                return theta_kappa[2]
            except Exception:
                return None
    return None


def retrieve_similar_images(query_image: Path, task_name: str, data_root: Path, h5_path: Path,
                           num_within: int = 2, num_cross: int = 3, device: torch.device = torch.device('cpu'),
                           retrieval_method: str = 'clip'):
    """
    retrieve similar images, support CLIP and SigLIP two methods
    
    Args:
        retrieval_method: 'clip' or 'siglip'
    """
    # load library
    feats, filenames = load_h5_gallery(h5_path)
    task_to_indices = build_task_indices(filenames)
    similar_tasks = AffordanceRetrievalDataset.TASK_SIMILARITY_RULES.get(task_name, [])

    # compute query feature
    img = Image.open(query_image).convert('RGB')
    
    if retrieval_method == 'clip':
        clip_model = load_clip_model(device)
        q = compute_clip_feature(img, clip_model, device)  # (D,)
        print(f'use CLIP retrieval, feature dimension: {q.shape}')
    elif retrieval_method == 'siglip':
        siglip_model = load_siglip_model(device)
        q = compute_siglip_feature(img, siglip_model, device)  # (D,)
        print(f'use SigLIP retrieval, feature dimension: {q.shape}')
    else:
        raise ValueError(f"unsupported retrieval method: {retrieval_method}")

    # within-task retrieval
    within = []
    if task_name in task_to_indices and num_within > 0:
        idxs = task_to_indices[task_name]
        G = feats[idxs]  # (N, D)
        sims = (G @ q)
        order = np.argsort(-sims)
        for k in order[:num_within]:
            i = idxs[int(k)]
            within.append((filenames[i], float(sims[int(k)])))

    # cross-task retrieval
    cross = []
    if similar_tasks and num_cross > 0:
        cand_indices = []
        for t in similar_tasks:
            cand_indices.extend(task_to_indices.get(t, []))
        if cand_indices:
            G = feats[cand_indices]
            sims = (G @ q)
            order = np.argsort(-sims)
            picked = set()
            for k in order:
                if len(cross) >= num_cross:
                    break
                i = cand_indices[int(k)]
                fp = filenames[i]
                if fp in picked:
                    continue
                cross.append((fp, float(sims[int(k)])))
                picked.add(fp)

    # construct theta
    def build_outputs(pairs):
        outs = []
        for fp, sc in pairs:
            theta = get_theta_for_image(fp, data_root)
            vec = angle_to_vector(theta) if theta is not None else None
            resolved = resolve_gallery_image_path(fp, data_root)
            outs.append({'path': resolved, 'score': sc, 'theta': vec})
        return outs

    within_out = build_outputs(within)
    cross_out = build_outputs(cross)
    return within_out, cross_out

# ========== main process ==========

def main():
    parser = argparse.ArgumentParser(description='Single-image inference for theta direction (with CLIP/SigLIP retrieval)')
    parser.add_argument('--config', type=str, help='Path to config file')
    parser.add_argument('--image', type=str, required=True, help='Path to input image')
    parser.add_argument('--task', type=str, default=None,
                        help='Task name for retrieval (required when K>0; omit to run K=0 inference)')
    parser.add_argument('--num-within-task', type=int, default=3, help='Number of within-task similar images to use when K>0')
    parser.add_argument('--num-cross-task', type=int, default=3, help='Number of cross-task similar images to use when K>0')
    parser.add_argument('--h5', type=str, default=None, help='Path to h5 feature gallery (default: use config.data.h5_features_path)')
    parser.add_argument('--retrieve-only', action='store_true', help='Only do retrieval and print results')
    parser.add_argument('--save', type=str, default='demo/pred.png', help='Path to save visualization (optional)')
    parser.add_argument('--device', type=str, default='auto', help='cuda|cpu|auto (default auto)')
    parser.add_argument('--gt-theta', type=float, default=None, help='Optional ground-truth angle (radians) for visualization')
    parser.add_argument('--retrieval-method', type=str, default='clip', choices=['clip', 'siglip'], help='Retrieval method: clip or siglip (default: clip)')
    parser.add_argument('--segment-object', type=str, default=None, help='Object to segment (e.g., "drawer", "microwave"). Omit to skip segmentation')
    parser.add_argument('--save-segmented', type=str, default="demo/segmented.png", help='Path to save segmented image (optional)')
    parser.add_argument('--enable-affordance', action='store_true', help='Enable affordance transfer to get contact point')
    parser.add_argument('--prompt', type=str, default='open the drawer', help='Text prompt for affordance transfer')
    args = parser.parse_args()

    # Device
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)

    # Config
    if args.config:
        config = Config.from_yaml(args.config)
    else:
        config = get_default_config()
    
    data_root = Path(config.data.data_path)
    
    # Use h5 path from config if not provided via command line
    h5_path = args.h5 if args.h5 else config.data.h5_features_path

    K = config.model.K

    # Degrade to K=0 when no task name is provided
    if K > 0 and args.task is None:
        print('Warning: K>0 in config but --task not specified; falling back to K=0 inference.')
        K = 0

    if K == 0:
        print('K=0, only use target image for inference')
        within, cross = [], []
    else:
        within, cross = retrieve_similar_images(
            query_image=Path(args.image),
            task_name=args.task,
            data_root=data_root,
            h5_path=Path(h5_path),
            num_within=min(K, args.num_within_task),  # limit to K
            num_cross=min(K, args.num_cross_task),    # limit to K
            device=device,
            retrieval_method=args.retrieval_method,
        )

        print(f'\n== retrieval results (within-task, max {K} images)==')
        for i, it in enumerate(within, 1):
            print(f'{i}. score={it["score"]:.4f}  path={it["path"]}  theta={it["theta"]}')
        print(f'\n== retrieval results (cross-task, max {K} images)==')
        for i, it in enumerate(cross, 1):
            print(f'{i}. score={it["score"]:.4f}  path={it["path"]}  theta={it["theta"]}')

    if args.retrieve_only:
        return

    # ========== enter model inference ==========
    
    task_name = args.task  # may be None when K=0
    ablation_mode = getattr(config.model, 'ablation_mode', 'full')

    ckpt_dir = Path(config.logging.checkpoint_dir)
    ckpt_path = (
        ckpt_dir / f'{task_name}_K{K}_{ablation_mode}_50.pt'
        if task_name else ckpt_dir / 'tf_regressor_best.pt'
    )
    if not ckpt_path.exists():
        possible_names = [
            'tf_regressor_best.pt',
            'best_model.pt',
            'model_best.pt',
            'checkpoint_best.pt'
        ]
        if task_name:
            possible_names = [
                f'{task_name}_K{K}_{ablation_mode}_best.pt',
                f'{task_name}_K{K}_{ablation_mode}.pt',
                f'{task_name}_K{K}_best.pt',
                f'{task_name}_K{K}.pt',
            ] + possible_names
        for name in possible_names:
            alt_path = Path(config.logging.checkpoint_dir) / name
            if alt_path.exists():
                ckpt_path = alt_path
                break
        else:
            raise FileNotFoundError(f"no model checkpoint file found, tried: {ckpt_path} and other common names")
    
    checkpoint = torch.load(str(ckpt_path), map_location=device)
    print(f'load checkpoint: {ckpt_path}')

    # create vision encoder
    freeze_vision = getattr(config.model, 'freeze_vision_tower', True)
    vision_encoder = PatchFeatureEncoder(
        vision_tower_name=config.model.vision_tower_name,
        out_dim=config.model.img_feature_dim,
        freeze_vision_tower=freeze_vision,
    ).to(device)

    model = TransformerRegressor(
        token_dim=config.model.img_feature_dim,
        d_model=config.model.hidden_dim,
        num_layers=config.model.num_layers,
        num_heads=config.model.num_heads,
        dim_feedforward=config.model.hidden_dim * 4,
        dropout=config.model.dropout,
        normalize_output=True,
        K=K,
        use_contact_point=config.model.use_contact_point,
        ablation_mode=ablation_mode,
    ).to(device)

    # load model weights
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # load vision encoder weights (if exists and not frozen)
    if not freeze_vision and 'vision_state_dict' in checkpoint:
        vision_encoder.load_state_dict(checkpoint['vision_state_dict'])
    
    model.eval()
    vision_encoder.eval()

    # model image preprocessing
    model_transform = T.Compose([
        T.Resize((config.data.img_size, config.data.img_size)),
        T.ToTensor(),
    ])

    # load and optionally segment target image
    in_img = Image.open(args.image).convert('RGB')
    
    # if specified, segment object first
    if args.segment_object:
        print(f'start segmenting object: {args.segment_object}')
        in_img = segment_object(in_img, args.segment_object, device)
        print('segmentation completed')
        
        # save segmented image
        if args.save_segmented:
            seg_path = Path(args.save_segmented)
            seg_path.parent.mkdir(parents=True, exist_ok=True)
            in_img.save(seg_path)
            print(f'segmented image saved to: {seg_path}')
    
    
        
    print('\n== start model inference ==')
    inference_start_time = time.time()
    
    img_tensor = model_transform(in_img)
    if not isinstance(img_tensor, torch.Tensor):
        img_tensor = T.ToTensor()(in_img)
    img_tensor = img_tensor.unsqueeze(0).to(device)

    # encode target image to get patch tokens
    encode_start_time = time.time()
    with torch.no_grad():
        target_tokens = vision_encoder(img_tensor)  # (1, N, D)
    encode_time = time.time() - encode_start_time
    print(f'target image encoding time: {encode_time:.4f} seconds')

    # assemble similar image tokens (priority within, then cross), and ensure number==K
    similar_tokens_tensor = None
    similar_thetas_tensor = None
    sim_scores_tensor = None
    
    if K > 0:
        # priority use within-task similar images, then use cross-task similar images
        candidates = within + cross
        sim_tokens_list = []
        sim_thetas_list = []
        sim_scores_list = []
        
        sim_encode_start_time = time.time()
        for item in candidates:
            if len(sim_tokens_list) >= K:
                break
            if item['theta'] is None:
                continue
            fp = item['path']
            try:
                im = Image.open(fp).convert('RGB')
                ten = model_transform(im)
                if not isinstance(ten, torch.Tensor):
                    ten = T.ToTensor()(im)
                ten = ten.unsqueeze(0).to(device)
                
                # encode similar image to get patch tokens
                with torch.no_grad():
                    sim_tokens = vision_encoder(ten)  # (1, N_sim, D)
                
                sim_tokens_list.append(sim_tokens.squeeze(0))  # (N_sim, D)
                sim_thetas_list.append(torch.tensor(item['theta'], dtype=torch.float32))
                sim_scores_list.append(item['score'])
            except Exception as e:
                print(f'warning: cannot process similar image {fp}: {e}')
                continue
        
        sim_encode_time = time.time() - sim_encode_start_time
        print(f'similar image encoding time: {sim_encode_time:.4f} seconds')
        
        if len(sim_tokens_list) == K:
            # construct (1, K, N_sim, D) tensor
            similar_tokens_tensor = torch.stack(sim_tokens_list).unsqueeze(0).to(device)  # (1, K, N_sim, D)
            similar_thetas_tensor = torch.stack(sim_thetas_list).unsqueeze(0).to(device)  # (1, K, 2)
            sim_scores_tensor = torch.tensor(sim_scores_list, dtype=torch.float32).unsqueeze(0).to(device)  # (1, K)
            print(f'successfully loaded {K} similar images for inference')
        else:
            print(f'warning: available similar images insufficient ({len(sim_tokens_list)}/{K}), fallback to K=0 inference')

    # inference
    model_inference_start_time = time.time()
    with torch.no_grad():
        pred_vec = model(
            tokens=target_tokens,  # (1, N, D)
            similar_tokens=similar_tokens_tensor,  # (1, K, N_sim, D) or None
            similar_thetas=similar_thetas_tensor,  # (1, K, 2) or None
            sim_scores=sim_scores_tensor,  # (1, K) or None
        )
        pred_vec = pred_vec.squeeze().detach().cpu().numpy().astype(float)  # (2,)
    model_inference_time = time.time() - model_inference_start_time
    print(f'model inference time: {model_inference_time:.4f} seconds')

    # unitize and output angle
    px, py = pred_vec[0], pred_vec[1]
    p_norm = float(np.sqrt(px * px + py * py) + 1e-8)
    pred_unit = np.array([px / p_norm, py / p_norm])
    pred_angle = math.degrees(math.atan2(pred_unit[1], pred_unit[0]))

    print(f'Pred vector: [{pred_vec[0]:.6f}, {pred_vec[1]:.6f}]')
    print(f'Pred unit:   [{pred_unit[0]:.6f}, {pred_unit[1]:.6f}]  angle(deg)={pred_angle:.2f}')

    # get contact point (if enabled affordance and has retrieval results)
    contact_point = None
    if args.enable_affordance and within:
        # use within-task similar image with highest similarity as source image
        src_img_path = within[0]['path']
        print(f'use source image for affordance transfer: {src_img_path}')
        contact_point = get_contact_point_from_affordance(
            src_img_path, in_img, args.prompt, data_root, use_real_traj=True
        )

    # visualization
    if args.save is not None:
        vis = in_img.copy()
        
        # use contact point as arrow start point (if exists)
        arrow_start = contact_point if contact_point else None
        vis = draw_arrow(vis, pred_unit, color='red', start_point=arrow_start)
        
        if args.gt_theta is not None:
            gt_angle_deg = math.degrees(args.gt_theta)
            gt_vec = [math.cos(args.gt_theta), math.sin(args.gt_theta)]
            vis = draw_arrow(vis, gt_vec, color='green', start_point=arrow_start)
            dot_val = float(np.clip(np.dot(pred_unit, gt_vec), -1.0, 1.0))
            err_deg = math.degrees(math.acos(dot_val))
            print(f'GT angle(deg)={gt_angle_deg:.2f}  |  err(deg)={err_deg:.2f}')
            
        out_path = Path(args.save)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        vis.save(out_path)
        print(f'Saved visualization to: {out_path}')
        
        if contact_point:
            print(f'arrow start point (contact point): {contact_point}')
    
    # total inference time statistics
    total_inference_time = time.time() - inference_start_time
    print('\n== inference time statistics ==')
    print(f'total inference time (without model loading): {total_inference_time:.4f} seconds')
    if K > 0:
        print(f'  - target image encoding: {encode_time:.4f} seconds')
        print(f'  - similar image encoding: {sim_encode_time:.4f} seconds' if 'sim_encode_time' in locals() else '  - similar image encoding: 0.0000 seconds')
        print(f'  - model inference: {model_inference_time:.4f} seconds')
    else:
        print(f'  - target image encoding: {encode_time:.4f} seconds')
        print(f'  - model inference: {model_inference_time:.4f} seconds')


if __name__ == '__main__':
    main()
