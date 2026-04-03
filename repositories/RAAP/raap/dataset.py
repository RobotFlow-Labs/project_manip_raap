import os
import json
import random
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image, ImageOps
import torchvision.transforms as transforms

from raap.utils.transform_traj import fit_theta_and_curvature


# Tasks excluded from similarity loading (no usable similarity files)
_EXCLUDED_TASKS = {'open_the_cabinet', 'close_the_cabinet'}


class AffordanceRetrievalDataset(Dataset):
    """Dataset for affordance prediction with retrieval-augmented reference images.

    Loads masked images and converts trajectories to theta (direction) vectors.
    Supports pre-computing K similar reference images per sample to enable
    retrieval-augmented inference at training and validation time.
    """

    # Cross-task similarity rules: defines which tasks share similar motions
    TASK_SIMILARITY_RULES: dict = {
        'close_the_drawer':    ['close_the_microwave'],
        'open_the_drawer':     ['open_the_microwave'],
        'close_the_cabinet':   ['close_the_drawer', 'close_the_microwave'],
        'open_the_cabinet':    ['open_the_drawer',  'open_the_microwave'],
        'close_the_microwave': ['close_the_drawer'],
        'open_the_microwave':  ['open_the_drawer'],
        'pickup_the_mug':      ['pickup_the_cup', 'pickup_the_mug_hoi'],
        'pickup_the_cup':      ['pickup_the_mug', 'pickup_the_mug_hoi'],
        'pickup_the_bowl':     ['pickup_the_bowl_hoi'],
        'pickup_the_bottle':   ['pickup_the_bottle_hoi'],
        'pickup_the_lid':      ['pickup_the_bowl', 'pickup_the_bottle'],
        'pickup_the_bowl_hoi':   ['pickup_the_bowl'],
        'pickup_the_bottle_hoi': ['pickup_the_bottle'],
        'pickup_the_mug_hoi':    ['pickup_the_mug', 'pickup_the_cup'],
    }

    def __init__(
        self,
        data_path,
        split='train',
        img_size=224,
        augment=True,
        task_filter=None,
        K=5,
        samples_per_image=3,
        top_k_within=10,
        top_k_cross=50,
        include_similar_tasks=True,
        deterministic_similar=False,
        use_contact_point=False,
    ):
        """
        Args:
            data_path: Path to droid_masked_images directory.
            split: 'train' or 'test'.
            img_size: Size to resize images to.
            augment: Whether to apply data augmentation.
            task_filter: List of task names to include, or None for all tasks.
            K: Number of similar images to retrieve (K=0 means only target image).
            samples_per_image: Number of samples to generate per target image.
            include_similar_tasks: Reserved for future use.
            deterministic_similar: If True, use top-K most similar images (validation);
                                   if False, use random sampling (training).
            use_contact_point: Whether to include contact point as model input.
        """
        self.data_path = Path(data_path)
        self.split = split
        self.img_size = img_size
        self.task_filter = task_filter
        self.K = K
        self.samples_per_image = samples_per_image
        self.top_k_within = top_k_within
        self.top_k_cross = top_k_cross
        self.include_similar_tasks = include_similar_tasks
        self.augment = augment
        self.deterministic_similar = deterministic_similar
        self.use_contact_point = use_contact_point

        if augment and split == 'train':
            self.transform = transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
                transforms.ToTensor(),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
            ])

        self.base_samples: list = []
        self.task_samples: dict = {}
        self.precomputed_samples: list = []
        self.similarity_dict: dict = {}
        self.train_samples: dict = {}  # retrieval library (always present, populated when K > 0)

        # Initialisation order matters: base data → similarity dict → retrieval library → precompute
        self._load_base_data()

        if K > 0:
            self._load_similarity_dict()
            self._load_train_samples_for_similarity()
        else:
            print("K=0, skipping similarity sample loading")

        self._generate_precomputed_samples()

        print(f"Loaded {len(self.base_samples)} base images for {split} split")
        print(f"Generated {len(self.precomputed_samples)} precomputed samples "
              f"(K={K}, samples_per_image={samples_per_image})")

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_sample(img_path: Path, task: str, img_key: str, trajectory: list) -> Optional[dict]:
        """Convert a trajectory to a theta vector and return a sample dict.

        Returns None if the trajectory cannot be processed.
        """
        try:
            theta_kappa = fit_theta_and_curvature(trajectory)
            theta_vec = theta_kappa[:2]
            return {
                'img_path': str(img_path),
                'theta': theta_vec,
                'task': task,
                'img_key': img_key,
                'trajectory': trajectory,
            }
        except Exception as e:
            print(f"Warning: Failed to process trajectory for {img_key}: {e}")
            return None

    def _load_base_data(self):
        """Load image paths and theta values for the configured split."""
        task_dirs = [d for d in self.data_path.iterdir()
                     if d.is_dir() and not d.name.startswith('.')]

        if self.task_filter is not None:
            tasks_to_load = set(self.task_filter)
            task_dirs = [d for d in task_dirs if d.name in tasks_to_load]
            print(f"Loading tasks: {sorted(tasks_to_load)}")

        for task_dir in task_dirs:
            split_file = task_dir / 'train_test_split.json'
            if not split_file.exists():
                print(f"Warning: {split_file} not found, skipping {task_dir.name}")
                continue

            with open(split_file, 'r', encoding='utf-8') as f:
                split_data = json.load(f)

            split_samples = split_data[self.split]
            images = split_samples['images']
            trajectories = split_samples['trajectories']

            task_samples_list = []
            for img_key in images:
                img_path = task_dir / 'images' / f'{img_key}.png'
                if not img_path.exists():
                    print(f"Warning: Image {img_path} not found, skipping")
                    continue
                if img_key not in trajectories:
                    print(f"Warning: No trajectory for {img_key}, skipping")
                    continue

                sample = self._build_sample(img_path, task_dir.name, img_key, trajectories[img_key])
                if sample is not None:
                    self.base_samples.append(sample)
                    task_samples_list.append(sample)

            if task_samples_list:
                self.task_samples[task_dir.name] = task_samples_list

    def _load_similarity_dict(self):
        """Load per-image similarity info from JSON files into self.similarity_dict."""
        tasks_to_check = set(self.task_samples.keys())

        # For non-train splits, cross-task references may point to tasks not in task_samples;
        # scan all task directories for val_similarities.json files.
        if self.split != 'train':
            for task_dir in self.data_path.iterdir():
                if task_dir.is_dir() and not task_dir.name.startswith('.'):
                    if (task_dir / 'val_similarities.json').exists():
                        tasks_to_check.add(task_dir.name)

        for task in tasks_to_check:
            if task in _EXCLUDED_TASKS:
                continue

            if self.split == 'train':
                sim_json = self.data_path / task / 'train_image_similarities.json'
            else:
                sim_json = self.data_path / task / 'val_similarities.json'
                if not sim_json.exists():
                    sim_json = self.data_path / task / 'train_image_similarities.json'

            if not sim_json.exists():
                continue

            with open(sim_json, 'r', encoding='utf-8') as f:
                sim_data = json.load(f)

            if task not in self.task_samples:
                continue

            for img_name, sim_info in sim_data.items():
                # Strip excluded tasks from cross-task entries
                if 'cross_task' in sim_info:
                    for excluded in _EXCLUDED_TASKS:
                        sim_info['cross_task'].pop(excluded, None)
                self.similarity_dict[(task, img_name)] = sim_info

    def _load_train_samples_for_similarity(self):
        """Populate self.train_samples — the retrieval library used at runtime."""
        tasks_to_load = set(self.task_samples.keys())

        # Expand with cross-task similar tasks so they are also available for retrieval
        for task in list(tasks_to_load):
            tasks_to_load.update(self.TASK_SIMILARITY_RULES.get(task, []))

        print(f"Loading train samples for similarity library: {sorted(tasks_to_load)}")

        for task in tasks_to_load:
            split_file = self.data_path / task / 'train_test_split.json'
            if not split_file.exists():
                continue

            with open(split_file, 'r', encoding='utf-8') as f:
                split_data = json.load(f)

            train_split = split_data['train']
            images = train_split['images']
            trajectories = train_split['trajectories']

            task_list = []
            for img_key in images:
                img_path = self.data_path / task / 'images' / f'{img_key}.png'
                if not img_path.exists() or img_key not in trajectories:
                    continue
                sample = self._build_sample(img_path, task, img_key, trajectories[img_key])
                if sample is not None:
                    task_list.append(sample)

            if task_list:
                self.train_samples[task] = task_list
                print(f"  Loaded {len(task_list)} train samples for {task}")

    def _generate_similar_images_for_sample(self, target_sample, seed=None, deterministic=False):
        """Return K reference sample dicts for *target_sample*.

        Args:
            deterministic: If True, return the K highest-similarity candidates;
                           if False, sample K candidates randomly.
        """
        if self.K == 0:
            return []

        if seed is not None and not deterministic:
            random.seed(seed)

        target_task = target_sample['task']
        img_name = target_sample['img_key']
        if not img_name.endswith('.png'):
            img_name += '.png'
        sim_info = self.similarity_dict.get((target_task, img_name))

        all_candidates = []  # (task, img_key_with_ext, score)

        # Within-task candidates
        if sim_info and 'within_task' in sim_info:
            for k, score in list(sim_info['within_task'].items())[:self.top_k_within]:
                all_candidates.append((target_task, k, score))

        # Cross-task candidates
        if sim_info:
            cross_all = []
            for similar_task in self.TASK_SIMILARITY_RULES.get(target_task, []):
                if 'cross_task' in sim_info and similar_task in sim_info['cross_task']:
                    for k, v in sim_info['cross_task'][similar_task].items():
                        cross_all.append((similar_task, k, v))
            cross_all.sort(key=lambda x: x[2], reverse=True)
            all_candidates.extend(cross_all[:self.top_k_cross])

        # Deduplicate and remove the target itself
        seen = set()
        unique_candidates = []
        for task, k, score in all_candidates:
            if task == target_task and k == img_name:
                continue
            key = (task, k)
            if key not in seen:
                seen.add(key)
                unique_candidates.append((task, k, score))

        # Select candidates
        if deterministic:
            unique_candidates.sort(key=lambda x: x[2], reverse=True)
            selected_candidates = unique_candidates[:self.K]
        else:
            if len(unique_candidates) >= self.K:
                selected_candidates = random.sample(unique_candidates, self.K)
                random.shuffle(selected_candidates)
            else:
                selected_candidates = random.choices(unique_candidates, k=self.K) if unique_candidates else []

        # Fallback: fill up to K if not enough candidates
        if len(selected_candidates) < self.K:
            fallback_pool = [
                s for s in self.task_samples.get(target_task, [])
                if s['img_key'] != target_sample['img_key']
            ] + [
                s for s in self.train_samples.get(target_task, [])
                if s['img_key'] != target_sample['img_key']
            ]
            for sim_task in self.TASK_SIMILARITY_RULES.get(target_task, []):
                fallback_pool.extend(self.task_samples.get(sim_task, [])[:5])
                fallback_pool.extend(self.train_samples.get(sim_task, [])[:5])
                if len(fallback_pool) >= self.K * 2:
                    break

            if not fallback_pool:
                return [target_sample] * self.K

            needed = self.K - len(selected_candidates)
            extras = fallback_pool[:needed] if deterministic else random.choices(fallback_pool, k=needed)
            for s in extras:
                selected_candidates.append((s['task'], f"{s['img_key']}.png", 0.0))

        # Resolve candidate keys to actual sample dicts
        selected_samples = []
        for task, k, score in selected_candidates:
            k_no_ext = k.replace('.png', '')
            found = False
            for pool in (self.task_samples.get(task, []), self.train_samples.get(task, [])):
                for s in pool:
                    if s['img_key'] == k_no_ext:
                        entry = s.copy()
                        entry['similarity_score'] = score
                        selected_samples.append(entry)
                        found = True
                        break
                if found:
                    break
            if not found:
                print(f"Warning: Could not find sample {task}/{k_no_ext}")

        if len(selected_samples) < len(selected_candidates):
            print(f"Warning: Only found {len(selected_samples)} / {len(selected_candidates)} candidates")

        return selected_samples

    def _generate_precomputed_samples(self):
        """Pre-compute samples_per_image variants for every base sample."""
        for base_sample in self.base_samples:
            for sample_idx in range(self.samples_per_image):
                if self.K == 0:
                    similar_samples = None
                elif self.deterministic_similar:
                    similar_samples = self._generate_similar_images_for_sample(
                        base_sample, deterministic=True
                    )
                else:
                    seed = hash(f"{base_sample['img_key']}_{sample_idx}") % (2 ** 32)
                    similar_samples = self._generate_similar_images_for_sample(
                        base_sample, seed=seed, deterministic=False
                    )
                self.precomputed_samples.append({
                    'target_sample': base_sample,
                    'similar_samples': similar_samples,
                    'sample_idx': sample_idx,
                })

    # ------------------------------------------------------------------
    # Dataset protocol
    # ------------------------------------------------------------------

    def __len__(self):
        return len(self.precomputed_samples)

    def __getitem__(self, idx):
        precomputed = self.precomputed_samples[idx]
        target_sample = precomputed['target_sample']
        similar_samples = precomputed['similar_samples']

        do_hflip = (self.split == 'train' and self.augment and random.random() < 0.5)

        # Load target image
        try:
            target_pil = Image.open(target_sample['img_path']).convert('RGB')
            cp_x_n, cp_y_n = 0.0, 0.0
            if self.use_contact_point:
                try:
                    orig_w, orig_h = target_pil.size
                    traj = target_sample.get('trajectory')
                    if traj and len(traj) > 0:
                        cp_x_n = float(traj[0][0]) / orig_w if orig_w > 0 else 0.0
                        cp_y_n = float(traj[0][1]) / orig_h if orig_h > 0 else 0.0
                except Exception:
                    pass
            if do_hflip:
                target_pil = ImageOps.mirror(target_pil)
            target_image = self.transform(target_pil)
        except Exception as e:
            print(f"Error loading image {target_sample['img_path']}: {e}")
            target_image = torch.zeros(3, self.img_size, self.img_size)
            cp_x_n, cp_y_n = 0.0, 0.0

        target_theta = torch.tensor(target_sample['theta'], dtype=torch.float32)
        if do_hflip:
            target_theta[0] = -target_theta[0]
            if self.use_contact_point:
                cp_x_n = 1.0 - cp_x_n

        contact_point = (
            torch.tensor([cp_x_n, cp_y_n], dtype=torch.float32)
            if self.use_contact_point else None
        )

        # Load similar images
        similar_images, similar_thetas, sim_scores = [], [], []
        if self.K > 0 and similar_samples:
            for sim_sample in similar_samples:
                try:
                    sim_pil = Image.open(sim_sample['img_path']).convert('RGB')
                    if do_hflip:
                        sim_pil = ImageOps.mirror(sim_pil)
                    sim_img = self.transform(sim_pil)
                    sim_theta = torch.tensor(sim_sample['theta'], dtype=torch.float32)
                    if do_hflip:
                        sim_theta[0] = -sim_theta[0]
                    similar_images.append(sim_img)
                    similar_thetas.append(sim_theta)
                    sim_scores.append(sim_sample.get('similarity_score', 0.0))
                except Exception as e:
                    print(f"Error loading similar image {sim_sample['img_path']}: {e}")
                    similar_images.append(target_image)
                    similar_thetas.append(target_theta.clone())
                    sim_scores.append(0.0)

        result = {
            'image': target_image,
            'theta': target_theta,
            'task': target_sample['task'],
            'img_key': target_sample['img_key'],
            'base_img_key': target_sample['img_key'],
        }

        if self.use_contact_point:
            result['contact_point'] = contact_point

        if self.K > 0:
            result['img_key'] = f"{target_sample['img_key']}_v{precomputed['sample_idx']}"
            result['similar_images'] = (
                torch.stack(similar_images) if similar_images
                else torch.empty(0, 3, self.img_size, self.img_size)
            )
            result['similar_thetas'] = torch.stack(similar_thetas) if similar_thetas else torch.empty(0, 2)
            result['sim_scores'] = (
                torch.tensor(sim_scores, dtype=torch.float32) if sim_scores else torch.empty(0)
            )

        return result


def create_dataloaders(
    data_path,
    batch_size=32,
    img_size=224,
    num_workers=4,
    augment=True,
    task_filter=None,
    K=5,
    samples_per_image=3,
    val_samples_per_image=None,
    top_k_within=10,
    top_k_cross=50,
    include_similar_tasks=False,
    deterministic_val_similar=True,
    use_contact_point=False,
):
    """Create train and validation DataLoaders.

    Args:
        task_filter: Task names to include, e.g. ['open_the_microwave'], or None for all.
        K: Number of retrieved reference images (0 = no retrieval).
        samples_per_image: Training variants per image.
        val_samples_per_image: Validation variants per image (defaults to samples_per_image).
        include_similar_tasks: Reserved for future use.
        deterministic_val_similar: If True, validation always picks the top-K similar images.
        use_contact_point: Whether to include contact point in batch.
    """
    if val_samples_per_image is None:
        val_samples_per_image = samples_per_image

    train_dataset = AffordanceRetrievalDataset(
        data_path=data_path,
        split='train',
        img_size=img_size,
        augment=augment,
        task_filter=task_filter,
        K=K,
        samples_per_image=samples_per_image,
        top_k_within=top_k_within,
        top_k_cross=top_k_cross,
        include_similar_tasks=include_similar_tasks,
        deterministic_similar=False,
        use_contact_point=use_contact_point,
    )

    val_dataset = AffordanceRetrievalDataset(
        data_path=data_path,
        split='test',
        img_size=img_size,
        augment=False,
        task_filter=task_filter,
        K=K,
        samples_per_image=val_samples_per_image,
        top_k_within=top_k_within,
        top_k_cross=top_k_cross,
        include_similar_tasks=include_similar_tasks,
        deterministic_similar=deterministic_val_similar,
        use_contact_point=use_contact_point,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, val_loader


if __name__ == "__main__":
    data_path = "./datasets/droid_masked_images"
    print(f"Testing dataset with data_path: {data_path}")

    if not os.path.exists(data_path):
        print(f"Warning: Dataset path {data_path} does not exist.")
        print("Please ensure dataset is in ./datasets/droid_masked_images or modify data_path in config")
        exit(1)

    train_loader, val_loader = create_dataloaders(
        data_path, batch_size=4, task_filter=["open_the_microwave"], K=5, samples_per_image=3
    )

    print(f"Train loader: {len(train_loader)} batches")
    print(f"Val loader:   {len(val_loader)} batches")

    for batch in train_loader:
        print(f"Target images shape:  {batch['image'].shape}")
        print(f"Target thetas shape:  {batch['theta'].shape}")
        print(f"Similar images shape: {batch['similar_images'].shape}")
        print(f"Similar thetas shape: {batch['similar_thetas'].shape}")
        print(f"Tasks:      {batch['task']}")
        print(f"Image keys: {batch['img_key']}")
        break
