import math
import torch
from torch.utils.data import Dataset, Subset, DataLoader
import torchvision.transforms as transforms
from skimage.segmentation import slic
import json
import lmdb
import random
import os
from torch import nn
from torch import optim
from typing import Tuple, Callable, Optional, List
from collections import OrderedDict
from model import SpectralSharedEncoder
from Adaption import AdapterEncoder, print_trainable_parameters
import numpy as np
from sklearn.metrics import confusion_matrix, cohen_kappa_score, f1_score, recall_score, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
def read_meta(txn):
    meta_bytes = txn.get(b"__meta__")
    if meta_bytes is None:
        raise RuntimeError("__meta__ not found in lmdb")
    meta = json.loads(meta_bytes.decode("utf-8"))
    return meta


def build_label_index(env, num_samples):
    label_to_indices = {}
    with env.begin(write=False) as txn:
        for idx in tqdm(range(num_samples), desc="Indexing"):
            key = f"{idx:08d}".encode()
            meta = json.loads(bytes(txn.get(key + b":meta")).decode("utf-8"))
            if meta is None:
                continue
            label = meta["label"]

            if label not in label_to_indices:
                label_to_indices[label] = []
            label_to_indices[label].append(idx)

    return label_to_indices

def sample_indices_per_class(label_to_indices, k=10, seed=42):
    """
    每个 label 采样 k 个 index（不放回）。
    某类数量少于 k 时，就全取。
    返回一个“被选中的总 index 列表”。
    """
    random.seed(seed)
    train_indices = []
    test_indices = []
    if isinstance(k, int):
        for label, indices in label_to_indices.items():
            random.shuffle(indices)
            train_indices.extend(indices[:k])
            test_indices.extend(indices[k:])
            print(f"label {label}: train samples: {len(indices[:k])}  test samples: {len(indices[k:])}")
    elif isinstance(k, float):
        for label, indices in label_to_indices.items():
            random.shuffle(indices)
            train_indices.extend(indices[:math.ceil(k * len(indices))])
            test_indices.extend(indices[math.ceil(k * len(indices)):])
            print(
                f"label {label}: train samples: {len(indices[:math.ceil(k * len(indices))])}  test samples: {len(indices[math.ceil(k * len(indices)):])}")

    print(f"total train samples: {len(train_indices)}, total test samples: {len(test_indices)}")
    return train_indices, test_indices

def hyperspectral_superpixels(
        img_hwc,
        n_segments=100,
        compactness=5,
        max_iter=10,
        sigma=0,
        start_label=0,
):
    """
    基于 SLIC 的高光谱超像素分割，并返回：
      - 每个超像素的平均光谱向量 (N, C)
      - 每个超像素的重心 (N, 2)  (row, col)

    参数：
        img_hwc: np.ndarray, 形状 (H, W, C)
        n_segments: 期望的超像素数
        compactness: SLIC 的紧致度参数
        max_iter: SLIC 迭代次数
        sigma: 预平滑
        start_label: 超像素标签起始值（0 或 1）

    返回：
        mean_spectra: (N, C) 每个超像素的平均光谱
        centers:      (N, 2) 每个超像素重心 (row, col)
        labels:       (H, W) 每个像素对应的超像素ID
    """
    # img_hwc = img_hwc[200:225,150:175]

    H, W, C = img_hwc.shape


    labels = slic(
        img_hwc,
        n_segments=n_segments,
        compactness=compactness,
        max_num_iter=max_iter,
        sigma=sigma,
        start_label=start_label,
    )  # (H, W), 标签 0..N-1 或 1..N
    # import matplotlib.pyplot as plt
    # img_show = img_hwc[..., 20]
    # img_show = (img_show - img_show.min()) / (img_show.max() - img_show.min())
    # img_rgb = np.stack([img_show]*3, axis=-1)
    # vis = mark_boundaries(img_rgb, labels, color=(1, 0, 0))

    # plt.imsave('slic.png', vis)

    # 若 start_label=0，则 N = labels.max() + 1
    # 若 start_label=1，则 N = labels.max()
    if start_label == 0:
        N = int(labels.max()) + 1
    else:
        N = int(labels.max())

    # ---- 2. 计算每个超像素的平均光谱 (N, C) ----
    labels_flat = labels.reshape(-1)  # (H*W,)
    img_flat = img_hwc.reshape(-1, C)  # (H*W, C)

    counts = np.bincount(labels_flat, minlength=N).astype(np.float64)  # (N,)

    mean_spectra = np.zeros((N, C), dtype=np.float32)

    # 对每个波段用带权 bincount 求均值
    for c in range(C):
        band = img_flat[:, c]  # (H*W,)
        sum_per_label = np.bincount(labels_flat, weights=band, minlength=N)  # (N,)
        mean_spectra[:, c] = (sum_per_label / np.maximum(counts, 1e-6)).astype(np.float32)

    # ---- 3. 计算每个超像素的重心 (N, 2) ----
    ys, xs = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    ys_flat = ys.reshape(-1).astype(np.float64)
    xs_flat = xs.reshape(-1).astype(np.float64)

    sum_y = np.bincount(labels_flat, weights=ys_flat, minlength=N)  # (N,)
    sum_x = np.bincount(labels_flat, weights=xs_flat, minlength=N)  # (N,)

    center_y = sum_y / np.maximum(counts, 1e-6) / H  # (N,)
    center_x = sum_x / np.maximum(counts, 1e-6) / W  # (N,)

    centers = np.stack([center_y, center_x], axis=1).astype(np.float32)  # (N, 2), (row, col)

    mean_spectra_pad = np.zeros((n_segments, C), dtype=mean_spectra.dtype)
    centers_pad = np.zeros((n_segments, 2), dtype=centers.dtype)
    mean_spectra_pad[:N] = mean_spectra[:N]
    centers_pad[:N] = centers[:N]
    mask = np.zeros((n_segments,), dtype=bool)
    mask[:N] = True
    return mean_spectra_pad, centers_pad, mask, labels


class SceneClassificationDatasetLMDB(Dataset):
    def __init__(self, lmdb_path: str, indices: list, transform: Optional[Callable] = None):
        self.lmdb_path = lmdb_path
        self.indices = indices
        self.transform = transform

        self._env = None
        self._txn = None

    def __len__(self):
        return len(self.indices)

    def _ensure_open(self):
        if self._env is None:
            self._env = lmdb.open(
                self.lmdb_path, readonly=True, lock=False, subdir=True,
                readahead=True, max_readers=8192,
            )
            self._txn = self._env.begin(write=False, buffers=True)

    def _load_data(self, key, suffix, dtype, shape):
        buf = self._txn.get(key + suffix)
        if buf is None:
            raise KeyError(f"Missing {suffix.decode()} for {key!r}")
        arr = np.frombuffer(buf, dtype=np.dtype(dtype))
        arr = arr.reshape(tuple(shape), order="C").copy()
        return torch.from_numpy(arr).float()

    def __getitem__(self, idx: int):
        self._ensure_open()
        key = f'{self.indices[idx]:08d}'.encode()
        meta = json.loads(bytes(self._txn.get(key + b":meta")).decode("utf-8"))
        img = self._load_data(key, b":data", meta["data_dtype"], meta["data_shape"])
        wave = self._load_data(key, b":wave", meta["wave_dtype"], meta["wave_shape"]).numpy()
        label = meta['label']

        if self.transform is not None:
            # a. 空间增强：利用 Tensor 的维度操作，极其快速
            # 随机水平翻转
            if random.random() > 0.5:
                img = torch.flip(img, dims=[2])
                # 随机垂直翻转
            if random.random() > 0.5:
                img = torch.flip(img, dims=[1])
            # 随机 90/180/270 度旋转
            if random.random() > 0.5:
                k = random.randint(1, 3)
                img = torch.rot90(img, k, dims=[1, 2])

            # b. 光谱增强：随机缩放亮度（Spectral Jittering）
            # 这不会改变地物光谱曲线的形状，只会改变整体强度，模拟光照变化
            scale = random.uniform(0.9, 1.1)
            img = img * scale
        data = img.numpy().transpose(1, 2, 0)
        data_, pos, mask, _ = hyperspectral_superpixels(data)
        red_idx = int(np.argmin(np.abs(wave - 650)))
        green_idx = int(np.argmin(np.abs(wave - 550)))
        blue_idx = int(np.argmin(np.abs(wave - 475)))
        img = img[[red_idx, green_idx, blue_idx], :, :]

        return img, data_, wave.astype(np.float32), pos, mask, np.array(label).astype(np.longlong)


def build_hsi_dataset_lmdb(
        lmdb_path,
        train_ratio,
        val_ratio,
        transform,
        seed=0,
        train_num_per_class=None
):
    src_env = lmdb.open(lmdb_path, subdir=True, readonly=True, lock=False)
    with src_env.begin(write=False) as txn:
        meta = read_meta(txn)
    num_samples = meta["num_samples"]
    label_to_indices = build_label_index(src_env, num_samples)
    src_env.close()
    if train_num_per_class is not None:
        # 1. 固定数量模式：每类随机选 train_num_per_class 个
        train_indices = []
        test_indices = []
        rng = random.Random(seed)

        for label in sorted(label_to_indices.keys()):
            indices = label_to_indices[label]
            rng.shuffle(indices) 
            train_indices.extend(indices[:train_num_per_class])
            test_indices.extend(indices[train_num_per_class:])

        print(f"✅ Fixed Sampling: {train_num_per_class} samples per class selected.")
    else:
        train_indices, test_indices = sample_indices_per_class(label_to_indices, k=train_ratio, seed=seed)

    train_ds = SceneClassificationDatasetLMDB(
        lmdb_path=lmdb_path,
        indices=train_indices,
        transform=transform,
    )

    test_ds = SceneClassificationDatasetLMDB(
        lmdb_path=lmdb_path,
        indices=test_indices,
    )

    if val_ratio:
        n_total = len(test_indices)
        g = torch.Generator().manual_seed(seed)
        indices = torch.randperm(n_total, generator=g).tolist()
        n_val = int(n_total * val_ratio)
        val_idx = indices[:n_val]
        val_ds = Subset(test_ds, val_idx)
    else:
        val_ds = None
    return train_ds, test_ds, val_ds


def set_requires_grad(module, flag: bool):
    for p in module.parameters():
        p.requires_grad = flag


def save_best_model(model, optimizer, metrics, epoch, CM, checkpoint_dir):
    """保存最佳模型权重、指标，并绘制混淆矩阵"""
    checkpoint_dir = os.path.abspath(checkpoint_dir)
    os.makedirs(checkpoint_dir, exist_ok=True)

    # 1. 保存模型权重和所有指标
    save_path = os.path.join(checkpoint_dir, 'best_model.pth')
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'metrics': metrics  # 包含 OA, AA, Kappa, F1
    }, save_path)

    # 2. 绘制并保存混淆矩阵
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f' ')
    plt.xlabel('')
    plt.ylabel('True Label')
    plt.savefig('HRSSC.png', dpi=300)
    plt.close()  # 关闭画布节省内存

    print(f"⭐ [Epoch {epoch + 1}] 最佳模型已保存! OA: {metrics['OA']:.4f}")


def freeze_all_backbone(model):
    """
    冻结除最后 fc 以外的所有层
    """
    for name, param in model.named_parameters():
        if 'backbone' in name:  # fc 以外全部冻结
            param.requires_grad = False
        else:
            param.requires_grad = True


if __name__ == '__main__':
    pretrain = True
    Liner_prob = True
    STAGE1_EPOCH = 50
    STAGE2_EPOCH = 10
    STAGE3_EPOCH = 10

    batch_size = 8
    # ########################################
    # # 1. DataLoader
    # ########################################

    # # RGB图像（3通道） - 可以做全部变换
    # transform_rgb = transforms.Compose([
    #     transforms.RandomResizedCrop(256, scale=(0.85, 1.0), interpolation=3),
    #     transforms.RandomHorizontalFlip(),
    #     transforms.RandomVerticalFlip(),
    #     transforms.ColorJitter(brightness=0.2, contrast=0.2),
    #     transforms.Normalize([0.5], [0.5]),  # 可以加
    # ])
    # transform_hyper = transforms.Compose([
    #     transforms.RandomResizedCrop(256, scale=(0.8, 1.0), interpolation=3),  # 3 is bicubic
    #     transforms.RandomHorizontalFlip(),
    #     transforms.RandomVerticalFlip(),

    # ])

    # transform_rgb = transforms.Compose([
    #     transforms.RandomResizedCrop(256, scale=(0.8, 1.0), interpolation=3),  # 3 is bicubic
    #     transforms.RandomHorizontalFlip(),
    #     transforms.RandomVerticalFlip(),
    # ])
    transform_train = transforms.Compose([
        transforms.RandomResizedCrop(256, scale=(0.5, 1.0), interpolation=3),  # 3 is bicubic
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
    ])

    # transform_train = None

    train_ds, test_ds, val_ds = build_hsi_dataset_lmdb(
        lmdb_path=r"HSRS-SC_LMDB",
        train_ratio=None,
        val_ratio=None,
        transform=transform_train,
        seed=42,
        train_num_per_class=10)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=8,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2,
        drop_last=False
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=8,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2,
        drop_last=False
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=8,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=4,

    )

    # ########################################
    # # 2. 模型、设备、损失函数、优化器
    # ########################################

    epochs = 200

    foundationmodel = SpectralSharedEncoder(
        embedding_dim=256,
        encoder_depth=8,
        decoder_depth=4,
        num_heads=8, )

    ckpt = torch.load('10_base_mask95_checkpoint.pt')
    weights = OrderedDict()
    for k, v in ckpt['model'].items():
        name = k[7:]
        weights[name] = v
    foundationmodel.load_state_dict(weights)
    print('✅ Weights loaded.')

    model = AdapterEncoder(backbone=foundationmodel,
                           class_num=5,
                           frez_patch_embeding=True,
                           unfrez_block_num=0,
                           frez_normal=False,
                           frez_global_token=True,
                           )

    print_trainable_parameters(model)

    model.cuda()

    # optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.05,
    #                         betas=(0.9, 0.95), eps=1e-6)
    optimizer = optim.AdamW((p for p in model.parameters() if p.requires_grad),
                            lr=1e-4,
                            weight_decay=5e-4,
                            betas=(0.9, 0.95),
                            eps=1e-6)

    optimizer.zero_grad()
    loss_ce = nn.CrossEntropyLoss()
    best_oa = 0.0  # 初始化最佳OA为0.0
    checkpoint_dir = r'HSRS0610'
    steps = 0
    for epoch in range(epochs):

        # len_dataloader = min(len(source_train_DataLoader), len(target_train_DataLoader))
        len_dataloader = len(train_loader)
        data_source_iter = iter(train_loader)
        # print(f"Epoch{epoch}: Total samples:{len_dataloader}***************************************************************")
        iters = 0
        while iters < len_dataloader:
            model.train()
            model.zero_grad()

            source_data, source_sp, source_wave, source_pos, source_mask, class_labels = data_source_iter.__next__()

            source_sp = source_sp.cuda()
            source_data = source_data.cuda()
            source_wave = source_wave.cuda()
            source_pos = source_pos.cuda()
            source_mask = source_mask.cuda()
            class_labels = class_labels.cuda()

            domain_label = torch.zeros((batch_size,), dtype=torch.long).cuda()

            source_cls_logits, source_feats = model(source_data,
                                                    source_sp,
                                                    source_wave,
                                                    source_pos,
                                                    source_mask)

            # prob_s = F.softmax(source_cls_logits, dim=1)
            cls_loss = loss_ce(source_cls_logits, class_labels)

            loss = cls_loss
            loss.backward()
            optimizer.step()
            iters += 1
            steps += 1
            if steps % 100 == 0:
                # print(f"[Step {steps}] Loss: {loss.item():.4f} | cls Loss: {cls_loss.item():.4f} | jmmd loss: {jmmd_loss.item():.4f}")
                print(f"[Step {steps}] Loss: {loss.item():.4f} ")

        if (epoch + 1) % 1 == 0:

            model.eval()
            target_preds = []
            target_labels = []
            with torch.no_grad():
                for (target_data, target_sp, target_wave, target_pos, target_mask, class_labels) in test_loader:
                    target_sp = target_sp.cuda()
                    target_data = target_data.cuda()
                    target_wave = target_wave.cuda()
                    target_pos = target_pos.cuda()
                    target_mask = target_mask.cuda()
                    class_labels = class_labels.cuda()

                    target_cls_logits, target_domain_logits = model(target_data,
                                                                    target_sp,
                                                                    target_wave,
                                                                    target_pos,
                                                                    target_mask)
                    target_preds.append(target_cls_logits.argmax(-1).cpu())
                    target_labels.append(class_labels.cpu())

            y_pred = torch.cat(target_preds).numpy()
            y_true = torch.cat(target_labels).numpy()

            cm = confusion_matrix(y_true, y_pred)
            OA = (y_true == y_pred).mean()
            AA = np.mean(np.diag(cm) / (cm.sum(axis=1) + 1e-6))
            Kappa = cohen_kappa_score(y_true, y_pred)
            F1 = f1_score(y_true, y_pred, average='weighted')
            print(f'[Epoch {epoch + 1}] Result -> OA: {OA:.4f} | AA: {AA:.4f} | Kappa: {Kappa:.4f} | F1: {F1:.4f}')

            # --- 判断并保存最佳模型 ---
            if OA > best_oa:
                best_oa = OA
                best_metrics = {'OA': OA, 'AA': AA, 'Kappa': Kappa, 'F1': F1}

                save_best_model(model, optimizer, best_metrics, epoch, cm, checkpoint_dir)

    a = 0