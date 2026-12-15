import numpy as np
def extract_hog(gray_64: np.ndarray, cell_size: int = 8, block_size: int = 2, n_bins: int = 9) -> np.ndarray:
    """纯手工 NumPy 实现的 HOG 特征提取（无第三方视觉库依赖）。"""
    img = gray_64.astype(np.float32) / 255.0
    # 1. 中心差分计算梯度幅值与无向梯度角 [0, 180)
    gx = np.zeros_like(img)
    gy = np.zeros_like(img)
    gx[:, 1:-1] = img[:, 2:] - img[:, :-2]
    gy[1:-1, :] = img[2:, :] - img[:-2, :]
    gx[:, 0] = img[:, 1] - img[:, 0]
    gx[:, -1] = img[:, -1] - img[:, -2]
    gy[0, :] = img[1, :] - img[0, :]
    gy[-1, :] = img[-1, :] - img[-2, :]

    mag = np.hypot(gx, gy)
    ang = np.degrees(np.arctan2(gy, gx)) % 180.0

    # 2. 按 cell_size×cell_size 划分网格并按角度线性插值投票到 9 个方向 bin
    h, w = img.shape
    cy, cx = h // cell_size, w // cell_size
    bin_width = 180.0 / n_bins
    bin_pos = ang / bin_width
    b0 = np.floor(bin_pos).astype(np.int32) % n_bins
    b1 = (b0 + 1) % n_bins
    w1 = bin_pos - np.floor(bin_pos)
    w0 = 1.0 - w1

    hist = np.zeros((cy, cx, n_bins), dtype=np.float32)
    cell_mag = mag.reshape(cy, cell_size, cx, cell_size).transpose(0, 2, 1, 3)
    cell_b0 = b0.reshape(cy, cell_size, cx, cell_size).transpose(0, 2, 1, 3)
    cell_b1 = b1.reshape(cy, cell_size, cx, cell_size).transpose(0, 2, 1, 3)
    cell_w0 = w0.reshape(cy, cell_size, cx, cell_size).transpose(0, 2, 1, 3)
    cell_w1 = w1.reshape(cy, cell_size, cx, cell_size).transpose(0, 2, 1, 3)

    for b in range(n_bins):
        hist[:, :, b] += ((cell_b0 == b) * cell_mag * cell_w0).sum(axis=(2, 3))
        hist[:, :, b] += ((cell_b1 == b) * cell_mag * cell_w1).sum(axis=(2, 3))

    # 3. 2×2 cell 组成重叠 Block 并做 L2-Hys 归一化
    by, bx = cy - block_size + 1, cx - block_size + 1
    blocks = []
    eps = 1e-5
    for y in range(by):
        for x in range(bx):
            vec = hist[y : y + block_size, x : x + block_size, :].ravel()
            vec = vec / np.sqrt(np.sum(vec * vec) + eps * eps)
            vec = np.minimum(vec, 0.2)
            vec = vec / np.sqrt(np.sum(vec * vec) + eps * eps)
            blocks.append(vec)
    return np.concatenate(blocks, axis=0)


if __name__=='__main__':
    from hog_features import CACHE,OUT,SPLIT,resize,hog
    from train_full import HAND,HandwrittenDataset
    import json,torch
    split=json.loads(SPLIT.read_text(encoding='utf8'))
    ds=HandwrittenDataset(HAND/'validation/characters',split['class_to_idx'],resize)
    images=np.stack([ds[i][0] for i in range(len(ds))])
    ref=np.stack([extract_hog(img) for img in images])
    batched=hog(torch.from_numpy(images).to('cuda' if torch.cuda.is_available() else 'cpu')).cpu().numpy()
    cached=np.load(CACHE/'hand_val.npy')
    assert np.array_equal(np.load(CACHE/'hand_val_labels.npy'),[v for p,v in ds.samples])
    metrics={'n':len(ds),'batched_max_abs':float(abs(batched-ref).max()),'cached_max_abs':float(abs(cached-ref).max())}
    print(metrics)
    assert metrics['batched_max_abs']<1e-4 and metrics['cached_max_abs']<1e-3
    (OUT/'hog_check.json').write_text(json.dumps(metrics,indent=2),encoding='utf8')
