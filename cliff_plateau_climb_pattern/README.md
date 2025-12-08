# Cliff-Plateau-Climb

Tracks layer-wise token similarity evolution in Vision Transformers, revealing the three-phase pattern: initial decorrelation (Cliff), extended low-similarity processing (Plateau), and terminal re-correlation (Climb).

**Metrics computed:**
- **Raw similarity**: Average pairwise cosine similarity of patch tokens
- **Centered similarity**: Same metric after mean-centering (removes anisotropy bias)
- **PE dominance ratio**: Relative strength of positional encodings vs patch embeddings

## Usage

```bash
python vit_metrics.py \
    --data_path /path/to/imagenet/val \
    --batch_size 64 \
    --num_workers 8 \
    --device cuda:0
```

This processes all three models (ViT-S/16, ViT-B/16, ViT-L/16) sequentially.

### Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--data_path` | Path to ImageNet validation set | required |
| `--batch_size` | Batch size for processing | `64` |
| `--num_workers` | DataLoader workers | `8` |
| `--device` | Device to use | `cuda:0` |

### Output

Generates one JSON file per model:

```
./
├── vit_small_patch16_224_metrics.json
├── vit_base_patch16_224_metrics.json
└── vit_large_patch16_224_metrics.json
```

Each JSON contains per-image similarity metrics at every layer (z0, z0+PE, and all transformer blocks), plus metadata and PE norm for computing the dominance ratio.