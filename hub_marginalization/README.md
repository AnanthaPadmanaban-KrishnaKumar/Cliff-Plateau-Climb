# Hub Marginalization

Quantifies attention dynamics and [CLS] token marginalization across layers using graph-theoretic analysis of the attention operator.

**Metrics computed:**
- **ACI** (Attention Consensus Index): Measures global mixing rate of the attention Markov operator
- **CCC** (CLS Centrality): Stationary mass on [CLS] token — lower values indicate hub marginalization
- **NC2**: Within-class / total scatter ratio (geometric quality)
- **NC4**: Nearest class centroid accuracy

## Usage

```bash
python tier1_consensus_nc_vit.py \
    --data /path/to/imagenet/val \
    --models vit_small_patch16_224 vit_base_patch16_224 vit_large_patch16_224 \
    --batch-size 256 \
    --workers 12 \
    --save-dir ./hub_marginalization_out \
    --aci-subsample 10000 \
    --device cuda:0
```

### Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--data` | Path to ImageNet validation set | required |
| `--models` | timm model names to analyze | required |
| `--batch-size` | Batch size | `32` |
| `--workers` | DataLoader workers | `8` |
| `--save-dir` | Output directory | `./tier1_out` |
| `--aci-subsample` | Images for per-image distributions | `10000` |
| `--device` | Device to use | `cuda:1` |
| `--seed` | Random seed | `123` |

### Output Structure

```
{save_dir}/
├── vit_small_patch16_224/
│   ├── layer_metrics.csv
│   ├── aci_ccc_vs_depth.png
│   └── token_only_control.png
├── vit_base_patch16_224/
│   └── ...
├── vit_large_patch16_224/
│   └── ...
├── scaling_fingerprint.csv
└── scaling_fingerprint.png
```
