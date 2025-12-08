# Mechanisms of Non-Monotonic Scaling in Vision Transformers

[[arXiv]](https://arxiv.org/abs/2511.21635)

Overview
We observe that deeper Vision Transformers can perform worse than shallower ones in certain regimes, which motivates a closer look at scaling assumptions. Through systematic empirical analysis of ViT-S, ViT-B, and ViT-L on ImageNet, we identify a consistent three-phase Cliff-Plateau-Climb pattern governing how representations evolve with depth, and introduce the Information Scrambling Index to quantify computational efficiency across model scales.
Key Findings

Non-monotonic scaling: ViT-B achieves superior geometric quality (NC2 = 1.679) compared to both smaller ViT-S (3.420) and larger ViT-L (4.173)
Cliff-Plateau-Climb pattern: All ViTs exhibit three distinct phases — initial decorrelation, extended low-similarity processing, and terminal re-correlation toward Neural Collapse
[CLS] marginalization: Better performance correlates with bypassing the [CLS] token (~99% centrality reduction in ViT-B) in favor of distributed consensus among patch tokens
Depth inefficiency in large models: ViT-L requires ~18 layers to reach what ViT-B achieves in 8, with extra depth spent on unproductive information re-mixing

```
Project Structure
Cliff-Plateau-Climb/
├── cliff_plateau_climb_pattern/
│   └── ...
├── information_scrambling_index/
│   └── ...
├── hub_marginalization/
│   └── ...
├── LICENSE
└── README.md
```

| Component | Description |
|-----------|-------------|
| [cliff_plateau_climb](./cliff_plateau_climb_pattern/) | Layer-wise token similarity analysis revealing the three-phase pattern |
| [information_scrambling_index](./information_scrambling_index/) | Quantifies cross-patch information mixing via reconstruction probes |
| [hub_marginalization](./hub_marginalization/) | Graph-theoretic analysis of attention dynamics (ACI/CCC) and Neural Collapse metrics |

## Citation

```bibtex
@misc{kumar2025mechanismsnonmonotonicscalingvision,
      title={Mechanisms of Non-Monotonic Scaling in Vision Transformers}, 
      author={Anantha Padmanaban Krishna Kumar},
      year={2025},
      eprint={2511.21635},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2511.21635}, 
}
```

## License

This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.
