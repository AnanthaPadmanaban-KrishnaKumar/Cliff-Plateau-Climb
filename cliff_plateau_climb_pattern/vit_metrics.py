#!/usr/bin/env python3
"""
Vision Transformer Metric Generation Script
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.datasets as datasets
from torch.utils.data import DataLoader
import numpy as np
import timm
import timm.data
from pathlib import Path
import json
import argparse
from tqdm import tqdm
from typing import Dict, Tuple
import random
from datetime import datetime


class ViTFeatureExtractor:
    """Extract features from Vision Transformer at multiple stages"""
    
    def __init__(self, model_name: str, device: str = 'cuda'):
        self.device = torch.device(device)
        self.model_name = model_name
        self.features = {}
        self.hooks = []
        
        self.model = timm.create_model(model_name, pretrained=True)
        self.model = self.model.to(self.device)
        self.model.eval()
        
        self.num_blocks = len(self.model.blocks)
        self.hidden_dim = self.model.blocks[0].norm1.normalized_shape[0]
        self._register_hooks()
    
    def _register_hooks(self):
        """Register hooks for z0, z0+PE, and all transformer blocks"""
        
        # Hook for z0 (patch embeddings before CLS and PE)
        def hook_z0(module, input, output):
            self.features['z0'] = output.detach()
        
        # Hook for z0+PE (after positional embeddings and CLS token)
        def hook_z0_plus_pe(module, input, output):
            self.features['z0_plus_pe'] = output.detach()
        
        # Hook for each transformer block
        def create_block_hook(block_idx):
            def hook_fn(module, input, output):
                self.features[f'block_{block_idx}'] = output.detach()
            return hook_fn
        
        # Register z0 hook on patch_embed
        hook = self.model.patch_embed.register_forward_hook(hook_z0)
        self.hooks.append(hook)
        
        # Register z0+PE hook on pos_drop
        hook = self.model.pos_drop.register_forward_hook(hook_z0_plus_pe)
        self.hooks.append(hook)
        
        # Register hooks for each transformer block
        for idx, block in enumerate(self.model.blocks):
            hook = block.register_forward_hook(create_block_hook(idx))
            self.hooks.append(hook)
    
    def extract_features(self, images):
        """Extract features for a batch of images"""
        self.features.clear()
        if images.device != self.device:
            images = images.to(self.device)
        with torch.no_grad():
            _ = self.model(images)
        return dict(self.features)
    
    def cleanup(self):
        """Remove all hooks and clear features"""
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()
        self.features.clear()


def compute_similarity_metrics(token_tensor: torch.Tensor, has_cls_token: bool) -> Tuple[float, float]:
    """
    Compute raw and centered token similarity metrics using O(nd) algorithm
    
    Args:
        token_tensor: Shape [num_tokens, hidden_dim] for a single image
        has_cls_token: Whether the first token is CLS token
    
    Returns:
        raw_similarity: Average pairwise cosine similarity
        centered_similarity: Average pairwise cosine similarity after centering
    """
    # Remove CLS token if present
    if has_cls_token:
        tokens = token_tensor[1:, :]
    else:
        tokens = token_tensor
    
    # Verify expected token count (196 for 224x224 images with 16x16 patches)
    assert tokens.shape[0] == 196, f"Expected 196 tokens, got {tokens.shape[0]}"
    
    n = tokens.shape[0]
    
    # Raw similarity using O(nd) formula
    # mean_cos = (||sum(normalized_tokens)||^2 - n) / (n(n-1))
    tokens_normalized = F.normalize(tokens, p=2, dim=1)
    sum_normalized = tokens_normalized.sum(dim=0)
    sum_norm_squared = torch.norm(sum_normalized, p=2) ** 2
    raw_similarity = (sum_norm_squared.item() - n) / (n * (n - 1))
    
    # Centered similarity using same O(nd) formula
    # First center the tokens, then normalize, then apply formula
    tokens_centered = tokens - tokens.mean(dim=0, keepdim=True)
    tokens_centered_normalized = F.normalize(tokens_centered, p=2, dim=1, eps=1e-12)
    sum_centered_normalized = tokens_centered_normalized.sum(dim=0)
    sum_centered_norm_squared = torch.norm(sum_centered_normalized, p=2) ** 2
    centered_similarity = (sum_centered_norm_squared.item() - n) / (n * (n - 1))
    
    return raw_similarity, centered_similarity


def compute_l2_norm(token_tensor: torch.Tensor) -> float:
    """
    Compute average L2 norm of token vectors
    
    Args:
        token_tensor: Shape [num_tokens, hidden_dim] or [batch, num_tokens, hidden_dim]
    
    Returns:
        Average L2 norm across all tokens
    """
    if token_tensor.dim() == 3:
        # If batch dimension present, flatten first two dimensions
        token_tensor = token_tensor.reshape(-1, token_tensor.shape[-1])
    
    norms = torch.norm(token_tensor, p=2, dim=1)
    return norms.mean().item()


def worker_init_fn(worker_id, seed):
    """Initialize each worker with a deterministic seed"""
    np.random.seed(seed + worker_id)
    random.seed(seed + worker_id)


def analyze_model(model_name: str, dataset_root: str, batch_size: int, 
                  num_workers: int, seed: int, device: str = 'cuda:0') -> Dict:
    """
    Analyze a single model and collect metrics for all images
    
    Args:
        model_name: Name of the ViT model
        dataset_root: Root path to ImageNet validation folder
        batch_size: Batch size for DataLoader
        num_workers: Number of workers for DataLoader
        seed: Random seed for reproducibility
        device: CUDA device
    
    Returns:
        Dictionary containing metadata, results, and PE components
    """
    extractor = ViTFeatureExtractor(model_name=model_name, device=device)
    
    # Get model-specific data configuration
    data_config = timm.data.resolve_model_data_config(extractor.model)
    
    # Create model-specific transform
    transform = timm.data.create_transform(
        input_size=data_config['input_size'],
        is_training=False,
        mean=data_config['mean'],
        std=data_config['std'],
        interpolation=data_config['interpolation'],
        crop_pct=data_config.get('crop_pct', 0.875)
    )
    
    # Create dataset with model-specific preprocessing
    dataset = datasets.ImageFolder(dataset_root, transform=transform)
    
    # Create deterministic dataloader with seed
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=lambda worker_id: worker_init_fn(worker_id, seed)
    )
    
    # Initialize storage
    all_image_results = {}
    
    # Calculate PE norm once (for patch tokens only)
    with torch.no_grad():
        pe_norm = compute_l2_norm(extractor.model.pos_embed[:, 1:, :].detach())
    
    # Get list of layer names
    layer_names = ['z0', 'z0_plus_pe'] + [f'block_{i}' for i in range(extractor.num_blocks)]
    
    # Process all images
    with torch.no_grad():
        for batch_idx, (images, _) in enumerate(tqdm(dataloader, desc=f"Processing {model_name}")):
            batch_size_actual = images.shape[0]
            features_dict = extractor.extract_features(images)
            
            # Process each image in the batch
            for i in range(batch_size_actual):
                # Calculate global image index and get file path
                image_idx = batch_idx * dataloader.batch_size + i
                
                # Use relative path as identifier to ensure uniqueness
                filepath, _ = dataloader.dataset.samples[image_idx]
                image_identifier = str(Path(filepath).relative_to(Path(dataset_root)))
                
                # Initialize results for this image
                image_results = {}
                
                # Process each layer
                for layer_name in layer_names:
                    if layer_name in features_dict:
                        # Extract tokens for current image
                        if layer_name == 'z0':
                            # z0 is shape [batch, num_patches, hidden_dim] without CLS
                            token_tensor = features_dict[layer_name][i]
                            has_cls_token = False
                        else:
                            # All other layers have shape [batch, num_tokens, hidden_dim] with CLS
                            token_tensor = features_dict[layer_name][i]
                            has_cls_token = True
                        
                        # Compute similarities
                        raw_sim, centered_sim = compute_similarity_metrics(token_tensor, has_cls_token)
                        image_results[layer_name] = {
                            'raw_sim': raw_sim,
                            'centered_sim': centered_sim
                        }
                        
                        # For z0, also compute L2 norm
                        if layer_name == 'z0':
                            image_results['z0_norm'] = compute_l2_norm(token_tensor)
                
                # Store results for this image
                all_image_results[image_identifier] = image_results
            
            # Release batch tensors to prevent VRAM creep
            del features_dict
            extractor.features.clear()
            
            # Periodic cache clearing
            if (batch_idx + 1) % 20 == 0:
                torch.cuda.empty_cache()
    
    # Cleanup
    extractor.cleanup()
    
    # Prepare final output structure
    output = {
        'metadata': {
            'model_name': model_name,
            'num_blocks': extractor.num_blocks,
            'hidden_dim': extractor.hidden_dim,
            'seed': seed,
            'preprocessing': {
                'input_size': data_config['input_size'],
                'mean': data_config['mean'],
                'std': data_config['std'],
                'interpolation': data_config['interpolation'],
                'crop_pct': data_config.get('crop_pct', 0.875)
            },
            'precision_settings': {
                'cuda_matmul_allow_tf32': False,
                'cudnn_allow_tf32': False,
                'cudnn_deterministic': True,
                'cudnn_benchmark': False
            },
            'timm_version': timm.__version__,
            'torch_version': torch.__version__,
            'date': datetime.now().isoformat(),
            'sample_size': len(all_image_results)
        },
        'results': all_image_results,
        'pe_dominance_ratio_components': {
            'pe_norm': pe_norm
        }
    }
    
    return output


def main():
    parser = argparse.ArgumentParser(description='Generate ViT metrics for ImageNet validation set')
    parser.add_argument('--data_path', type=str, required=True,
                        help='Path to ImageNet validation folder')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='Batch size for processing')
    parser.add_argument('--num_workers', type=int, default=8,
                        help='Number of data loading workers')
    parser.add_argument('--device', type=str, default='cuda:0',
                        help='CUDA device to use')
    args = parser.parse_args()
    
    # Centralized seed configuration
    SEED = 42
    
    # Set deterministic behavior
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # Set matmul precision for bit-level reproducibility
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    
    # Models to analyze
    model_names = [
        'vit_small_patch16_224',
        'vit_base_patch16_224',
        'vit_large_patch16_224'
    ]
    
    # Process each model
    for model_name in model_names:
        print(f"\nProcessing {model_name}")
        results = analyze_model(
            model_name=model_name,
            dataset_root=args.data_path,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            seed=SEED,
            device=args.device
        )
        
        # Save results to JSON with indentation
        output_filename = f"{model_name}_metrics.json"
        with open(output_filename, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"Saved results to {output_filename}")


if __name__ == '__main__':
    main()