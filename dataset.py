import os
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split, Subset, WeightedRandomSampler

class TransformedSubset(torch.utils.data.Dataset):
    """
    Wrapper to apply specific transforms to a Subset of a dataset.
    This allows us to use different transforms for train and val splits
    while loading the underlying data only once.
    """
    def __init__(self, subset, transform=None):
        self.subset = subset
        self.transform = transform
        
    def __getitem__(self, index):
        x, y = self.subset[index]
        if self.transform:
            x = self.transform(x)
        return x, y
    
    def __len__(self):
        return len(self.subset)

def get_transforms(input_size=224):
    """
    Define training and validation transforms.
    """
    # Training: Augmentation to prevent overfitting
    train_transforms = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.RandAugment(num_ops=2, magnitude=9), # Stronger augmentation
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                             std=[0.229, 0.224, 0.225])
    ])

    # Validation: No augmentation, just normalization
    val_transforms = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                             std=[0.229, 0.224, 0.225])
    ])
    
    return train_transforms, val_transforms

def get_dataloaders(data_dir, batch_size=32, input_size=224, val_split=0.2, subset_fraction=1.0):
    """
    Create DataLoaders for training and validation.
    subset_fraction: Float (0.0 to 1.0). If < 1.0, use only that fraction of the data.
    """
    print(f"Scanning data directory: {data_dir}")
    
    # 1. Load the dataset ONCE
    full_dataset = datasets.ImageFolder(root=data_dir)
    class_names = full_dataset.classes
    print(f"Found {len(full_dataset)} images belonging to {len(class_names)} classes: {class_names}")
    
    # 1.5 Subsample if requested
    if subset_fraction < 1.0:
        total_size = len(full_dataset)
        subset_size = int(total_size * subset_fraction)
        print(f"Subsampling: Using {subset_size} images ({subset_fraction*100}%) out of {total_size}")
        # Randomly select indices
        indices = torch.randperm(total_size)[:subset_size].tolist()
        # We need to create a Subset, but we still need to split it later.
        # It's easier to just split the indices we picked.
        # But wait, we need to maintain class balance ideally, but random is okay for speed.
        
        # Let's just use random_split on the full_dataset to get our working set
        # But random_split returns a Subset.
        full_dataset, _ = random_split(full_dataset, [subset_size, total_size - subset_size],
                                       generator=torch.Generator().manual_seed(42))
    
    # 2. Split the dataset indices (Train/Val)
    val_size = int(len(full_dataset) * val_split)
    train_size = len(full_dataset) - val_size
    
    # Use a fixed generator for reproducibility
    train_subset, val_subset = random_split(
        full_dataset, 
        [train_size, val_size], 
        generator=torch.Generator().manual_seed(42)
    )
    
    # 3. Get transforms
    train_transform, val_transform = get_transforms(input_size)
    
    # 4. Wrap subsets with their respective transforms
    train_dataset = TransformedSubset(train_subset, transform=train_transform)
    val_dataset = TransformedSubset(val_subset, transform=val_transform)

    # 5. Calculate weights for the training set (to handle imbalance)
    print("Calculating weights for balanced sampling...")
    
    def get_targets_recursive(dataset):
        if hasattr(dataset, 'targets'):
            return dataset.targets
        if isinstance(dataset, Subset):
            parent_targets = get_targets_recursive(dataset.dataset)
            return [parent_targets[i] for i in dataset.indices]
        return None

    # train_subset is the dataset we are sampling from
    train_targets = get_targets_recursive(train_subset)
    
    class_counts = {}
    for t in train_targets:
        class_counts[t] = class_counts.get(t, 0) + 1
        
    weight_per_class = {cls: 1.0 / count for cls, count in class_counts.items()}
    samples_weights = [weight_per_class[t] for t in train_targets]
    samples_weights = torch.DoubleTensor(samples_weights)
    
    sampler = WeightedRandomSampler(samples_weights, len(samples_weights))

    # 6. Create DataLoaders
    # Pin memory only if CUDA is available to avoid warnings on CPU
    use_pin_memory = torch.cuda.is_available()
    
    # Note: shuffle=True is mutually exclusive with sampler
    train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler, num_workers=0, pin_memory=use_pin_memory)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=use_pin_memory)
    
    return train_loader, val_loader, class_names
