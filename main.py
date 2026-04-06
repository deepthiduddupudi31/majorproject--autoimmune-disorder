import os
import torch
import argparse
from src.dataset import get_dataloaders
from src.models import get_model, get_all_model_names
from src.train import train_model
from src.evaluate import evaluate_model

def main():
    parser = argparse.ArgumentParser(description='Autoimmune Skin Disease Detection')
    parser.add_argument('--data_dir', type=str, default='data', help='Path to dataset')
    parser.add_argument('--epochs', type=int, default=5, help='Number of transfer learning epochs')
    parser.add_argument('--finetune_epochs', type=int, default=3, help='Number of fine-tuning epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--model', type=str, default='mobilenetv4_conv_small.e2400_r224_in1k', help='Model to train')
    parser.add_argument('--subset', type=float, default=1.0, help='Fraction of dataset to use (0.0 to 1.0)')
    parser.add_argument('--input_size', type=int, default=224, help='Input image size')
    parser.add_argument('--resume', action='store_true', help='Resume from checkpoint')
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    if not os.path.exists(args.data_dir):
        print(f"Error: Data directory '{args.data_dir}' not found.")
        print("Please download the dataset from Kaggle and extract it to the 'data' folder.")
        print("Expected structure:")
        print("  data/")
        print("    PSORIASIS AND NORMAL SKIN/")
        print("    dermatomyositis-images/")
        print("    morphea/")
        print("    pityrasis-alba-images/")
        print("    vitiligo/")
        return

    # Load Data
    print("Loading data...")
    train_loader, val_loader, class_names = get_dataloaders(args.data_dir, batch_size=args.batch_size, subset_fraction=args.subset, input_size=args.input_size)
    print(f"Classes: {class_names}")
    
    models_to_train = get_all_model_names() if args.model == 'all' else [args.model]
    
    results = {}
    
    for model_name in models_to_train:
        print(f"\n{'='*20}")
        print(f"Processing Model: {model_name}")
        print(f"{'='*20}")
        
        model = get_model(model_name, num_classes=len(class_names))
        if model is None:
            continue
            
        # Train
        trained_model, best_acc = train_model(model, train_loader, val_loader, device, 
                                              num_epochs=args.epochs, 
                                              fine_tune_epochs=args.finetune_epochs,
                                              resume=args.resume)
        
        # Evaluate
        acc = evaluate_model(trained_model, val_loader, device, class_names, model_name)
        results[model_name] = acc
        
        # Save model
        torch.save(trained_model.state_dict(), f"{model_name}_best.pth")
        print(f"Saved {model_name} to {model_name}_best.pth")
        
    print("\nFinal Comparison:")
    print(f"{'Model':<20} | {'Accuracy':<10}")
    print("-" * 35)
    for name, acc in results.items():
        print(f"{name:<20} | {acc:.4f}")

if __name__ == "__main__":
    main()
