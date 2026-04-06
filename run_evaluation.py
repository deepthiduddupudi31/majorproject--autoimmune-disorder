import torch
import os
from src.dataset import get_dataloaders
from src.models import get_model
from src.evaluate import evaluate_model

def main():
    data_dir = 'd:/majorproject/data'
    model_name = 'mobilenetv4_conv_small.e2400_r224_in1k'
    weights_path = 'mobilenetv4_conv_small.e2400_r224_in1k_best.pth'
    batch_size = 128
    input_size = 160
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    if not os.path.exists(weights_path):
        print(f"Error: Weights file '{weights_path}' not found.")
        return

    # Load Data
    print("Loading data...")
    # We only need val_loader, but get_dataloaders returns both
    _, val_loader, class_names = get_dataloaders(data_dir, batch_size=batch_size, input_size=input_size)
    print(f"Classes: {class_names}")
    
    # Initialize Model
    print(f"Initializing {model_name}...")
    model = get_model(model_name, num_classes=len(class_names), pretrained=False) # Pretrained doesn't matter as we overwrite, but False is faster
    
    # Load Weights
    print(f"Loading weights from {weights_path}...")
    state_dict = torch.load(weights_path, map_location=device)
    model.load_state_dict(state_dict)
    
    # Evaluate
    print("Starting evaluation...")
    # Evaluate
    print("Starting evaluation...")
    evaluate_model(model, val_loader, device, class_names, model_name)
    
    # Generate Grad-CAM
    from src.evaluate import generate_gradcam
    generate_gradcam(model, val_loader, device, class_names, model_name)

if __name__ == "__main__":
    main()
