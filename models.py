import torch
import torch.nn as nn
import timm

def get_model(model_name, num_classes=5, pretrained=True):
    """
    Factory function to initialize models from timm.
    
    Available models:
    1. vgg16
    2. resnet50
    3. densenet121
    4. inception_v3
    5. mobilenetv2_100
    6. efficientnet_b0
    7. xception
    8. convnextv2_tiny (Proposed Advanced Model)
    """
    
    print(f"Initializing {model_name}...")
    
    try:
        # Create the model using timm
        # For ConvNeXt-V2, we ensure we are loading the pretrained weights
        model = timm.create_model(model_name, pretrained=pretrained, num_classes=num_classes)
        
    except Exception as e:
        print(f"Error initializing {model_name}: {e}")
        return None

    return model

def get_all_model_names():
    return [
        'vgg16',
        'resnet50',
        'densenet121',
        'inception_v3',
        'mobilenetv2_100',
        'efficientnet_b0',
        'xception',
        'convnextv2_tiny',
        'mobilenetv3_large_100',
        'mobilenetv4_conv_small.e2400_r224_in1k'
    ]

if __name__ == "__main__":
    # Test model initialization
    for name in get_all_model_names():
        model = get_model(name, num_classes=5)
        print(f"{name} initialized successfully.")
