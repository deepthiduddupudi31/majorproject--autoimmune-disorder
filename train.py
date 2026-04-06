import torch
import os
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
import time
import copy
from tqdm import tqdm
from torch.amp import GradScaler, autocast

def train_model(model, train_loader, val_loader, device, num_epochs=10, fine_tune_epochs=5, checkpoint_path='checkpoint.pth', resume=False):
    """
    Train the model using Transfer Learning followed by Fine-Tuning.
    Adapts to CPU (FP32) or GPU (AMP).
    """
    model = model.to(device)
    
    # Check if we are using CUDA for AMP
    use_amp = (device.type == 'cuda')
    scaler = GradScaler('cuda', enabled=use_amp)
    
    print(f"Training on {device}. AMP enabled: {use_amp}")
    
    # Phase 1: Freeze backbone, train only the head
    print("\nPhase 1: Training Classification Head (Backbone Frozen)")
    
    # Freeze ALL parameters first
    for param in model.parameters():
        param.requires_grad = False
        
    # Unfreeze the head (classifier)
    head_keywords = ['head', 'fc', 'classifier']
    for name, param in model.named_parameters():
        if any(k in name for k in head_keywords):
            param.requires_grad = True
            
    # Verify that we have trainable parameters
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        print("Warning: No trainable parameters found! Unfreezing the last layer manually.")
        for param in list(model.parameters())[-2:]:
            param.requires_grad = True
            
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3)
    
    best_model_wts = copy.deepcopy(model.state_dict())
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0
    start_epoch = 0
    phase1_done = False
    
    if resume and os.path.exists(checkpoint_path):
        print(f"Resuming from checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        best_acc = checkpoint['best_acc']
        start_epoch = checkpoint['epoch'] + 1
        phase1_done = checkpoint.get('phase1_done', False)
        best_model_wts = checkpoint.get('best_model_wts', best_model_wts)
        print(f"Resumed at epoch {start_epoch}, Best Acc: {best_acc:.4f}")
    
    # Training Loop Phase 1
    if not phase1_done:
        for epoch in range(start_epoch, num_epochs):
            print(f'Epoch {epoch+1}/{num_epochs}')
            print('-' * 10)
        
        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()
                dataloader = train_loader
            else:
                model.eval()
                dataloader = val_loader
                
            running_loss = 0.0
            running_corrects = 0
            
            # Iterate over data
            for inputs, labels in tqdm(dataloader, desc=phase, leave=False):
                inputs = inputs.to(device)
                labels = labels.to(device)
                
                optimizer.zero_grad()
                
                with torch.set_grad_enabled(phase == 'train'):
                    # Conditional AMP
                    if use_amp:
                        with autocast('cuda'):
                            outputs = model(inputs)
                            _, preds = torch.max(outputs, 1)
                            loss = criterion(outputs, labels)
                    else:
                        outputs = model(inputs)
                        _, preds = torch.max(outputs, 1)
                        loss = criterion(outputs, labels)
                    
                    if phase == 'train':
                        if use_amp:
                            scaler.scale(loss).backward()
                            scaler.step(optimizer)
                            scaler.update()
                        else:
                            loss.backward()
                            optimizer.step()
                        
                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)
                
            epoch_loss = running_loss / len(dataloader.dataset)
            epoch_acc = running_corrects.double() / len(dataloader.dataset)
            
            print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')
            
            if phase == 'val' and epoch_acc > best_acc:
                best_acc = epoch_acc
                best_model_wts = copy.deepcopy(model.state_dict())
        
        # Save Checkpoint
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_acc': best_acc,
            'phase1_done': False,
            'best_model_wts': best_model_wts
        }, checkpoint_path)
                
    print(f'Best val Acc (Phase 1): {best_acc:.4f}')
    phase1_done = True
    
    # Phase 2: Fine-Tuning
    if fine_tune_epochs > 0:
        print("\nPhase 2: Fine-Tuning (Unfreeze Backbone)")
        model.load_state_dict(best_model_wts)
        
        # Unfreeze ALL layers
        for param in model.parameters():
            param.requires_grad = True
            
        # Lower learning rate for fine-tuning
        optimizer = optim.Adam(model.parameters(), lr=1e-5)
        scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=fine_tune_epochs)
        
        for epoch in range(fine_tune_epochs):
            print(f'Fine-Tune Epoch {epoch+1}/{fine_tune_epochs}')
            print('-' * 10)
            
            for phase in ['train', 'val']:
                if phase == 'train':
                    model.train()
                    dataloader = train_loader
                else:
                    model.eval()
                    dataloader = val_loader
                    
                running_loss = 0.0
                running_corrects = 0
                
                for inputs, labels in tqdm(dataloader, desc=phase, leave=False):
                    inputs = inputs.to(device)
                    labels = labels.to(device)
                    
                    optimizer.zero_grad()
                    
                    with torch.set_grad_enabled(phase == 'train'):
                        if use_amp:
                            with autocast('cuda'):
                                outputs = model(inputs)
                                _, preds = torch.max(outputs, 1)
                                loss = criterion(outputs, labels)
                        else:
                            outputs = model(inputs)
                            _, preds = torch.max(outputs, 1)
                            loss = criterion(outputs, labels)
                        
                        if phase == 'train':
                            if use_amp:
                                scaler.scale(loss).backward()
                                scaler.step(optimizer)
                                scaler.update()
                            else:
                                loss.backward()
                                optimizer.step()
                            
                    running_loss += loss.item() * inputs.size(0)
                    running_corrects += torch.sum(preds == labels.data)
                    
                epoch_loss = running_loss / len(dataloader.dataset)
                epoch_acc = running_corrects.double() / len(dataloader.dataset)
                
                print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')
                
                if phase == 'train':
                    scheduler.step()
                
                if phase == 'val' and epoch_acc > best_acc:
                    best_acc = epoch_acc
                    best_model_wts = copy.deepcopy(model.state_dict())
            
            # Save Checkpoint (Fine-tuning)
            torch.save({
                'epoch': epoch, # Note: this resets epoch count for phase 2, might want global epoch
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_acc': best_acc,
                'phase1_done': True,
                'best_model_wts': best_model_wts
            }, checkpoint_path)
                    
    print(f'Best val Acc (Overall): {best_acc:.4f}')
    model.load_state_dict(best_model_wts)
    return model, best_acc
