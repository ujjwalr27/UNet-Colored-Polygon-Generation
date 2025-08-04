import os
import json
import random
import numpy as np
from PIL import Image
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import wandb

DATA_DIR = '/kaggle/input/dataset/dataset/training'
VAL_DIR = '/kaggle/input/dataset/dataset/validation'
BATCH_SIZE = 8
EPOCHS = 50
LR = 1e-3
IMG_SIZE = 64
COLOR_LIST = [
    'red', 'green', 'blue', 'yellow', 'orange', 'purple', 'magenta', 'cyan'
]
COLOR2IDX = {c: i for i, c in enumerate(COLOR_LIST)}

# Define PURE RGB values for each color (0-1 range)
PURE_COLOR_RGB = {
    'red': [1.0, 0.0, 0.0],
    'green': [0.0, 1.0, 0.0],
    'blue': [0.0, 0.0, 1.0],
    'yellow': [1.0, 1.0, 0.0],
    'orange': [1.0, 0.5, 0.0],
    'purple': [0.5, 0.0, 1.0],
    'magenta': [1.0, 0.0, 1.0],
    'cyan': [0.0, 1.0, 1.0]
}
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

WANDB_CONFIG = {
    'project': 'ayna-assignment',
    'entity': None,  # Set to your wandb username/team if needed
    'name': None,    # Will be auto-generated if None
    'tags': ['unet', 'mask-aware', 'color-prediction'],
    'notes': 'Simple mask-aware UNet for colored polygon generation',
}

class SimpleMaskDataset(Dataset):
    def __init__(self, data_json, input_dir, color2idx, img_size=64):
        with open(data_json, 'r') as f:
            self.data = json.load(f)
        self.input_dir = input_dir
        self.color2idx = color2idx
        self.img_size = img_size
        
        # Input transform (grayscale)
        self.input_transform = T.Compose([
            T.Resize((img_size, img_size)),
            T.ToTensor(),
        ])

    def __len__(self):
        return len(self.data)

    def create_target_with_mask(self, input_tensor, color_rgb):
       
        
        input_np = input_tensor.squeeze(0).numpy() 
        threshold = 0.5  
        polygon_mask = input_np > threshold
        
        target_img = np.ones((3, self.img_size, self.img_size))  
        
        for c in range(3):
            target_img[c][polygon_mask] = color_rgb[c]
        
        return torch.tensor(target_img, dtype=torch.float32), torch.tensor(polygon_mask, dtype=torch.float32)

    def __getitem__(self, idx):
        item = self.data[idx]
        input_img = Image.open(os.path.join(self.input_dir, item['input_polygon'])).convert('L')
        color_name = item['colour']
        color_idx = self.color2idx[color_name]
        
        input_img_tensor = self.input_transform(input_img)  # (1, H, W)
        
        pure_color_rgb = PURE_COLOR_RGB[color_name]
        target_img, polygon_mask = self.create_target_with_mask(input_img_tensor, pure_color_rgb)
        
        color_onehot = torch.zeros(len(self.color2idx))
        color_onehot[color_idx] = 1.0
        
        color_rgb = torch.tensor(pure_color_rgb, dtype=torch.float32)
        
        return input_img_tensor, color_onehot, color_rgb, target_img, polygon_mask

class SimpleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.conv(x)

class SimpleMaskUNet(nn.Module):
    def __init__(self, n_colors, img_size=64):
        super().__init__()
        self.n_colors = n_colors
        self.img_size = img_size
        
        self.color_embed = nn.Linear(n_colors, 32)
        self.rgb_embed = nn.Linear(3, 32)
        
        self.inc = SimpleConv(1, 64)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), SimpleConv(64, 128))
        
        self.bottleneck = nn.Sequential(
            nn.Conv2d(128 + 64, 128, 3, padding=1),  # +64 for color
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        
        self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.conv1 = SimpleConv(128, 64)  # 64 + 64 from skip
        
        self.final_conv = nn.Sequential(
            nn.Conv2d(64, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 3, 1),
            nn.Sigmoid()
        )

    def forward(self, x, color_onehot, color_rgb):
        B, _, H, W = x.shape
        
        color_embed = torch.relu(self.color_embed(color_onehot))  
        rgb_embed = torch.relu(self.rgb_embed(color_rgb))  
        combined_color = torch.cat([color_embed, rgb_embed], dim=1)  
        
        x1 = self.inc(x)  
        x2 = self.down1(x1)  
        
        color_spatial = combined_color.view(B, 64, 1, 1).expand(-1, -1, x2.shape[2], x2.shape[3])
        x2_with_color = torch.cat([x2, color_spatial], dim=1)  
        x2 = self.bottleneck(x2_with_color)  
        
        x = self.up1(x2)  
        x = torch.cat([x, x1], dim=1)  
        x = self.conv1(x)  
        
        # Final prediction
        output = self.final_conv(x)  
        
     
        input_mask = x.mean(dim=1, keepdim=True)  
        input_mask = torch.sigmoid(input_mask * 10)  
        
        white_background = torch.ones_like(output)
        
        final_output = white_background * (1 - input_mask) + output * input_mask
        
        return final_output

class SimpleMaskLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()
        
    def forward(self, pred_img, target_img, input_img, color_rgb):
        img_loss = self.mse(pred_img, target_img)
        
        B, _, H, W = input_img.shape
        
        mask_loss = 0
        for b in range(B):
            input_mask = input_img[b, 0] > 0.5  # (H, W)
            
            if input_mask.sum() > 0:
                background_mask = ~input_mask
                if background_mask.sum() > 0:
                    bg_pixels = pred_img[b][:, background_mask]  # (3, N)
                    white_target = torch.ones_like(bg_pixels)
                    mask_loss += self.mse(bg_pixels, white_target)
                
                poly_pixels = pred_img[b][:, input_mask]  # (3, N)
                color_target = color_rgb[b].unsqueeze(1).expand(-1, poly_pixels.shape[1])
                mask_loss += self.mse(poly_pixels, color_target)
        
        mask_loss /= B
        
        total_loss = img_loss + 2.0 * mask_loss
        return total_loss, img_loss, mask_loss

def log_sample_images(model, val_loader, device, epoch, num_samples=8):
   
    model.eval()
    sample_images = []
    
    with torch.no_grad():
        for i, (img, color_onehot, color_rgb, target, mask) in enumerate(val_loader):
            if i >= num_samples:
                break
                
            img, color_onehot, color_rgb, target = img.to(device), color_onehot.to(device), color_rgb.to(device), target.to(device)
            pred_img = model(img, color_onehot, color_rgb)
            
            for j in range(min(img.size(0), num_samples - len(sample_images))):
                input_np = img[j].cpu().numpy().transpose(1, 2, 0)  # (H, W, 1)
                target_np = target[j].cpu().numpy().transpose(1, 2, 0)  # (H, W, 3)
                pred_np = pred_img[j].cpu().numpy().transpose(1, 2, 0)  # (H, W, 3)
                
                input_rgb = np.repeat(input_np, 3, axis=2)
                
                sample_images.append(wandb.Image(
                    np.concatenate([input_rgb, target_np, pred_np], axis=1),
                    caption=f"Epoch {epoch} | Input | Target | Prediction"
                ))
                
                if len(sample_images) >= num_samples:
                    break
    
    wandb.log({"sample_predictions": sample_images}, step=epoch)

def train_simple_mask():
    print("Training simple mask-aware UNet with Weights & Biases...")
    
    config = {
        'batch_size': BATCH_SIZE,
        'epochs': EPOCHS,
        'learning_rate': LR,
        'img_size': IMG_SIZE,
        'n_colors': len(COLOR2IDX),
        'device': str(DEVICE),
        'architecture': 'SimpleMaskUNet',
        'optimizer': 'Adam',
        'loss_function': 'SimpleMaskLoss',
        'data_dir': DATA_DIR,
        'val_dir': VAL_DIR,
        'color_list': COLOR_LIST,
    }
    
    wandb.init(
        project=WANDB_CONFIG['project'],
        entity=WANDB_CONFIG['entity'],
        name=WANDB_CONFIG['name'],
        tags=WANDB_CONFIG['tags'],
        notes=WANDB_CONFIG['notes'],
        config=config
    )
    
    train_ds = SimpleMaskDataset(
        os.path.join(DATA_DIR, 'data.json'),
        os.path.join(DATA_DIR, 'inputs'),
        COLOR2IDX, IMG_SIZE
    )
    val_ds = SimpleMaskDataset(
        os.path.join(VAL_DIR, 'data.json'),
        os.path.join(VAL_DIR, 'inputs'),
        COLOR2IDX, IMG_SIZE
    )
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    
    # Log dataset info
    wandb.log({
        "dataset/train_size": len(train_ds),
        "dataset/val_size": len(val_ds),
        "dataset/train_batches": len(train_loader),
        "dataset/val_batches": len(val_loader),
    })
    
    model = SimpleMaskUNet(n_colors=len(COLOR2IDX), img_size=IMG_SIZE).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = SimpleMaskLoss()
    
    # Watch model gradients and parameters
    wandb.watch(model, log="all", log_freq=100)
    
    best_val_loss = float('inf')
    
    print(f"Training on device: {DEVICE}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Log model info
    wandb.log({
        "model/total_parameters": sum(p.numel() for p in model.parameters()),
        "model/trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
    })
    
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0
        train_img_loss = 0
        train_mask_loss = 0
        
        train_pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{EPOCHS} - Train')
        for batch_idx, (img, color_onehot, color_rgb, target, mask) in enumerate(train_pbar):
            img, color_onehot, color_rgb, target = img.to(DEVICE), color_onehot.to(DEVICE), color_rgb.to(DEVICE), target.to(DEVICE)
            
            optimizer.zero_grad()
            pred_img = model(img, color_onehot, color_rgb)
            
            total_loss, img_loss, mask_loss = criterion(pred_img, target, img, color_rgb)
            
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            batch_size = img.size(0)
            train_loss += total_loss.item() * batch_size
            train_img_loss += img_loss.item() * batch_size
            train_mask_loss += mask_loss.item() * batch_size
            
            train_pbar.set_postfix({
                'loss': f'{total_loss.item():.4f}',
                'img': f'{img_loss.item():.4f}',
                'mask': f'{mask_loss.item():.4f}'
            })
            
            if batch_idx % 10 == 0:
                wandb.log({
                    "batch/train_loss": total_loss.item(),
                    "batch/train_img_loss": img_loss.item(),
                    "batch/train_mask_loss": mask_loss.item(),
                    "batch/learning_rate": optimizer.param_groups[0]['lr'],
                    "epoch": epoch,
                    "batch": batch_idx + epoch * len(train_loader)
                })
        
        train_loss /= len(train_loader.dataset)
        train_img_loss /= len(train_loader.dataset)
        train_mask_loss /= len(train_loader.dataset)
        
        model.eval()
        val_loss = 0
        val_img_loss = 0
        val_mask_loss = 0
        
        val_pbar = tqdm(val_loader, desc=f'Epoch {epoch+1}/{EPOCHS} - Val')
        with torch.no_grad():
            for img, color_onehot, color_rgb, target, mask in val_pbar:
                img, color_onehot, color_rgb, target = img.to(DEVICE), color_onehot.to(DEVICE), color_rgb.to(DEVICE), target.to(DEVICE)
                pred_img = model(img, color_onehot, color_rgb)
                
                total_loss, img_loss, mask_loss = criterion(pred_img, target, img, color_rgb)
                
                batch_size = img.size(0)
                val_loss += total_loss.item() * batch_size
                val_img_loss += img_loss.item() * batch_size
                val_mask_loss += mask_loss.item() * batch_size
                
                # Update progress bar
                val_pbar.set_postfix({
                    'loss': f'{total_loss.item():.4f}',
                    'img': f'{img_loss.item():.4f}',
                    'mask': f'{mask_loss.item():.4f}'
                })
        
        val_loss /= len(val_loader.dataset)
        val_img_loss /= len(val_loader.dataset)
        val_mask_loss /= len(val_loader.dataset)
        
        epoch_metrics = {
            "epoch/train_loss": train_loss,
            "epoch/train_img_loss": train_img_loss,
            "epoch/train_mask_loss": train_mask_loss,
            "epoch/val_loss": val_loss,
            "epoch/val_img_loss": val_img_loss,
            "epoch/val_mask_loss": val_mask_loss,
            "epoch": epoch
        }
        wandb.log(epoch_metrics)
        
        print(f'Epoch {epoch+1}: Train Loss={train_loss:.4f} (Img={train_img_loss:.4f}, Mask={train_mask_loss:.4f})')
        print(f'           Val Loss={val_loss:.4f} (Img={val_img_loss:.4f}, Mask={val_mask_loss:.4f})')
        
        if (epoch + 1) % 5 == 0:
            log_sample_images(model, val_loader, DEVICE, epoch + 1)
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model_path = 'simple_mask_unet.pth'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'color2idx': COLOR2IDX,
                'color_rgb': PURE_COLOR_RGB
            }, model_path)
            
            # Save model to wandb
            wandb.save(model_path)
            
            # Log best model metrics
            wandb.log({
                "best/epoch": epoch,
                "best/val_loss": val_loss,
                "best/val_img_loss": val_img_loss,
                "best/val_mask_loss": val_mask_loss,
            })
            
            print(f'New best model saved with val_loss: {val_loss:.4f}')
    
    log_sample_images(model, val_loader, DEVICE, EPOCHS, num_samples=16)
    
    print('Simple mask training complete. Best val loss:', best_val_loss)
    
    wandb.finish()

if __name__ == '__main__':
    train_simple_mask()