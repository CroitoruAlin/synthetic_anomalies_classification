import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score
import numpy as np
import os
import time
import argparse
import wandb
from omegaconf import OmegaConf
from data.bmad import BMADRestructured
from tqdm import tqdm
import argparse
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--subset_1', type=str, required=True)
    parser.add_argument('--subset_2', type=str, default=None)
    parser.add_argument('--preprocess', action="store_true")
    parser.add_argument("--preprocess_type", default=1)
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--epochs", default=10, type=int)
    args = parser.parse_args()
    config = OmegaConf.load(args.config)
    wandb.init(project="Medical anomaly detection", config=args)
    train_dataset = BMADRestructured(config, "train")
    
    val_dataset = BMADRestructured(config, "test")
    
    train_loader = DataLoader(train_dataset, batch_size=32, num_workers=8, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32)
    dataloaders = {"val": val_loader, "train":train_loader}
    if args.pretrained:
        weights = models.ViT_B_16_Weights.DEFAULT
        model = models.vit_b_16(weights=weights)
    else:
        model = models.vit_b_16(weights=None)

    num_ftrs = model.heads.head.in_features
    model.heads.head = nn.Linear(num_ftrs, 1)
    model = model.to(device)
    dataset_sizes = {}
    dataset_sizes['train'] = len(train_dataset)
    dataset_sizes['val'] = len(val_dataset)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-4)
    best_val_auc = 0.
    for epoch in range(args.epochs):

        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            all_labels = []
            all_preds = []
            pbar = tqdm(dataloaders[phase], desc=f'Epoch {epoch}')
            for batch_idx, batch in enumerate(pbar):
                inputs = batch['image'].to(device)
                labels = batch['label'].to(device).float().unsqueeze(1)
                if "abnormal_image_generated" in batch:
                    anomalies = batch['abnormal_image_generated'].to(device)
                    abnormal_labels = batch['abnormal_label'].to(device).float().unsqueeze(1)
                    inputs = torch.cat([inputs, anomalies], dim=0)
                    labels = torch.cat([labels, abnormal_labels], dim=0)
                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)

                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                pbar.set_postfix({
                        'loss': f'{loss.item():.4f}',
                    })
                probs = torch.sigmoid(outputs).detach().cpu().numpy()
                all_preds.extend(probs)
                all_labels.extend(labels.cpu().numpy())

            epoch_loss = running_loss / dataset_sizes[phase]
            
            try:
                epoch_auc = roc_auc_score(all_labels, all_preds)
            except ValueError:
                epoch_auc = 0.0 
            if epoch_auc>best_val_auc and phase=='val':
                torch.save(model.state_dict(), f'checkpoints/best_medical_anomaly_vit_test_{args.subset_1}_{args.preprocess_type}.pth')
                best_val_auc = epoch_auc
            print(f'{phase} Loss: {epoch_loss:.4f} AUROC: {epoch_auc:.4f}')
            wandb.log({f"{phase} Loss": epoch_loss, f"{phase} AUROC": epoch_auc})
    
    torch.save(model.state_dict(), f'checkpoints/last_medical_anomaly_vit_test_{args.subset_1}_{args.preprocess_type}.pth')

if __name__ == '__main__':
    

    main()
