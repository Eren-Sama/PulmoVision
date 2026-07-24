import argparse
import logging
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from funcyou.utils import DotDict
from PIL import Image
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score)
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import ImageFolder
from tqdm import tqdm

from model import MLP, VisionTransformer
from peft_utils import prepare_model_with_lora_if_enabled
from utils import set_seed

# Configure logger
logging.basicConfig(filename='prediction.log', level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger()

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


class ImagePathDataset(Dataset):
    def __init__(self, directory_path, transform):
        self.directory_path = Path(directory_path)
        self.transform = transform
        self.image_paths = sorted(
            path
            for path in self.directory_path.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not self.image_paths:
            raise ValueError(f"No supported images found in {self.directory_path}")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        image_path = self.image_paths[index]
        image = Image.open(image_path).convert("RGB")
        return self.transform(image), str(image_path)


def load_and_preprocess_image(image_path, transform):
    image = Image.open(image_path).convert("RGB")
    image = transform(image)
    return image


def activate_mlp_dropout(model):
    model.eval()
    for module in model.modules():
        if isinstance(module, MLP):
            for child in module.modules():
                if isinstance(child, nn.Dropout):
                    child.train()

def predict_directory(directory_path, model, transform, batch_size=8, device='cpu'):
    model.eval()

    dataset = ImagePathDataset(directory_path, transform=transform)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2)

    predictions = []
    image_paths = []

    with torch.no_grad():
        for images, paths in tqdm(dataloader, desc="Predicting"):
            images = images.to(device)
            outputs,_ = model(images)
            predicted = torch.round(outputs.view(-1))
            
            predictions.extend(predicted.cpu().numpy())
            image_paths.extend(paths)

    print('image paths: ', len(image_paths))
    print('pred shap: ', len(predictions))
    return pd.DataFrame(
        {
            "Image_Path": image_paths,
            "Predicted_Class": predictions,
        }
    )


def predict_directory_with_uncertainty(
    directory_path,
    model,
    transform,
    batch_size=8,
    device='cpu',
    mc_samples=30,
):
    dataset = ImagePathDataset(directory_path, transform=transform)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2)

    image_paths = []
    mc_samples = max(1, int(mc_samples))
    mc_probabilities = []

    model.to(device)
    model.eval()
    activate_mlp_dropout(model)

    with torch.no_grad():
        for _ in tqdm(range(mc_samples), desc="MC passes"):
            batch_probs = []
            for images, paths in dataloader:
                images = images.to(device)
                outputs, _ = model(images)
                batch_probs.append(outputs.detach().float().view(-1).cpu())
                if len(image_paths) < len(dataset):
                    image_paths.extend(paths)
            mc_probabilities.append(torch.cat(batch_probs, dim=0))

    probabilities = torch.stack(mc_probabilities, dim=0)
    mean_probability = probabilities.mean(dim=0)
    variance = probabilities.var(dim=0, unbiased=False)
    std = variance.sqrt()
    confidence = torch.abs(mean_probability - 0.5) * 2.0
    predictions = torch.round(mean_probability)

    model.eval()

    return pd.DataFrame(
        {
            "Image_Path": image_paths,
            "Predicted_Class": predictions.numpy().astype(int),
            "Mean_Probability": mean_probability.numpy(),
            "Uncertainty_Variance": variance.numpy(),
            "Uncertainty_Std": std.numpy(),
            "Confidence": confidence.numpy(),
        }
    )

def test_directory(directory_path, model, transform, batch_size=8, device='cpu'):
    model.eval()
    directory_path = Path(directory_path)

    dataset = ImageFolder(directory_path, transform=transform)
    dataloader = DataLoader(dataset, batch_size=batch_size, num_workers=2)

    y_true = []
    y_pred = []

    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Predicting"):
            images = images.to(device)
            labels = labels.to(device)

            outputs,_ = model(images)
            predicted = torch.round(outputs.view(-1))
            
            y_true.extend(labels.view(-1).cpu().numpy())
            y_pred.extend(predicted.cpu().numpy())

    return pd.DataFrame(
        {
            "Image_Path": [path for path, _ in dataset.imgs],
            "True_Class": y_true,
            "Predicted_Class": y_pred,
        }
    )

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Pneumonia Detection using Vision Transformer')
    parser.add_argument('image_directory', type=str, help='Path to the directory containing test folder that contains images')
    parser.add_argument('--test', action='store_true', default=False, help='flags to test a folder')
    parser.add_argument('--mc-dropout', action='store_true', default=False, help='Enable Monte Carlo dropout uncertainty estimation for directory prediction mode')
    parser.add_argument('--mc-samples', type=int, default=None, help='Number of stochastic forward passes when --mc-dropout is enabled')

    args = parser.parse_args()

    config = DotDict.from_toml('config.toml')
    set_seed(config.seed)

    config.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = VisionTransformer(config)
    
    model = prepare_model_with_lora_if_enabled(
        model,
        config,
        config.model_path,
        config.device,
        print_trainable=False,
    )
    
    # Test-time transforms must be deterministic for stable medical inference.
    transform = transforms.Compose([
        transforms.Resize((config.image_size, config.image_size)),
        transforms.ToTensor(), 
    ])
    
    image_directory = Path(args.image_directory) 
    test = args.test
    
    logger.info(f'Testing directory: {image_directory}')
    
    if test:
        result_df = test_directory(image_directory, model, transform, batch_size=8, device=config.device)
        
        # Calculate evaluation metrics
        y_true = result_df["True_Class"].values
        y_pred = result_df["Predicted_Class"].values
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred)
        recall = recall_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred)
        
        # Log the metrics
        logger.info(f'Accuracy: {accuracy}')
        logger.info(f'Precision: {precision}')
        logger.info(f'Recall: {recall}')
        logger.info(f'F1 Score: {f1}')
        
        # Print metrics in the terminal
        print(f'Accuracy: {accuracy}')
        print(f'Precision: {precision}')
        print(f'Recall: {recall}')
        print(f'F1 Score: {f1}')
    else:
        if args.mc_dropout:
            default_samples = int(getattr(config, 'mc_dropout_samples', 30))
            mc_samples = args.mc_samples if args.mc_samples is not None else default_samples
            result_df = predict_directory_with_uncertainty(
                image_directory,
                model,
                transform,
                batch_size=8,
                device=config.device,
                mc_samples=mc_samples,
            )
        else:
            result_df = predict_directory(image_directory, model, transform)
    
    # Log the number of images
    num_images = len(result_df)
    logger.info(f'Number of images: {num_images}')
    
    ttime = datetime.now().strftime("%d/%m/%Y %H:%M:%S")
    ttime = str(ttime).replace('/','-')
    filename = f'output-{ttime}.csv'
    print(result_df)  # Display the first few rows of the DataFrame
    result_df.to_csv(filename)
    print(f'Output saved in {filename}!')
    logger.info(f'Output saved in {filename}!')
    logger.info('-'*40)
