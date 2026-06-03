import os
import random
from PIL import Image

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_HF_CACHE_ROOT = os.path.join(PROJECT_ROOT, ".hf_cache")
DEFAULT_HF_DATASETS_CACHE = os.path.join(DEFAULT_HF_CACHE_ROOT, "datasets")
DEFAULT_HF_HUB_CACHE = os.path.join(DEFAULT_HF_CACHE_ROOT, "hub")
DEFAULT_HF_XET_CACHE = os.path.join(DEFAULT_HF_CACHE_ROOT, "xet")
DEFAULT_HF_ASSETS_CACHE = os.path.join(DEFAULT_HF_CACHE_ROOT, "assets")

# Keep all Hugging Face download/cache traffic on the large project volume.
os.environ.setdefault("HF_HOME", DEFAULT_HF_CACHE_ROOT)
os.environ.setdefault("HF_DATASETS_CACHE", DEFAULT_HF_DATASETS_CACHE)
os.environ.setdefault("HF_HUB_CACHE", DEFAULT_HF_HUB_CACHE)
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", DEFAULT_HF_HUB_CACHE)
os.environ.setdefault("HF_XET_CACHE", DEFAULT_HF_XET_CACHE)
os.environ.setdefault("HF_ASSETS_CACHE", DEFAULT_HF_ASSETS_CACHE)

import datasets
import numpy as np
import torch
import torchvision.transforms as T
from torch.utils.data import Dataset

def _resolve_hf_datasets_cache_dir(config=None):
    cache_dir = None
    if config is not None:
        dataset_cfg = getattr(config, "dataset", None)
        if dataset_cfg is not None:
            try:
                cache_dir = dataset_cfg.get("cache_dir", None)
            except Exception:
                cache_dir = getattr(dataset_cfg, "cache_dir", None)
    cache_dir = cache_dir or os.getenv("HF_DATASETS_CACHE") or DEFAULT_HF_DATASETS_CACHE
    os.makedirs(cache_dir, exist_ok=True)
    return cache_dir


def _load_hf_dataset(dataset_name, config=None):
    cache_dir = _resolve_hf_datasets_cache_dir(config)
    download_config = datasets.DownloadConfig(cache_dir=cache_dir)
    return datasets.load_dataset(
        dataset_name,
        cache_dir=cache_dir,
        download_config=download_config,
    )

import numpy as np

class RESCColumnMaxCenterCrop:
    def __init__(self):
        # The predefined crop_size is removed to dynamically enforce a 1:1 aspect ratio.
        pass

    def __call__(self, img):
        np_img = np.array(img)
        if np_img.ndim == 2:
            intensity = np_img
        else:
            intensity = np.max(np_img, axis=2)
            
        h, w = intensity.shape[:2]

        if h == 0 or w == 0:
            return img

        # If it's already 1:1, return the original image
        if h == w:
            return img

        # The new crop size is dictated by the shortest axis to ensure a 1:1 output
        crop_size = min(h, w)
        half = crop_size // 2

        if h > w:
            # Image is taller: crop the height, keep the full width
            col_max_y = np.argmax(intensity, axis=0)
            center_y = int(np.round(np.mean(col_max_y)))
            
            top = max(0, center_y - half)
            bottom = top + crop_size
            
            # Boundary checks for height
            if bottom > h:
                bottom = h
                top = h - crop_size
                
            left = 0
            right = w
            
        else:
            # Image is wider: crop the width, keep the full height
            center_x = w // 2
            
            left = max(0, center_x - half)
            right = left + crop_size
            
            # Boundary checks for width
            if right > w:
                right = w
                left = w - crop_size
                
            top = 0
            bottom = h

        # Final safety check
        if top < 0 or left < 0:
            return img

        return img.crop((left, top, right, bottom))

class BMAD(Dataset):
    """

    """

    def __init__(self, root, split='val'):
        self.root = root
        
        self.split = split
        self.samples = []

        if split == "train":
            image_dirs = [(os.path.join(self.root, split, "good"), 0)]
        else:
            image_dirs = [
                (os.path.join(self.root, split, "good", "img"), 0),
                (os.path.join(self.root, split, "Ungood", "img"), 1),
            ]

        for image_dir, label in image_dirs:
            for image_name in os.listdir(image_dir):
                image_path = os.path.join(image_dir, image_name)
                self.samples.append((image_path, label))

        self.transform = self.get_transform(split)

    def get_transform(self, split):
        return T.Compose([
            T.Resize((224, 224)),
            T.ToTensor(),
        ])
        
    def __getitem__(self, index):
        sample = {}

        image_path, label = self.samples[index]
        img = Image.open(image_path).convert('RGB')
        sample['image'] = img
        
        if self.transform is not None:
            sample["image"] = self.transform(sample["image"])

        sample["label"] = torch.tensor(label, dtype=torch.float32)
    
        return sample

    def __len__(self):
        return len(self.samples)

def get_anomaly_dataset(anomaly_datasets, config=None):
    if "," in anomaly_datasets:
        anomaly_datasets = anomaly_datasets.split(",")
        anomaly_datasets = [_load_hf_dataset(ds, config)['train'] for ds in anomaly_datasets]
        return datasets.concatenate_datasets(anomaly_datasets)
    else:
        return _load_hf_dataset(anomaly_datasets, config)['train']
class BMADRestructured(Dataset):
    """

    """

    def __init__(self, config, split):
        self.config = config
        
        self.split = split
        if self.split == 'val':
            self.split = 'validation'
        self.dataset = _load_hf_dataset(self.config.dataset.name, self.config)[self.split]
        self.indices = []
        initial_length = len(self.dataset)
        for i, entry in enumerate(self.dataset['original_path']):
            if self.config.dataset.subset in entry:
                self.indices.append(i)
        self.dataset = self.dataset.select(self.indices)
        self.dataset = self.dataset#.select(range(1534, 1538))#.select(range(1729, 1733))#(range(1014, 1018))#(range(1256, 1260))#.select(range(1488, 1492))
        self.return_anomaly_generated = 'anomaly_detection_generated' in config.tasks and self.split == 'train' 
        self.return_anomaly_classic = 'anomaly_detection_classic' in config.tasks and self.split == 'train'
        if self.return_anomaly_generated:
            
            anomaly_datasets = config.tasks['anomaly_detection_generated'].synthetic_anomalies_ds_1
            anomaly_dataset_1 = get_anomaly_dataset(anomaly_datasets)
            if len(anomaly_dataset_1) == initial_length:
                anomaly_dataset_1 = anomaly_dataset_1.select(self.indices)

            anomaly_datasets = config.tasks['anomaly_detection_generated'].synthetic_anomalies_ds_2
            anomaly_dataset_2 = get_anomaly_dataset(anomaly_datasets)
            if len(anomaly_dataset_2) == initial_length:
                anomaly_dataset_2 = anomaly_dataset_2.select(self.indices)
            
            assert len(self.dataset) == len(anomaly_dataset_1)
            assert len(self.dataset) == len(anomaly_dataset_2)
            self.anomalies_generated = [anomaly_dataset_1, anomaly_dataset_2]
        
        if self.return_anomaly_classic:
            anomaly_datasets = config.tasks['anomaly_detection_classic'].synthetic_anomalies_ds_1
            anomaly_dataset_1 = get_anomaly_dataset(anomaly_datasets, self.config)
            indices = []
            for i, entry in enumerate(anomaly_dataset_1['subset']):
                 if self.config.dataset.subset in entry:
                    indices.append(i)
            anomaly_dataset_1 = anomaly_dataset_1.select(indices)


            anomaly_datasets = config.tasks['anomaly_detection_classic'].synthetic_anomalies_ds_2
            anomaly_dataset_2 = get_anomaly_dataset(anomaly_datasets, self.config)
            indices = []
            for i, entry in enumerate(anomaly_dataset_2['subset']):
                 if self.config.dataset.subset in entry:
                    indices.append(i)
            anomaly_dataset_2 = anomaly_dataset_2.select(indices)
            # print(len(self.dataset), len(anomaly_dataset_1))
            assert len(self.dataset) == len(anomaly_dataset_1)
            assert len(self.dataset) == len(anomaly_dataset_2)
            self.anomalies_classic = [anomaly_dataset_1, anomaly_dataset_2]

        
        self.transform = self.get_transform(self.split)

    def get_transform(self, split):
        use_resc_crop = self.config.dataset.subset == "RESC"
        data_transforms = {
        'train': T.Compose([
            RESCColumnMaxCenterCrop() if use_resc_crop else T.Lambda(lambda x: x),
            T.Resize((self.config.model.img_size, self.config.model.img_size)),
            T.ToTensor(),
        ]),
        'validation': T.Compose([
            RESCColumnMaxCenterCrop() if use_resc_crop else T.Lambda(lambda x: x),
            T.Resize((self.config.model.img_size, self.config.model.img_size)),
            T.ToTensor(),
        ]),
        'test': T.Compose([
            RESCColumnMaxCenterCrop() if use_resc_crop else T.Lambda(lambda x: x),
            T.Resize((self.config.model.img_size, self.config.model.img_size)),
            T.ToTensor(),
        ]),
        }
        return data_transforms[split]

    def _process_abnormal_image(self, abnormal_image, anomaly_map, img, preprocess):
        if preprocess:
                np_img = np.array(img)
                h, w = np_img.shape[:2]
                anomaly_map = np.array(anomaly_map.resize((w, h)))
                abnormal_image = np_img * (anomaly_map==0).astype(np.uint8) + np.array(abnormal_image.resize((w, h))) * (anomaly_map!=0).astype(np.uint8)
                
                abnormal_image = Image.fromarray(abnormal_image)

        if self.transform is not None:
            abnormal_image = self.transform(abnormal_image)
        return abnormal_image

    def __getitem__(self, index):
        output = {}
        sample = self.dataset[index]
        image, label = sample['image'], int(sample['label']!='good')
        img = image.convert('RGB')
        output['image'] = img
        
        if self.return_anomaly_generated:
            anomaly_dataset = self.anomalies_generated[0] if random.random() > 0.5 else self.anomalies_generated[1]
            output['abnormal_image_generated'], output['abnormal_label'] = anomaly_dataset[index]['anomaly'], torch.tensor( 1, dtype=torch.float32)
            output['abnormal_image_generated'] = self._process_abnormal_image(output['abnormal_image_generated'], anomaly_dataset[index]['anomaly_map'], img, self.config.dataset.preprocess_anomaly)
        
        if self.return_anomaly_classic:
            anomaly_dataset = self.anomalies_classic[0] if random.random() > 0.5 else self.anomalies_classic[1]
            output['abnormal_image_classic'], output['abnormal_label'] = anomaly_dataset[index]['anomaly'], torch.tensor( 1, dtype=torch.float32)
            output['abnormal_image_classic'] = self._process_abnormal_image(output['abnormal_image_classic'], anomaly_dataset[index]['anomaly_map'], img, False)

            
        if self.transform is not None:
            output["image"] = self.transform(output["image"])
        output["label"] = torch.tensor(label, dtype=torch.float32)
        return output

    def __len__(self):
        return len(self.dataset)
