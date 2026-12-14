
import glob
import math
from pathlib import Path
import os
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from collections import defaultdict
from torch.utils.data.dataset import Dataset
from .retrieval_metrics import retrieval_precision, retrieval_average_precision
from torchvision import transforms



def get_transform():
    return transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                               transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])


def _checked_image_paths(pattern):
    """Fail at the producer if a string-pattern glob returns non-string paths."""
    paths = glob.glob(pattern)
    for index, path in enumerate(paths):
        if not isinstance(path, str):
            raise TypeError(
                "Image scan returned an invalid path: pattern={!r}, index={}, "
                "type={}, value={!r}, glob_module={!r}".format(
                    pattern, index, type(path).__name__, path, getattr(glob, '__file__', None)))
    return sorted(paths)


class DomainDataset(Dataset):
    def __init__(self, data_root, data_name, split='train'):
        super(DomainDataset, self).__init__()

        self.split = split
        # self.len = args.trainset_len
        images = []
        self.refs = {}
        # Keep each attribute initialization separate so a server-side failure
        # identifies the exact assignment. These containers belong to this instance.
        self.domains = []
        self.labels = []
        self.classes = {}
        self.names = {}
        for classes in sorted(os.listdir(os.path.join(data_root, data_name, split, 'sketch'))):
            if data_name == 'quickdraw':
                sketches = _checked_image_paths(os.path.join(data_root, data_name, split, 'sketch', str(classes), '*.png'))
            else:
                sketches = _checked_image_paths(os.path.join(data_root, data_name, split, 'sketch', str(classes), '*.jpg'))
            photos = _checked_image_paths(os.path.join(data_root, data_name, split, 'photo', str(classes), '*.jpg'))
            images += sketches
            if split == 'val':
                images += photos
            else:
                self.refs[str(classes)] = photos
        self.images = sorted(images)
        self.transform = get_transform()
        i = 0
        for index, img in enumerate(self.images):
            if not isinstance(img, str):
                raise TypeError(
                    "Dataset image path became invalid: dataset={!r}, split={!r}, index={}, "
                    "type={}, value={!r}, util_file={!r}".format(
                        data_name, split, index, type(img).__name__, img, __file__))
            try:
                domain, label = Path(img).parent.parts[-2:]
            except (TypeError, ValueError) as exc:
                raise RuntimeError(
                    "Dataset path parsing failed for a validated string: dataset={!r}, split={!r}, "
                    "index={}, type={}, value={!r}, Path_module={!r}, util_file={!r}".format(
                        data_name, split, index, type(img).__name__, img,
                        getattr(Path, '__module__', None), __file__)) from exc
            self.domains.append(0 if domain == 'photo' else 1)
            if label not in self.classes:
                self.classes[label] = i
                i += 1
            self.labels.append(self.classes[label])

        for key, value in self.classes.items():
            self.names[value] = key

    def __getitem__(self, index):
        img_name = self.images[index]
        domain = self.domains[index]
        label = self.labels[index]
        neg_label = -1
        # 草图
        img = Image.open(img_name)
        if img.mode != 'RGB':
            img = img.convert('RGB')

        img = self.transform(img)
        if self.split == 'train':
            pos_name = np.random.choice(self.refs[self.names[label]])
            remain_classes = sorted(set(self.classes.keys()) - {self.names[label]})
            neg_name = np.random.choice(self.refs[np.random.choice(remain_classes)])
            neg_label = Path(neg_name).parent.name
            neg_label = self.classes[neg_label]

            # 正样本照片
            pos = Image.open(pos_name)
            if pos.mode != 'RGB':
                pos = pos.convert('RGB')
            pos = self.transform(pos)
            # 负样本照片
            neg = Image.open(neg_name)
            if neg.mode != 'RGB':
                neg = neg.convert('RGB')
            neg = self.transform(neg)
            return img, pos, neg, label, neg_label
        # val
        else:
            return img, domain, label

    def __len__(self):
            return len(self.images)

class SP_Pair_Dataset(Dataset):
    def __init__(self, data_root, data_name, split='train'):
        super(SP_Pair_Dataset, self).__init__()

        self.split = split
        # self.len = args.trainset_len
        images, self.refs = [], {}
        for classes in os.listdir(os.path.join(data_root, data_name, split, 'sketch')):
            if data_name == 'quickdraw':
                sketches = glob.glob(os.path.join(data_root, data_name, split, 'sketch', str(classes), '*.png'))
            else:
                sketches = glob.glob(os.path.join(data_root, data_name, split, 'sketch', str(classes), '*.jpg'))
            photos = glob.glob(os.path.join(data_root, data_name, split, 'photo', str(classes), '*.jpg'))
            images += sketches
            if split == 'val':
                images += photos
            else:
                self.refs[str(classes)] = photos
        self.images = sorted(images)
        self.transform = get_transform()
        self.domains, self.labels, self.classes = [], [], {}
        i = 0
        for img in self.images:
            domain, label = Path(img).parent.parts[-2:]
            self.domains.append(0 if domain == 'photo' else 1)
            if label not in self.classes:
                self.classes[label] = i
                i += 1
            self.labels.append(self.classes[label])

        self.names = {}
        for key, value in self.classes.items():
            self.names[value] = key

    def __getitem__(self, index):
        img_name = self.images[index]
        domain = self.domains[index]
        label = self.labels[index]
        neg_label = -1
        # 草图
        img = Image.open(img_name)
        if img.mode != 'RGB':
            img = img.convert('RGB')

        img = self.transform(img)
        if self.split == 'train':
            pos_name = np.random.choice(self.refs[self.names[label]])
            remain_classes = sorted(set(self.classes.keys()) - {self.names[label]})
            neg_name = np.random.choice(self.refs[np.random.choice(remain_classes)])
            neg_label = os.path.dirname(neg_name).split('/')[-1]
            neg_label = self.classes[neg_label]

            # 正样本照片
            pos = Image.open(pos_name)
            if pos.mode != 'RGB':
                pos = pos.convert('RGB')
            pos = self.transform(pos)

            return img, pos, label
        # val
        else:
            return img, domain, label

    def __len__(self):
            return len(self.images)
class PathDataset(Dataset):
    def __init__(self, args, data_root, data_name, split='train'):
        super(PathDataset, self).__init__()

        self.split = split
        # self.len = args.trainset_len
        images, self.refs = [], {}
        for classes in os.listdir(os.path.join(data_root, data_name, split, 'sketch')):
            if data_name == 'quickdraw':
                sketches = glob.glob(os.path.join(data_root, data_name, split, 'sketch', str(classes), '*.png'))
            else:
                sketches = glob.glob(os.path.join(data_root, data_name, split, 'sketch', str(classes), '*.jpg'))
            photos = glob.glob(os.path.join(data_root, data_name, split, 'photo', str(classes), '*.jpg'))
            images += sketches
            if split == 'val':
                images += photos
            else:
                self.refs[str(classes)] = photos
        self.images = sorted(images)
        self.transform = get_transform()
        self.domains, self.labels, self.classes = [], [], {}
        i = 0
        for img in self.images:
            domain, label = Path(img).parent.parts[-2:]
            self.domains.append(0 if domain == 'photo' else 1)
            if label not in self.classes:
                self.classes[label] = i
                i += 1
            self.labels.append(self.classes[label])

        self.names = {}
        for key, value in self.classes.items():
            self.names[value] = key

    def __getitem__(self, index):
        img_name = self.images[index]
        domain = self.domains[index]
        label = self.labels[index]

        if self.split == 'train':
            pos_name = np.random.choice(self.refs[self.names[label]])
            remain_classes = sorted(set(self.classes.keys()) - {self.names[label]})
            neg_name = np.random.choice(self.refs[np.random.choice(remain_classes)])
            neg_label = os.path.dirname(neg_name).split('/')[-1]
            neg_label = self.classes[neg_label]


            return img_name, pos_name, neg_name, label, neg_label
        # val
        else:
            return img_name, domain, label

    def __len__(self):
            return len(self.images)

class TensorDataset(Dataset):
    def __init__(self, args, data_root, data_name, processor=None, split='train'):
        super(TensorDataset, self).__init__()
        self.transform = processor
        self.split = split
        # self.len = args.trainset_len
        images, self.refs = [], {}
        for classes in os.listdir(os.path.join(data_root, data_name, split, 'sketch')):
            if data_name == 'quickdraw':
                sketches = glob.glob(os.path.join(data_root, data_name, split, 'sketch', str(classes), '*.png'))
            else:
                sketches = glob.glob(os.path.join(data_root, data_name, split, 'sketch', str(classes), '*.jpg'))
            photos = glob.glob(os.path.join(data_root, data_name, split, 'photo', str(classes), '*.jpg'))
            images += sketches
            if split == 'val':
                images += photos
            else:
                self.refs[str(classes)] = photos
        self.images = sorted(images)

        self.domains, self.labels, self.classes = [], [], {}
        i = 0
        for img in self.images:
            domain, label = Path(img).parent.parts[-2:]
            self.domains.append(0 if domain == 'photo' else 1)
            if label not in self.classes:
                self.classes[label] = i
                i += 1
            self.labels.append(self.classes[label])

        self.names = {}
        for key, value in self.classes.items():
            self.names[value] = key

    def __getitem__(self, index):
        img_name = self.images[index]
        domain = self.domains[index]
        label = self.labels[index]

        if self.split == 'train':
            pos_name = np.random.choice(self.refs[self.names[label]])
            remain_classes = sorted(set(self.classes.keys()) - {self.names[label]})
            neg_name = np.random.choice(self.refs[np.random.choice(remain_classes)])
            neg_label = os.path.dirname(neg_name).split('/')[-1]
            neg_label = self.classes[neg_label]

            sk_tensor = self.transform(Image.open(img_name))
            pos_tensor = self.transform(Image.open(pos_name))
            neg_tensor = self.transform(Image.open(neg_name))
            return sk_tensor, pos_tensor, neg_tensor, label, neg_label
        # val
        else:
            img_tensor = self.transform(Image.open(img_name))
            return img_tensor, domain, label

    def __len__(self):

        return len(self.images)


class TensorCaptionDataset(Dataset):
    def __init__(self, args, data_root, data_name, processor=None, split='train', caption_dict=None):
        super(TensorCaptionDataset, self).__init__()
        self.transform = processor
        self.split = split
        # self.len = args.trainset_len
        images, self.refs = [], {}
        for classes in os.listdir(os.path.join(data_root, data_name, split, 'sketch')):
            if data_name == 'quickdraw':
                sketches = glob.glob(os.path.join(data_root, data_name, split, 'sketch', str(classes), '*.png'))
            else:
                sketches = glob.glob(os.path.join(data_root, data_name, split, 'sketch', str(classes), '*.jpg'))
            photos = glob.glob(os.path.join(data_root, data_name, split, 'photo', str(classes), '*.jpg'))
            images += sketches
            if split == 'val':
                images += photos
            else:
                self.refs[str(classes)] = photos
        self.images = sorted(images)

        self.domains, self.labels, self.classes = [], [], {}
        i = 0
        for img in self.images:
            domain, label = Path(img).parent.parts[-2:]
            self.domains.append(0 if domain == 'photo' else 1)
            if label not in self.classes:
                self.classes[label] = i
                i += 1
            self.labels.append(self.classes[label])

        self.names = {}
        for key, value in self.classes.items():
            self.names[value] = key

        self.caption_dict = caption_dict

    def __getitem__(self, index):
        img_name = self.images[index]
        domain = self.domains[index]
        label = self.labels[index]

        if self.split == 'train':
            pos_name = np.random.choice(self.refs[self.names[label]])
            remain_classes = sorted(set(self.classes.keys()) - {self.names[label]})
            neg_name = np.random.choice(self.refs[np.random.choice(remain_classes)])
            neg_label = os.path.dirname(neg_name).split('/')[-1]
            neg_label = self.classes[neg_label]

            sk_tensor = self.transform(Image.open(img_name))
            sk_caption = self.caption_dict[img_name]
            pos_tensor = self.transform(Image.open(pos_name))
            pos_caption = self.caption_dict[pos_name]
            neg_tensor = self.transform(Image.open(neg_name))
            neg_caption = self.caption_dict[neg_name]
            return sk_tensor, sk_caption, pos_tensor, pos_caption, neg_tensor, neg_caption,label, neg_label
        # val
        else:
            img_tensor = self.transform(Image.open(img_name))
            caption = self.caption_dict[img_name]
            return img_tensor, caption, domain, label

    def __len__(self):

        return len(self.images)
def compute_metric(vectors, domains, labels):
    acc = {}
    per_class_stats = defaultdict(lambda: {
        'count': 0,
        'P@100': 0.0,
        'P@200': 0.0,
        'mAP@200': 0.0,
        'mAP@all': 0.0
    })
    sketch_vectors, photo_vectors = vectors[domains == 1], vectors[domains == 0]
    sketch_labels, photo_labels = labels[domains == 1], labels[domains == 0]
    precs_100, precs_200, maps_200, maps_all = 0, 0, 0, 0
    sketch_vectors = F.normalize(sketch_vectors, dim=-1)
    photo_vectors = F.normalize(photo_vectors, dim=-1)

    for sketch_vector, sketch_label in zip(sketch_vectors, sketch_labels):
        sim = F.cosine_similarity(sketch_vector.unsqueeze(dim=0), photo_vectors).squeeze(dim=0)
        target = torch.zeros_like(sim, dtype=torch.bool)
        target[sketch_label == photo_labels] = True

        p100 = retrieval_precision(sim, target, top_k=100).item()
        p200 = retrieval_precision(sim, target, top_k=200).item()
        map200 = retrieval_average_precision(sim, target, top_k=200).item()
        mapall = retrieval_average_precision(sim, target).item()

        precs_100 += p100
        precs_200 += p200
        maps_200 += map200
        maps_all += mapall

        cls = sketch_label.item()
        per_class_stats[cls]['count'] += 1
        per_class_stats[cls]['P@100'] += p100
        per_class_stats[cls]['P@200'] += p200
        per_class_stats[cls]['mAP@200'] += map200
        per_class_stats[cls]['mAP@all'] += mapall

    prec_100 = precs_100 / sketch_vectors.shape[0]
    prec_200 = precs_200 / sketch_vectors.shape[0]
    map_200 = maps_200 / sketch_vectors.shape[0]
    map_all = maps_all / sketch_vectors.shape[0]

    per_class_metrics = {}
    for cls, stats in per_class_stats.items():
        count = stats['count']
        per_class_metrics[cls] = {
            'P@100': stats['P@100'] / count,
            'P@200': stats['P@200'] / count,
            'mAP@200': stats['mAP@200'] / count,
            'mAP@all': stats['mAP@all'] / count,
            'precise': (stats['P@100'] + stats['P@200'] + stats['mAP@200'] + stats['mAP@all']) / (4 * count)
        }

    acc['P@100'], acc['P@200'], acc['mAP@200'], acc['mAP@all'] = prec_100, prec_200, map_200, map_all
    # the mean value is chosen as the representative of precise
    acc['precise'] = (acc['P@100'] + acc['P@200'] + acc['mAP@200'] + acc['mAP@all']) / 4
    return acc, per_class_metrics


@torch.no_grad()
def build_cds_target(features, features_bank, features_labels, bank_labels,
                     logit_scale, *, text_features, negative_mass=0.3):
    """Detached photo-level target from pre-clustering class text references.

    Inputs are normalized embeddings. Label IDs index rows of text_features.
    Only classes present in the photo bank participate in the consensus.
    Photo semantics are averaged AFTER per-photo negative-class softmax.
    """
    if (isinstance(negative_mass, bool) or not math.isfinite(negative_mass)
            or not 0 <= negative_mass < 1):
        raise ValueError("negative_mass must be finite and in [0, 1)")
    tensors = (features, features_bank, text_features)
    if any(x.ndim != 2 or not x.shape[0] for x in tensors):
        raise ValueError("CDS features, bank and class text must be nonempty matrices")
    if any(x.shape[1] != features.shape[1] for x in tensors):
        raise ValueError("CDS embedding dimensions must match")
    if any(x.device != features.device for x in tensors):
        raise ValueError("CDS embeddings must be on the same device")
    query_labels = features_labels.reshape(-1).to(features.device)
    photo_labels = bank_labels.reshape(-1).to(features.device)
    for labels, count in ((query_labels, len(features)), (photo_labels, len(features_bank))):
        if labels.numel() != count or labels.dtype not in (torch.int32, torch.int64):
            raise ValueError("CDS labels must be integer IDs matching the feature count")
        if ((labels < 0) | (labels >= len(text_features))).any():
            raise ValueError("CDS label is outside the class text row range")
    positives = query_labels[:, None] == photo_labels[None, :]
    positive_counts = positives.sum(dim=1, keepdim=True)
    if (positive_counts == 0).any():
        raise ValueError("Every CDS sketch must have a positive photo in the bank")

    with torch.autocast(device_type=features.device.type, enabled=False):
        scale = torch.as_tensor(logit_scale, device=features.device, dtype=torch.float32)
        if scale.numel() != 1 or not torch.isfinite(scale).all() or scale.item() <= 0:
            raise ValueError("CDS logit_scale must be a finite positive scalar")
        target = positives.float() / positive_counts.float()
        classes, inverse, counts = torch.unique(photo_labels, sorted=True,
                                               return_inverse=True, return_counts=True)
        if negative_mass == 0 or classes.numel() == 1:
            return target

        text = text_features.float()[classes.long()]
        sketch_logits = scale * (features.float() @ text.t())
        photo_logits = scale * (features_bank.float() @ text.t())
        class_mass = torch.zeros(len(features), len(classes), device=features.device, dtype=torch.float32)
        for column, label in enumerate(classes):
            rows = query_labels == label
            if not rows.any():
                continue
            negatives = classes != label
            log_u = F.log_softmax(sketch_logits[rows][:, negatives], dim=1)
            log_photo = F.log_softmax(photo_logits[photo_labels == label][:, negatives], dim=1)
            log_v = torch.logsumexp(log_photo, dim=0) - counts[column].float().log()
            log_g = F.log_softmax(0.5 * (log_u + log_v), dim=1)
            group = torch.zeros(log_u.shape[0], len(classes), device=features.device, dtype=torch.float32)
            group[:, negatives] = log_g.exp()
            class_mass[rows] = group
        return ((1 - negative_mass) * target
                + negative_mass * class_mass[:, inverse] / counts[inverse].float())


def cds_loss_function(features, features_bank, features_labels, bank_labels,
                      logit_scale, epsilon=1e-8, *, text_features, negative_mass=0.3):
    """Original reverse KL form with a detached cross-domain consensus target."""
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("CDS epsilon must be finite and positive")
    target = build_cds_target(features, features_bank, features_labels, bank_labels,
                              logit_scale, text_features=text_features,
                              negative_mass=negative_mass)
    with torch.autocast(device_type=features.device.type, enabled=False):
        scale = torch.as_tensor(logit_scale, device=features.device, dtype=torch.float32)
        logits = scale * (features.float() @ features_bank.float().t())
        log_pred = F.log_softmax(logits, dim=1)
        return (log_pred.exp() * (log_pred - (target + epsilon).log())).sum(dim=1).mean()
