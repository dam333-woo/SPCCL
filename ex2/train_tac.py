"""Single-dataset EX2 training; defaults to train_tac_config.json."""

import sys
from pathlib import Path
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Configure the process before importing PyTorch, including for --seed overrides.
if __name__ == "__main__":
    from ex2.train_all import main
    main(single_dataset=True)
    raise SystemExit(0)

import random
import numpy as np
import torch
from torch.nn import CrossEntropyLoss
from ex2.progress import progress_bar
from ex2.util import compute_metric, cds_loss_function
from ex2.reproducibility import worker_init_fn


def val(model, data_loader, args):
    model.eval()
    vectors, domains, labels = [], [], []
    with torch.no_grad():
        for img, domain, label in progress_bar(data_loader, desc='Feature extracting'):
            domain = domain.cuda(args.device)
            label = label.cuda(args.device)
            img = img.cuda(args.device)
            # mask: domain == 0 -> photo, domain == 1 -> sketch
            mask_photo = domain == 0

            mask_sketch = domain == 1

            # 分别筛选出照片和草图数据
            if mask_photo.any():
                photo_img = img[mask_photo]
                photo_domain = domain[mask_photo]
                photo_label = label[mask_photo]
                emb = model.encode_s_p(domain=0, img=photo_img).cuda(args.device)
                vectors.append(emb)
                domains.append(photo_domain)
                labels.append(photo_label)

            if mask_sketch.any():
                sketch_img = img[mask_sketch]
                sketch_domain = domain[mask_sketch]
                sketch_label = label[mask_sketch]
                emb = model.encode_s_p(domain=1, img=sketch_img).cuda(args.device)
                vectors.append(emb)
                domains.append(sketch_domain)
                labels.append(sketch_label)

            # 拼接结果
        vectors = torch.cat(vectors, dim=0)
        domains = torch.cat(domains, dim=0)
        labels = torch.cat(labels, dim=0)
        acc, per_class_metrics = compute_metric(vectors, domains, labels)


        print('Val Epoch: | P@100:{:.1f}% | P@200:{:.1f}% | mAP@200:{:.1f}% | mAP@all:{:.1f}%'
              .format( acc['P@100'] * 100, acc['P@200'] * 100, acc['mAP@200'] * 100,
                      acc['mAP@all'] * 100))
    return acc, vectors

def train(model, data_loader, train_optimizer, args, triplet_criterion, epoch):
    model.train()
    total_loss, total_num = 0.0, 0
    train_bar = progress_bar(data_loader, desc=f"Epoch [{epoch}/{args.epochs}]")
    device = next(model.parameters()).device


    for sketches, pos_photos, neg_photos, labels, neg_labels in train_bar:

        labels = labels.to(device)
        neg_labels = neg_labels.to(device)
        sketches = sketches.to(device)
        pos_photos = pos_photos.to(device)
        neg_photos = neg_photos.to(device)

        text_features, sketch_features, pos_photo_features, neg_photo_features = model(
            sketches, pos_photos, neg_photos, labels=labels, neg_labels=neg_labels
        )


        cls_criterion = CrossEntropyLoss()
        all_img_features = torch.cat([sketch_features, pos_photo_features], dim=0)

        logit_scale = model.logit_scale.exp()

        logits_sketch = logit_scale * sketch_features @ text_features.t()
        logits_pos = logit_scale * pos_photo_features @ text_features.t()
        logits_neg = logit_scale * neg_photo_features @ text_features.t()
        cls_sketch_loss = cls_criterion(logits_sketch, labels)
        cls_photo_loss = cls_criterion(logits_pos, labels)

        cls_loss = cls_sketch_loss + cls_photo_loss


        cls_loss_all = args.cls_weight * cls_loss

        cds_logit_scale = torch.tensor(1 / args.TEMPERATURE, device=device, dtype=torch.float32)

        current_photos = torch.cat([pos_photo_features, neg_photo_features], dim=0)
        current_labels = torch.cat([labels, neg_labels], dim=0)
        bank_photos, bank_labels = model.build_photo_bank(current_photos, current_labels, epoch=epoch)
        s_cds = cds_loss_function(sketch_features, bank_photos, labels, bank_labels,
                                  cds_logit_scale, text_features=text_features,
                                  negative_mass=args.cds_negative_mass)
        s_cds = s_cds * args.KL_weight

        triplet_loss = triplet_criterion(sketch_features, pos_photo_features, neg_photo_features)

        loss = cls_loss_all + triplet_loss + s_cds
        train_optimizer.zero_grad()
        loss.backward()
        train_optimizer.step()
        model.enqueue_photo_features(current_photos, current_labels)

        total_num += len(sketches)
        total_loss += loss.item() * len(labels)
        train_bar.set_postfix({
            "Total": total_loss / total_num,
            "Bank": len(bank_photos),
            "History": len(bank_photos) - len(current_photos),
        }, refresh=False)




    return total_loss / total_num



