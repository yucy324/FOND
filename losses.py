import numpy as np
import torch
import torch.nn.functional as F

def label_ova(out_open, label):
    assert len(out_open.size()) == 3
    assert out_open.size(1) == 2

    out_open = F.softmax(out_open, 1)
    label_p = torch.zeros((out_open.size(0),
                           out_open.size(2))).long().cuda()
    label_range = torch.range(0, out_open.size(0) - 1).long()
    label_p[label_range, label] = 1
    label_n = 1 - label_p
    open_loss_pos = torch.mean(torch.sum(-torch.log(out_open[:, 1, :] + 1e-8) * label_p, 1))
    open_loss_neg = torch.mean(torch.max(-torch.log(out_open[:, 0, :] + 1e-8) * label_n, 1)[0])
    return open_loss_pos, open_loss_neg

def loss_entropy(out_open):
    assert len(out_open.size()) == 3
    assert out_open.size(1) == 2
    out_open = F.softmax(out_open, 1)
    ent_open = torch.mean(torch.mean(torch.sum(-out_open * torch.log(out_open + 1e-8), 1), 1))
    return ent_open

def conditional_prototype(labeled_features, labeled_target, labeled_k_label, labeled_sensitive, K):
    class_distances = []

    for k in range(K):
        mask_k = (labeled_k_label == k)

        if not mask_k.any():
            class_distances.append(torch.tensor(0.0, device=labeled_k_label.device))
            continue

        targets_in_k = labeled_target[mask_k]
        sensitives_in_k = labeled_sensitive[mask_k]
        features_in_k = labeled_features[mask_k]

        distances_for_k = []

        for t in [0, 1]:
            mask_t = (targets_in_k == t)

            if not mask_t.any():
                continue

            sensitives_t = sensitives_in_k[mask_t]
            unique_s = torch.unique(sensitives_t)

            if len(unique_s) < 2:
                continue

            features_t = features_in_k[mask_t]
            features_s0 = features_t[sensitives_t == 0]
            features_s1 = features_t[sensitives_t == 1]

            prototype_s0 = torch.mean(features_s0, dim=0)
            prototype_s1 = torch.mean(features_s1, dim=0)

            distance = torch.norm(prototype_s0 - prototype_s1, p=2)
            distances_for_k.append(distance)
        if len(distances_for_k) > 0:
            avg_distance = torch.mean(torch.stack(distances_for_k))
        else:
            avg_distance = torch.tensor(0.0, device=labeled_k_label.device)

        class_distances.append(avg_distance)
    loss = torch.mean(torch.stack(class_distances))
    return loss