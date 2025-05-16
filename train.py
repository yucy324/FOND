import os
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from itertools import cycle
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from name import *
import utils, losses

def train_pt(gnn, optimizer, criterion, graph, sampler, data_loader, device):
    gnn.train()
    loss_all = 0
    for index in data_loader:
        index = index.to(device)
        # input_nodes表示与目标节点（output_nodes）相连的输入节点
        input_nodes, output_nodes, subgraphs = sampler.sample_blocks(graph, index)

        features = subgraphs[0].dstdata['feature'].to(device)
        reconstructed_features = gnn(subgraphs, mode='first')
        loss = criterion(reconstructed_features, features)
        loss_all += loss.item()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return loss_all / len(data_loader)


def train_pl(gnn, s_optimizer, s_criterion, graph, sampler, labeled_loader, unlabeled_loader, k_centers, device):
    gnn.train()
    loss_l_all, loss_u_all, loss_alls = 0, 0, 0
    labeled_iter = cycle(labeled_loader)
    for unlabeled_index in unlabeled_loader:
        labeled_data = next(labeled_iter)
        labeled_index = labeled_data[0].to(device)
        labeled_target = labeled_data[1].to(device)
        unlabeled_index = unlabeled_index.to(device)

        _, _, subgraphs_l = sampler.sample_blocks(graph, labeled_index)
        _, _, subgraphs_u = sampler.sample_blocks(graph, unlabeled_index)

        out_l_1 = gnn(subgraphs_l, return_class_logits='C1', mode='second')
        out_l_2 = gnn(subgraphs_l, return_class_logits='C2', mode='second')
        loss_l_1 = s_criterion(out_l_1, labeled_target)
        out_l_2 = out_l_2.view(out_l_1.size(0), 2, -1)
        loss_l_2_pos, loss_l_2_neg = losses.label_ova(out_l_2, labeled_target)
        loss_l_2 = 0.5 * (loss_l_2_neg + loss_l_2_pos)
        loss_l = loss_l_1 + loss_l_2

        out_u = gnn(subgraphs_u, return_class_logits='C2', mode='second')
        out_u = out_u.view(out_u.size(0), 2, -1)
        loss_u = losses.loss_entropy(out_u)

        all_loss = loss_l + loss_u * 0.1

        loss_l_all += loss_l.item()
        loss_u_all += loss_u.item()
        loss_alls += all_loss.item()

        s_optimizer.zero_grad()
        all_loss.backward()
        s_optimizer.step()

    return loss_alls / len(unlabeled_loader), loss_l_all / len(unlabeled_loader), loss_u_all / len(unlabeled_loader)

def get_pseudo_labels(gnn, graph, sampler, unlabeled_loader, k_centers, dis_threshold, device):
    abnormal_samples = []
    gnn.eval()
    with torch.no_grad():
        for index in unlabeled_loader:
            index = index.to(device)
            _, _, blocks = sampler.sample_blocks(graph, index)

            # first filetering
            features, probs_1 = gnn(blocks, return_class_logits='C1', mode='second', return_feat=True)
            pred = probs_1.data.max(1)[1] # 这里是分类任务，所以1是我们需要分类的维度
            softmax_probs_1 = F.softmax(probs_1)
            probs_2 = gnn(blocks, return_class_logits='C2', mode='second')
            softmax_probs_2 = F.softmax(probs_2.view(softmax_probs_1.size(0), 2, -1), dim=1)
            tmp_range = torch.range(0, softmax_probs_1.size(0) - 1).long().cuda()
            # 0是C1中判断为未知的类别，如果是1的则表示已知类别，这与losses.py的label_ova函数对齐
            # pred此时是id值，表示样本被C1（close set 分类器）分类之后，得到的最接近的类比
            # 将pred拿过来，因为在C2中，会得到该样本在所有类上的一个分类情况，找到由C1认为是最接近的那一类对应的预测值与0.5比较，大于0.5则认为是异常样本
            # 实际上，open set分类器的目的就是来判断是否属于某一类的，无论是标签数据还是未标签数据
            pred_2 = softmax_probs_2.data[tmp_range, 0, pred]
            abnormal_index = torch.where(pred_2 > 0.5)[0] # 如果未知类别的概率大于0.5，则认为是异常样本

            # second filtering
            if len(abnormal_index) > 0:
                first_abnormal_index = index[abnormal_index]
                samples_features = features[abnormal_index]
                dis = torch.cdist(samples_features, k_centers, p=2)
                min_dis = torch.min(dis, dim=1)[0]
                min_distances_normalized = (min_dis - min_dis.min()) / (min_dis.max() - min_dis.min())
                abnormal_samples.append(first_abnormal_index[min_distances_normalized > dis_threshold])
    if len(abnormal_samples) == 0:
        return torch.tensor([], dtype=torch.long).to(device)
    elif len(abnormal_samples) == 1:
        return abnormal_samples[0]
    else:
        return torch.cat(abnormal_samples, dim=0)

def train_nad(gnn, optimizer, criterion, graph, sampler, labeled_loader, pseudo_loader, device, K):
    gnn.train()
    labeled_iter = cycle(labeled_loader)
    labeled_loss_l_all, dis_loss_all, pseudo_loss_all = 0, 0, 0
    loss_all = 0
    for data in pseudo_loader:
        pseudo_index = data[0].to(device)
        pseudo_target = data[1].to(device)

        labeled_data = next(labeled_iter)
        labeled_index = labeled_data[0].to(device)
        labeled_target = labeled_data[1].to(device)
        labeled_k_label = labeled_data[2].to(device)

        _, _, subgraphs_p = sampler.sample_blocks(graph, pseudo_index)
        _, _, subgraphs_l = sampler.sample_blocks(graph, labeled_index)

        pseudo_pred = gnn(subgraphs_p, mode='third')
        pseudo_loss = criterion(pseudo_pred, pseudo_target)

        labeled_features, labeled_probs = gnn(subgraphs_l, mode='third', return_feat=True)
        labeled_loss = criterion(labeled_probs, labeled_target)

        # minimize the distance，target一致，k_label一致，sensitive不同，分为两类
        # 只对正常类节点做计算，对异常类节点不做计算，因为异常类节点的k_label设置为K，不参与计算
        labeled_sensitive = subgraphs_l[-1].dstdata['sensitive']
        dis_loss = losses.conditional_prototype(labeled_features, labeled_target, labeled_k_label, labeled_sensitive, K)

        loss = labeled_loss + dis_loss + pseudo_loss * 0.1
        labeled_loss_l_all += labeled_loss.item()
        dis_loss_all += dis_loss.item()
        pseudo_loss_all += pseudo_loss.item()
        loss_all += loss.item()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return loss_all / len(pseudo_loader), labeled_loss_l_all / len(pseudo_loader), dis_loss_all / len(pseudo_loader), pseudo_loss_all / len(pseudo_loader)

def evaluation(gnn, graph, sampler, data_loader, device, threshold, tsne=False):
    gnn.eval()
    probs_list = []
    targets_list = []
    sensitive_list = []
    feautres_list = []

    with torch.no_grad():
        for index in data_loader:
            index = index.to(device)
            _, _, blocks = sampler.sample_blocks(graph, index)
            targets = blocks[-1].dstdata['label']
            sensitive = blocks[-1].dstdata['sensitive']
            if tsne:
                features, probs = gnn(blocks, mode='third', return_feat=True)
                feautres_list.append(features)
            else:
                probs = gnn(blocks, mode='third')

            targets_list.append(targets)
            sensitive_list.append(sensitive)
            probs_list.append(probs)

        targets = torch.cat(targets_list, dim=0)
        sensitive = torch.cat(sensitive_list, dim=0)
        probs = torch.cat(probs_list, dim=0)

        probs = F.softmax(probs, dim=1)
        probs = probs[:, 1]

    targets = targets.cpu().numpy()
    sensitive = sensitive.cpu().numpy()
    probs = probs.cpu().numpy()

    auc = roc_auc_score(targets, probs)
    AP = average_precision_score(targets, probs)

    threshold = np.quantile(probs, 1 - threshold)

    preds = (probs > threshold).astype(int)
    f1 = f1_score(targets, preds, average='macro')

    parity, equality = utils.fair_metric(preds, targets, sensitive)

    if tsne:
        feautres_all = torch.cat(feautres_list, dim=0)
        return auc, f1, AP, parity, equality, feautres_all, sensitive
    else:
        return auc, f1, AP, parity, equality