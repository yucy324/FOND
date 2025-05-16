import argparse
import time
from torch.utils.data import TensorDataset, DataLoader
import torch, model, copy
import dgl
import torch.nn.functional as F
import torch.nn as nn
import utils, losses
import warnings
import numpy as np
from train import train_pt, train_pl, train_nad, evaluation, get_pseudo_labels
from sklearn.metrics import f1_score, roc_auc_score
import datetime, os, sys
warnings.filterwarnings("ignore")
from pygod.metric import eval_roc_auc
from name import *
from params import parse_args

def main(args, log_file):

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    data = args.data
    seed = args.seed
    utils.set_seed(seed)

    p = set_paras(data)
    args.dis_thd = p[0]
    args.K = p[1]
    args.layer_num = p[2]
    args.f_epoch = p[3]
    args.s_epoch = p[4]
    args.t_epoch = p[5]

    utils.set_seed(seed)
    hid_dim = args.hid_dim
    layer_num = args.layer_num
    drop_rate = args.drop_rate
    test_epoch = args.test_epoch

    print("Start loading data: {}".format(data))
    s = time.time()
    (graph, train_index, val_index, test_index, normal_labeled_index,
     abnormal_labeled_index, all_index, unlabeled_index) = utils.load_data(data, layer_num)
    e = time.time()
    print("Loading successfully, time cost: {:.2f}".format(e - s))

    labels = graph.ndata['label']
    train_mask = torch.zeros_like(labels).bool()
    val_mask = torch.zeros_like(labels).bool()
    test_mask = torch.zeros_like(labels).bool()
    unlabeled_mask = torch.zeros_like(labels).bool()
    normal_labeled_mask = torch.zeros_like(labels).bool()

    train_mask[train_index] = 1
    val_mask[val_index] = 1
    test_mask[test_index] = 1
    unlabeled_mask[unlabeled_index] = 1
    normal_labeled_mask[normal_labeled_index] = 1

    graph.ndata['train_mask'] = train_mask
    graph.ndata['val_mask'] = val_mask
    graph.ndata['test_mask'] = test_mask
    graph.ndata['unlabeled_mask'] = unlabeled_mask
    graph.ndata['normal_labeled_mask'] = normal_labeled_mask
    graph.ndata['all_mask'] = torch.ones_like(all_index).bool()

    train_loader = DataLoader(train_index, batch_size=args.f_batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_index, batch_size=args.t_batch_size_for_true, shuffle=False, drop_last=False)
    test_loader = DataLoader(test_index, batch_size=100000, shuffle=False, drop_last=False)
    all_loader = DataLoader(all_index, batch_size=args.f_batch_size, shuffle=True, drop_last=False)

    gnn = model.Model(graph.ndata['feature'].shape[1], hid_dim, num_class, layer_num, drop_rate, args.K)

    f_optimizer = torch.optim.Adam(gnn.parameters(), lr=args.f_lr)
    f_criterion = nn.MSELoss()

    s_optimizer = torch.optim.Adam([
        {"params": gnn.conv.parameters(), "lr": args.s_lr},
        {"params": gnn.C1.parameters(), "lr":0.001},
        {"params": gnn.C2.parameters(), "lr":0.001}
    ])
    s_criterion = nn.CrossEntropyLoss()

    t_optimizer = torch.optim.Adam(gnn.parameters(), lr=args.t_lr)
    t_criterion = nn.CrossEntropyLoss()

    sampler = dgl.dataloading.MultiLayerFullNeighborSampler(1)

    best_auc, best_f1, best_AP = 0, 0, 0
    best_parity, best_equality = 1, 1
    total_acc = 0
    total_fair = 10
    best_epoch = 0
    best_features = None
    best_sensitive = None

    gnn.to(device)
    graph = graph.to(device)

    ####################### for first-order: pre-training #######################
    for epoch in range(args.f_epoch):
        e = time.time()
        loss = train_pt(gnn, f_optimizer, f_criterion, graph, sampler, train_loader, device)
        s = time.time()
        print("Epoch: {}, Loss: {:.6f}, time cost: {:.2f}".format(epoch, loss, s - e))
        utils.log_info(log_file, "Epoch: {}, Loss: {:.6f}, time cost: {:.2f}".format(epoch, loss, s - e))

    ####################### for second-order: psudo-labeling #######################
    # choose normal nodes for clustering
    k_labels, k_centers = utils.cluster(gnn, graph, sampler, normal_labeled_index, device, args.K, seed)
    k_labels = torch.LongTensor(k_labels).to(device)
    k_centers = torch.FloatTensor(k_centers).to(device)
    dataset = TensorDataset(normal_labeled_index, k_labels)
    labeled_loader = DataLoader(dataset, batch_size=args.s_batch_size_labeled, shuffle=True, drop_last=False)
    unlabeled_loader = DataLoader(unlabeled_index, batch_size=args.s_batch_size_unlabeled, shuffle=True, drop_last=False)

    loss_best = 10
    for epoch in range(args.s_epoch):
        e = time.time()
        loss_all, loss_l, loss_u = train_pl(gnn, s_optimizer, s_criterion, graph, sampler, labeled_loader, unlabeled_loader, k_centers, device)
        s = time.time()
        print("Epoch: {}, Loss_all: {:.6f}, Loss_l: {:.6f}, Loss_u: {:.6f}, time cost: {:.2f}".format(epoch, loss_all, loss_l, loss_u, s - e))
        utils.log_info(log_file, "Epoch: {}, Loss_all: {:.6f}, Loss_l: {:.6f}, Loss_u: {:.6f}, time cost: {:.2f}".format(epoch, loss_all, loss_l, loss_u, s - e))

        if loss_all < loss_best:
            loss_best = loss_all
            best_model = copy.deepcopy(gnn.state_dict())
            # print("Best model copied at epoch {}".format(epoch))

    # pseudo-labeling
    unlabeled_index = unlabeled_index.to(device)
    train_index = train_index.to(device)
    gnn.load_state_dict(best_model)
    abnormal_pseudo_samples = get_pseudo_labels(gnn, graph, sampler, unlabeled_loader, k_centers, args.dis_thd, device)
    abnormal_pseudo_labels = torch.LongTensor([1] * len(abnormal_pseudo_samples)).to(device)
    normal_pseudo_samples = unlabeled_index[~torch.isin(unlabeled_index, abnormal_pseudo_samples)]
    normal_pseudo_labels = torch.LongTensor([0] * len(normal_pseudo_samples)).to(device)

    ####################### for third-order: graph node anomoly detection ##########

    pseudo_samples = torch.cat([abnormal_pseudo_samples, normal_pseudo_samples], dim=0)
    pseudo_labels = torch.cat([abnormal_pseudo_labels, normal_pseudo_labels], dim=0)

    pseudo_dataset = TensorDataset(pseudo_samples, pseudo_labels)
    pseudo_loader = DataLoader(pseudo_dataset, batch_size=args.t_batch_size_for_pseudo, shuffle=True, drop_last=False)

    _, _, subgraph = sampler.sample_blocks(graph, train_index)
    true_labels = subgraph[-1].dstdata['label']

    k_labels, _ = utils.cluster(gnn, graph, sampler, normal_labeled_index, device, args.K, seed)
    k_labels = torch.LongTensor(k_labels).to(device)

    k_label_all = torch.full_like(true_labels, args.K, dtype=k_labels.dtype)# 将异常的节点的标签设置为K，这样就取不到了
    k_label_all[true_labels == 0] = k_labels

    labeled_dataset = TensorDataset(train_index, true_labels, k_label_all)
    labeled_loader = DataLoader(labeled_dataset, batch_size=len(labeled_dataset), shuffle=True, drop_last=False)

    if args.data == 'reddit':
        threshold = REDDIT_CONTAMINATION
    elif args.data == 'twitter':
        threshold = TWEET_CONTAMINATION
    elif args.data == 'credit':
        threshold = CREDIT_CONTAMINATION
    elif args.data == 'german':
        threshold = GERMAN_CONTAMINATION
    elif args.data == 'bail':
        threshold = BAIL_CONTAMINATION

    for epoch in range(args.t_epoch):
        s = time.time()
        loss, labeled_loss, dis_loss, pseudo_loss = train_nad(gnn, t_optimizer, t_criterion, graph, sampler, labeled_loader, pseudo_loader, device, args.K)
        e = time.time()
        print("Epoch: {}, Loss: {:.6f}, Labeled_loss: {:.6f}, Dis_loss: {:.6f}, Pseudo_loss: {:.6f}, time cost: {:.2f}".format(epoch, loss, labeled_loss, dis_loss, pseudo_loss, e - s))
        utils.log_info(log_file, "Epoch: {}, Loss: {:.6f}, Labeled_loss: {:.6f}, Dis_loss: {:.6f}, Pseudo_loss: {:.6f}, time cost: {:.2f}".format(epoch, loss, labeled_loss, dis_loss, pseudo_loss, e - s))

        s = time.time()
        val_auc, val_f1, val_AP, val_parity, val_equality = evaluation(gnn, graph, sampler, val_loader, device, threshold)
        e = time.time()
        print(f"Val AUC: {val_auc:.4f}, Val_F1: {val_f1:.4f}, Val_Parity: {val_parity:.4f}, Val_Equality: {val_equality:.4f}, time cost: {e - s:.4f}")
        utils.log_info(log_file, f"Val AUC: {val_auc:.4f}, Val_F1: {val_f1:.4f}, Val_Parity: {val_parity:.4f}, Val_Equality: {val_equality:.4f}, time cost: {e - s:.4f}")

        s = time.time()
        test_auc, test_f1, test_AP, test_parity, test_equality, features, sensitive = \
            evaluation(gnn, graph, sampler, test_loader, device, threshold, args.tsne)
        e = time.time()
        print(f"Test AUC: {test_auc:.4f}, AP: {test_AP:.4f}, Test_F1: {test_f1:.4f}, Test_Parity: {test_parity:.4f}, Test_Equality: {test_equality:.4f}, time cost: {e - s:.4f}")
        utils.log_info(log_file, f"Test AUC: {test_auc:.4f}, AP: {test_AP:.4f}, Test_F1: {test_f1:.4f}, Test_Parity: {test_parity:.4f}, Test_Equality: {test_equality:.4f}, time cost: {e - s:.4f}")


        if total_acc <= (val_auc + val_f1 + val_AP - val_parity - val_equality):
            total_acc = val_auc + val_f1 + val_AP - val_parity - val_equality
            best_epoch = epoch + 1
            best_auc = test_auc
            best_AP = test_AP
            best_f1 = test_f1
            best_parity = test_parity
            best_equality = test_equality
            best_features = features
            best_sensitive = sensitive

    if args.tsne:
        utils.tsne_vis(best_features, best_sensitive, args.data)
    print(f"Best epoch: {best_epoch}, AUC: {best_auc:.4f}, AP: {best_AP:.4f}, F1: {best_f1:.4f}, Parity: {best_parity:.4f}, Equality: {best_equality:.4f}")
    utils.log_info(log_file, f"Best epoch: {best_epoch}, AUC: {best_auc:.4f}, AP: {best_AP:.4f}, F1: {best_f1:.4f}, Parity: {best_parity:.4f}, Equality: {best_equality:.4f}")


if __name__ == '__main__':
    for dtaname in [TWITTER]: # BAIL, CREDIT,
        args = parse_args()
        args.data = dtaname
        now = datetime.datetime.now()
        time_str = now.strftime("%Y-%m-%d_%H-%M-%S")
        file_name = f"{args.data}_{time_str}.txt"
        # set log file
        log_file = os.path.join('./logs', file_name)
        with open(log_file, 'w') as f:
            f.write(f"K: {args.K}, layer_num: {args.layer_num}, f_epoch: {args.f_epoch}, s_epoch: {args.s_epoch}, t_epoch: {args.t_epoch}, Data: {args.data}, Seed: {args.seed}, Hid_dim: {args.hid_dim}, Drop_rate: {args.drop_rate}, Test_epoch: {args.test_epoch}\n")
        s = time.time()
        main(args, log_file)
        print(f"Total time cost: {time.time() - s:.4f}s")






