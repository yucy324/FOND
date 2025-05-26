import numpy as np
import torch
import os
import dgl
import dgl.function as fn
import random, time
from dgl import save_graphs, load_graphs
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader
from sklearn.cluster import KMeans
from name import *
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from matplotlib.colors import ListedColormap

def set_seed(seed):
    if seed == 0:
        seed = int(time.time())
    random.seed(seed)
    np.random.seed(seed)
    np.random.RandomState(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    dgl.seed(seed)
    dgl.random.seed(seed)
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':16:8'
    torch.use_deterministic_algorithms(True)
    return seed

def cluster(gnn, graph, sampler, normal_labeled_index, device, K, seed):
    gnn.eval()
    kmeans = KMeans(n_clusters=K, init='k-means++', random_state=seed)
    normal_labeled_loader = DataLoader(normal_labeled_index, batch_size=len(normal_labeled_index), shuffle=False)
    with torch.no_grad():
        for batch in normal_labeled_loader:
            batch = batch.to(device)
            _, _, blocks = sampler.sample_blocks(graph, batch)
            h = gnn.conv(blocks, mode='first')

    feature = h.cpu().numpy()
    kmeans.fit(feature)
    k_labels = kmeans.labels_.astype(np.int64)
    k_centers = kmeans.cluster_centers_
    return k_labels, k_centers

def propogate(h, graph):
    graph.ndata['h'] = h
    graph.update_all(fn.copy_u('h', 'm'), fn.mean('m', 'h'))
    return graph.ndata.pop('h')

def load_data(data, layer_num):
    datadir = os.path.join(DATADIR, data)
    datapath = os.path.join(datadir, data+'.bin')
    if data in [REDDIT, TWITTER, CREDIT, GERMAN, BAIL]:
        graph, label_dict = load_graphs(datapath)
        graph = dgl.to_homogeneous(graph[0], ndata=['feature', 'label', 'sensitive'])
        graph = graph.add_self_loop()
    else:
        print('no such dataset')
        exit(1)

    graph.ndata['label'] = graph.ndata['label'].long().squeeze(-1)
    graph.ndata['feature_0'] = graph.ndata['feature'].float()

    h = graph.ndata['feature_0']
    for i in range(1, layer_num):
        key = 'feature' + '_{}'.format(i)
        h = propogate(h, graph)
        graph.ndata[key] = h

    graph = graph.long()

    train_path = os.path.join(datadir, data + TRAIN)
    train_index = np.loadtxt(train_path, dtype=np.int64)

    val_path = os.path.join(datadir, data + VAL)
    val_index = np.loadtxt(val_path, dtype=np.int64)

    test_path = os.path.join(datadir, data + TEST)
    test_index = np.loadtxt(test_path, dtype=np.int64)

    unlabeled_path = os.path.join(datadir, data + UNLABELED)
    unlabeled_index = np.loadtxt(unlabeled_path, dtype=np.int64)

    # normal_labeled, abnormal_labeled
    normal_labeled_index = train_index[torch.where(graph.ndata['label'][train_index] == 0)[0]]
    abnormal_labeled_index = train_index[torch.where(graph.ndata['label'][train_index] == 1)[0]]

    # all_index
    all_index = np.concatenate([train_index, val_index, test_index, unlabeled_index], axis=0)

    return (graph, torch.LongTensor(train_index), torch.LongTensor(val_index), torch.LongTensor(test_index),
            torch.LongTensor(normal_labeled_index), torch.LongTensor(abnormal_labeled_index),
            torch.LongTensor(all_index), torch.LongTensor(unlabeled_index))

def fair_metric(pred, labels, sens):
    if len(pred.shape) == 2:
        pred = pred[:, 1]

    idx_s0 = sens == 0
    idx_s1 = sens == 1
    idx_s0_y0 = np.bitwise_and(idx_s0, labels == 0)
    idx_s1_y0 = np.bitwise_and(idx_s1, labels == 0)
    idx_s0_y1 = np.bitwise_and(idx_s0, labels == 1)
    idx_s1_y1 = np.bitwise_and(idx_s1, labels == 1)

    def safe_avg(values, mask):
        count = np.sum(mask)
        if count == 0:
            return 0  # or np.nan, or 0
        return np.sum(values[mask]) / count

    avg_s0 = safe_avg(pred, idx_s0)
    avg_s1 = safe_avg(pred, idx_s1)
    parity = abs(avg_s0 - avg_s1) if avg_s0 is not None and avg_s1 is not None else None

    avg_s0_y0 = safe_avg(pred, idx_s0_y0)
    avg_s1_y0 = safe_avg(pred, idx_s1_y0)
    equality0 = abs(avg_s0_y0 - avg_s1_y0) if avg_s0_y0 is not None and avg_s1_y0 is not None else None

    avg_s0_y1 = safe_avg(pred, idx_s0_y1)
    avg_s1_y1 = safe_avg(pred, idx_s1_y1)
    equality1 = abs(avg_s0_y1 - avg_s1_y1) if avg_s0_y1 is not None and avg_s1_y1 is not None else None

    return parity, equality1

def get_best_auc_f1(probs, targets):
    best_total, best_thres = -1, -1
    thres_arr = np.linspace(0.05, 0.95, 19)
    for thres in thres_arr:
        preds = np.zeros_like(targets)
        preds[probs > thres] = 1
        auc = roc_auc_score(targets, probs)
        f1 = f1_score(targets, preds, average='macro')
        if auc + f1 >= best_total:
            best_total = auc + f1
            best_thres = thres

    return best_thres

def log_info(log_file, info):
    with open(log_file, 'a') as f:
        f.write(info + '\n')


def get_true_sp(dataset):
    path = f'{DATADIR}/{dataset}/{dataset}.bin'
    test_idx = np.loadtxt(f'{DATADIR}/{dataset}/{dataset}_test.txt', dtype=np.int64)
    graphs = load_graphs(path)[0][0]
    sens = graphs.ndata['sensitive'][test_idx].numpy()
    labels = graphs.ndata['label'][test_idx].numpy()

    idx_s0 = sens == 0
    idx_s1 = sens == 1

    parity = abs(sum(labels[idx_s0]) / sum(idx_s0) -
                 sum(labels[idx_s1]) / sum(idx_s1))

    idx_s0_y1 = np.bitwise_and(idx_s0, labels == 1)
    idx_s1_y1 = np.bitwise_and(idx_s1, labels == 1)

    return parity




