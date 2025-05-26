import argparse
from name import *
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default=BAIL, help='Dataset used', choices=[BAIL, CREDIT, GERMAN, REDDIT, TWITTER])
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--hid_dim', type=int, default=128, help='Hidden dim')
    parser.add_argument('--layer_num', type=int, default=2, help='Num of layers')
    parser.add_argument('--drop_rate', type=float, default=0.05, help='Droup rate')

    # for first-order training, pre-training
    parser.add_argument('--f_lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--f_epoch', type=int, default=10, help='Num of epoches')
    parser.add_argument('--f_batch_size', type=int, default=3000, help='Batch size')

    # for second-order training, psudo-labeling
    parser.add_argument('--K', type=int, default=2, help='number of clusters')
    parser.add_argument('--dis_thd', type=float, default=0.3, help='')
    parser.add_argument('--s_lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--s_epoch', type=int, default=30, help='Num of epoches')
    parser.add_argument('--s_batch_size_labeled', type=int, default=25, help='Batch size')
    parser.add_argument('--s_batch_size_unlabeled', type=int, default=3000, help='Batch size')

    # for third-order training, node anomoly detection
    parser.add_argument('--t_lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--t_epoch', type=int, default=30, help='Num of epoches')
    parser.add_argument('--t_batch_size_for_pseudo', type=int, default=1000, help='Batch size')
    parser.add_argument('--t_batch_size_for_true', type=int, default=25, help='Batch size')
    parser.add_argument('--test_epoch', type=int, default=1, help='Test epochs')

    parser.add_argument('--update_edge_weight', type=bool, default=True, help='whether to update edge weight')

    args = parser.parse_args()
    return args
