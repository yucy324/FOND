import dgl
import torch
import torch.nn as nn
import torch.nn.functional as F
import dgl.function as fn
import numpy as np
from dgl.nn import SAGEConv

class CustomLinear(nn.Linear):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__(in_features, out_features, bias)  # 先初始化父类，确保 weight 存在
        self.reset_parameters()  # 重新初始化权重

    def reset_parameters(self):
        """使用 Xavier Normal 初始化权重，bias 设为 0"""
        nn.init.xavier_normal_(self.weight)  # 确保 weight 已经正确初始化
        if self.bias is not None:
            nn.init.zeros_(self.bias)

class LinearLayer(nn.Module):
    def __init__(self, in_dim, hid_dim, out_dim, drop_rate, final=True):
        super(LinearLayer, self).__init__()
        self.linear1 = nn.Linear(in_dim, hid_dim)
        self.linear2 = nn.Linear(hid_dim, out_dim)
        self.act = nn.ELU()
        self.drop = nn.Dropout(drop_rate)
        self.norm = nn.LayerNorm(hid_dim)
        self.final = final

    def forward(self, h):
        h = self.linear1(h)
        h = self.act(h)
        h = self.drop(h)
        h = self.norm(h)
        h = self.linear2(h)
        if self.final:
            h = self.act(h)
            h = self.drop(h)
        return h

class ResClassifier_MME(nn.Module):
    def __init__(self, num_classes, input_size, temp=0.05, norm=True):
        super(ResClassifier_MME, self).__init__()
        if norm:
            self.fc = nn.Linear(input_size, num_classes, bias=False)
        else:
            self.fc = nn.Linear(input_size, num_classes, bias=False)
        self.norm = norm
        self.tmp = temp

    def set_lambda(self, lambd):
        self.lambd = lambd

    def forward(self, x, dropout=False, return_feat=False):
        if return_feat:
            return x
        if self.norm:
            x = F.normalize(x)
            x = self.fc(x)/self.tmp
        else:
            x = self.fc(x)
        return x

class EdgeWeightUpdateLayer(nn.Module):
    def __init__(self, in_dim, hid_dim, drop_rate):
        super(EdgeWeightUpdateLayer, self).__init__()
        self.node_linear = LinearLayer(in_dim, hid_dim, hid_dim, drop_rate)
        self.edge_linear = LinearLayer(in_dim * 2, hid_dim, hid_dim, drop_rate)
        self.out_linear = nn.Linear(hid_dim, hid_dim)
        self.edge_bn = nn.BatchNorm1d(hid_dim)

    def compute_edge_weights(self, edges):
        # 如edges.src表示这条边的出发点，edges.dst表示这条边的目的点，对应的出发点的特征和目的点的特征可以直接获取
        src = edges.src['h']
        dst = edges.dst['h']

        # same label and same sensitive
        same_target_label = (edges.src['label'] == edges.dst['label']).unsqueeze(-1)
        same_sensitive_label = (edges.src['sensitive'] == edges.dst['sensitive']).unsqueeze(-1)

        # coefficent for same target and different sensitive
        coef_same_diff = 1 - torch.sigmoid((src - dst).norm(dim=-1, p=2, keepdim=True))

        # coefficent for same target and same sensitive
        coef_same_same = torch.sigmoid((src - dst).norm(dim=-1, p=2, keepdim=True))

        # coefficent for different target
        coef_diff = torch.sigmoid((src - dst).norm(dim=-1, p=2, keepdim=True)) * 0.1

        # msg
        msg_same_same = torch.cat([coef_same_same * src, dst], dim=-1)
        msg_same_diff = torch.cat([coef_same_diff * src, dst], dim=-1)
        msg_diff = torch.cat([coef_diff * src, dst], dim=-1)

        msg = torch.where(same_target_label & same_sensitive_label, msg_same_same,
                           torch.where(same_target_label & ~same_sensitive_label, msg_same_diff, msg_diff))

        msg = self.edge_linear(msg)
        return {'msg': msg}


    def forward(self, graph, features, mode):
         with graph.local_scope():
            src_feats = features
            dst_feats = features[:graph.num_dst_nodes()]
            # 节点的特征，src和dst特征
            graph.srcdata['h'] = src_feats
            graph.dstdata['h'] = dst_feats
            out = dst_feats.clone()

            if mode == 'third':
                graph.apply_edges(self.compute_edge_weights)
                graph.edata['msg'] = self.edge_bn(graph.edata['msg'])
                graph.update_all(fn.copy_e('msg', 'msg'), fn.sum('msg', 'out'))
                out = graph.dstdata.pop('out')

            out = self.out_linear(out)
            out += dst_feats

            return out


class CustomConv(nn.Module):
    def __init__(self, in_dim, hid_dim, out_dim, layer_num, drop_rate):
        super(CustomConv, self).__init__()
        self.in_linears = nn.ModuleList()
        self.edge_weight_update_layers = nn.ModuleList()
        self.bns = nn.ModuleList()
        self.out_linears = nn.ModuleList()
        self.layer_num = layer_num

        for i in range(layer_num):
            self.in_linears.append(LinearLayer(in_dim, hid_dim, hid_dim, drop_rate))
            self.edge_weight_update_layers.append(EdgeWeightUpdateLayer(hid_dim, hid_dim, drop_rate=drop_rate))
            self.bns.append(nn.BatchNorm1d(hid_dim))
            self.out_linears.append(CustomLinear(hid_dim * 2, hid_dim))

        self.out_linear = nn.Linear(hid_dim * layer_num, hid_dim)

        self.act = F.selu

    def forward(self, blocks, mode):
        final_num = blocks[0].num_dst_nodes()
        results = []

        for i in range(self.layer_num):
            inter_results = []
            h = self.in_linears[i](blocks[0].srcdata['feature_{}'.format(i)])
            inter_results.append(h[:final_num]) # h (3380, 128)，其中3380是节点数，128是隐藏层维度，节点数包含了目标节点+对应的邻居节点
            h = self.edge_weight_update_layers[i](blocks[0], h, mode)
            if h.shape[0] == 1:
                print(h.shape)
            h = self.bns[i](h)
            h = self.act(h)
            inter_results.append(h[:final_num])
            h = torch.stack(inter_results, dim=1)
            h = h.reshape(h.shape[0], -1)
            h = self.out_linears[i](h)
            results.append(h)

        h = torch.stack(results, dim=1)
        h = h.reshape(h.shape[0], -1)
        h = self.out_linear(h)

        return h

class Model(nn.Module):
    def __init__(self, in_dim, hid_dim, out_dim, layer_num, drop_rate, K):
        super(Model, self).__init__()
        self.conv = CustomConv(in_dim, hid_dim, out_dim, layer_num, drop_rate)
        self.out_linear = nn.Linear(hid_dim, out_dim)
        self.decoder = nn.Sequential(
            nn.Linear(hid_dim, hid_dim),
            nn.BatchNorm1d(hid_dim),
            nn.ReLU(),
            nn.Linear(hid_dim, in_dim))
        # close set classifier
        self.C1 = ResClassifier_MME(num_classes=K, input_size=hid_dim, temp=0.05, norm=False)
        # open set classifier
        self.C2 = ResClassifier_MME(num_classes=K * 2, input_size=hid_dim, temp=0.05, norm=False)


    def forward(self, blocks, return_class_logits=None, mode=None, return_feat=False):
        h = self.conv(blocks, mode)
        if mode == 'first':
            out = self.decoder(h)
        elif mode == 'second':
            if return_class_logits == 'C1':
                out = self.C1(h)
            elif return_class_logits == 'C2':
                out = self.C2(h)
            else:
                assert False, 'Invalid return_class_logits'
        elif mode == 'third':
            out = self.out_linear(h)
        else:
            assert False, 'Invalid mode'

        if return_feat:
            return h, out
        else:
            return out