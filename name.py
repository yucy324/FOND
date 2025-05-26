DATADIR = 'data'

num_class = 2

REDDIT = 'reddit'   # 9892
TWITTER = 'twitter'  # 47712
CREDIT = 'credit'    # 30000
GERMAN = 'german'    # 1000
BAIL = 'bail'        # 18876

REDDIT_CONTAMINATION = float(0.13677719235420227)
TWEET_CONTAMINATION = float(0.06658702213279678)
CREDIT_CONTAMINATION = float(0.2212)
GERMAN_CONTAMINATION = float(0.3)
BAIL_CONTAMINATION = float(0.37635092180546726)

TRAIN = '_train.txt'
VAL = '_val.txt'
TEST = '_test.txt'
UNLABELED = '_unlabeled.txt'

import random
random.seed(1)
# dis_threshold, K, layer_num, f_epoch, s_epoch, t_epoch
PARAMETERS = {
    REDDIT: [0.3, 2, 2, 10, 5, 30],
    TWITTER: [0.3, 3, 6, 20, 20, 5],
    CREDIT: [0.3, 5, 4, 20, 30, 30],
    GERMAN: [0.3, 3, 2, 10, 10, 30],
    BAIL: [0.3, 3, 2, 10, 20, 30],
}

def set_paras(data):
    return PARAMETERS[data]
