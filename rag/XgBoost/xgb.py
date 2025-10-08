import os
import sys

import numpy as np
import pandas as pd
import time
from tqdm import tqdm
tqdm.pandas(desc='apply')

import xgboost as xgb
from sklearn.model_selection import train_test_split, StratifiedKFold

data = pd.read_csv('./data/tag_data_feature.csv')

Y = data['y']
X = data[[x for x in data.columns if x != 'y' and x !='tag']]
X_train, X_val, y_train, y_val = train_test_split(X, Y, test_size=0.2, random_state=1011)
X_train, X_val, y_train, y_val = X_train.reset_index(drop=True), X_val.reset_index(drop=True), y_train.reset_index(drop=True), y_val.reset_index(drop=True)

test_x = pd.read_csv('./data/test_data_feature.csv')
test_x = test_x[[x for x in test_x.columns if x != 'leaderboard_id' and x !='tag']]

# xgb矩阵赋值
xgb_train = xgb.DMatrix(X_train, label=y_train)
xgb_val = xgb.DMatrix(X_val, label=y_val)
xgb_test = xgb.DMatrix(test_x)

# xgboost模型
params = {
    'booster': 'gbtree',#'gbtree',
    'objective': 'binary:logistic',
    'eval_metric': 'auc',
    'gamma': 0.1,  # 用于控制是否后剪枝的参数,越大越保守，一般0.1、0.2这样子。
    'max_depth': 6,  # 构建树的深度，越大越容易过拟合
    'alpha': 3,   # L1正则化系数
    'lambda': 4,  # 控制模型复杂度的权重值的L2正则化项参数，参数越大，模型越不容易过拟合。
    'subsample': 0.7,  # 随机采样训练样本
    'colsample_bytree': 0.8,  # 生成树时进行的列采样
    'min_child_weight': 3,
    # 这个参数默认是 1，是每个叶子里面 h 的和至少是多少，对正负样本不均衡时的 0-1 分类而言
    # ，假设 h 在 0.01 附近，min_child_weight 为 1 意味着叶子节点中最少需要包含 100 个样本。
    # 这个参数非常影响结果，控制叶子节点中二阶导的和的最小值，该参数值越小，越容易 overfitting。
    'silent': 0,  # 设置成1则没有运行信息输出，最好是设置为0.
    'eta': 0.05,  # 如同学习率
    'seed': 100,
    'nthread': -1,  # cpu 线程数
    'missing': 1,
    'scale_pos_weight': (np.sum(y_train==0)/np.sum(y_train==1))  # 用来处理正负样本不均衡的问题,通常取：sum(negative cases) / sum(positive cases)
    # 'eval_metric': 'auc'
}
plst = list(params.items())
num_rounds = 2000  # 迭代次数
watchlist = [(xgb_train, 'train'), (xgb_val, 'val')]

result = xgb.cv(plst, xgb_train, num_boost_round=200, nfold=4, early_stopping_rounds=100, verbose_eval=True)

# 训练模型并保存
# early_stopping_rounds 当设置的迭代次数较大时，early_stopping_rounds 可在一定的迭代次数内准确率没有提升就停止训练
model = xgb.train(plst, xgb_train, num_rounds, watchlist, early_stopping_rounds=25)
model.save_model('./model/xgb_b1.model')  # 用于存储训练出的模型

preds = model.predict(xgb_test)