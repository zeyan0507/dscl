
# 导入所需的库
import argparse
import logging
import math
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from sklearn import metrics
from torch.utils.tensorboard import SummaryWriter

# 导入自定义模块
from bulid_model import getmodels
from contrastive_loss import Intra_p_to_p, Intra_f_to_f, inter_f_to_p, inter_p_to_f
from datasets import getdataset
from memory import MemoryBank, load_neighbor
from utils import cluster_acc, AverageMeter, entropy, MarginLoss, \
    accuracy, memory_monitor, WeightEMA, Log

# 设置日志记录器
logger = logging.getLogger(__name__)
logger.setLevel(level=logging.INFO)
handler = logging.FileHandler("log.txt")
handler.setLevel(logging.INFO)
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
handler.setFormatter(formatter)
logger.addHandler(handler)

# 可选：监控显存
# memory_monitor(memory_gpu=13000)

# 可选：指定GPU
# os.environ['CUDA_VISIBLE_DEVICES'] = '5'



# 选择伪标签样本的辅助函数
def selection_record(args, memory, index_lu, conf, feats, labeled_len):
    feats_1, feats_2, feats_3 = feats
    # 获取当前样本的记忆库预测标签
    preds_mem_lu = memory.preds_mem.cuda()[index_lu]

    # 置信度掩码，已标注样本全部为True，未标注样本根据记忆库预测是否>=0
    conf_msk = preds_mem_lu >= 0
    conf_msk[:labeled_len] = True

    # 根据掩码筛选置信度、类别、特征
    conf, indcls, feats_1, feats_2, feats_3 = conf[conf_msk], preds_mem_lu[conf_msk], \
                                              feats_1[conf_msk], feats_2[conf_msk], feats_3[conf_msk]
    # 已标注样本置信度设为1
    conf[:labeled_len] = 1.

    return conf_msk, conf, (feats_1, feats_2, feats_3), indcls



# 训练主循环
def train(args, model, device, train_label_loader, train_unlabel_loader,
          optimizer, m, epoch, tf_writer, mlp, ema_optimizer,
          ema_model, memory):
    model.train()  # 设置主模型为训练模式
    mlp.train()    # 设置MLP为训练模式
    m = min(m, args.mb)  # m为动态margin，取较小值
    ce = MarginLoss(m=-1 * m)  # 自定义margin损失
    p_to_p_loss_func = Intra_p_to_p(class_num=args.num_classes, temperature=1.0, device=device, args=args)  # 概率空间损失
    f_to_f_loss_func = Intra_f_to_f(batch_size=args.batch_size, temperature=0.5, device=device)  # 特征空间损失

    losses = AverageMeter('loss', ':.4e')  # 损失记录器
    # 遍历有标签和无标签数据
    for batch_idx, (
    ((x, x2, x3), (x_nei, _), target, index_l), ((ux, ux2, ux3), (ux_nei, _), _, index_u)) in enumerate(
            zip(train_label_loader, train_unlabel_loader)):
        labeled_len = len(target)  # 有标签样本数
        # 拼接有标签和无标签样本，送入模型
        x, x2, x3, x_nei, target = torch.cat((x, ux), dim=0).to(device), torch.cat((x2, ux2), dim=0).to(device), \
                                   torch.cat((x3, ux3), dim=0).to(device), torch.cat((x_nei, ux_nei), dim=0).to(device), \
                                   target.to(device)
        index_lu = torch.cat((index_l, index_u), dim=0).to(device)  # 索引拼接
        optimizer.zero_grad()

        # 前向传播，三种数据增强和邻居特征
        (output, feat), (output2, feat2), (output3, feat3), (output_nei, feat_nei) = model(x), model(x2), model(
            x3), model(x_nei)
        prob, prob2, prob3, prob_nei = F.softmax(output, dim=1), F.softmax(output2, dim=1), \
                                       F.softmax(output3, dim=1), F.softmax(output_nei, dim=1)

        # 特征经过MLP并归一化
        feat1_mlp, feat2_mlp, feat3_mlp = mlp(feat), mlp(feat2), mlp(feat3)
        feat1_n, feat2_n, feat3_n = F.normalize(feat1_mlp, dim=1), F.normalize(feat2_mlp, dim=1), F.normalize(feat3_mlp, dim=1)
        feats_raw = F.normalize(feat, dim=1), F.normalize(feat2, dim=1), F.normalize(feat3, dim=1)

        # EMA模型前向
        output_ema, feat_ema = ema_model(x)
        prob_ema = F.softmax(output_ema, dim=1)

        # 置信度
        conf_ema, _ = torch.max(prob_ema, dim=1)

        # 选择伪标签样本
        conf_msk, _, feats, indcls = selection_record(args, memory, index_lu, conf_ema, feats_raw, len(target))

        # 计算各类损失
        # 概率空间损失和熵损失
        loss_p_to_p, loss_ent = (p_to_p_loss_func(prob, prob2))
        # 特征空间损失
        loss_f_to_f = (f_to_f_loss_func(feat1_n, feat2_n) + f_to_f_loss_func(feat2_n, feat3_n)) / 2

        # 概率-特征空间交互损失
        loss_p_to_f = inter_p_to_f(indcls, feats, device)
        loss_f_to_p = inter_f_to_p(args, feat, target, prob, prob2, prob_nei, conf_msk, indcls)

        # 有标签样本的分类损失
        ce_loss = ce(output[:labeled_len], target)

        # 总损失
        loss = ce_loss + args.weight_entropy * loss_ent + args.weight_f_to_p * loss_f_to_p + args.weight_p_to_p * loss_p_to_p + \
               args.weight_p_to_f * loss_p_to_f + args.weight_f_to_f * loss_f_to_f

        losses.update(loss.item(), args.batch_size)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        ema_optimizer.step()  # EMA参数更新

    # 记录损失到TensorBoard
    tf_writer.add_scalar('loss/losses', losses.avg, epoch)

    return losses.avg



# 验证函数，评估模型在验证集上的表现
def validate(args, model, ema_model, mlp, labeled_num, device, val_loader, val_l_loader,
             epoch, tf_writer, memory):
    model.eval()      # 主模型评估模式
    ema_model.eval()  # EMA模型评估模式
    mlp.eval()        # MLP评估模式
    preds = np.array([])    # 预测标签
    targets = np.array([])  # 真实标签
    confs = np.array([])    # 置信度
    feats = torch.zeros(0, args.feat_channel).cuda()  # 特征
    outputs = torch.zeros(0, args.num_classes).cuda() # 输出
    indexs = torch.zeros(0, )                        # 索引

    preds_mem = torch.zeros(0, ).cuda()  # 记忆库预测

    with torch.no_grad():
        # 先处理有标签验证集
        for batch_idx, (x, label, index) in enumerate(val_l_loader):
            x, label = x.to(device), label.to(device)
            output, feat = model(x)
            _, pred = output.max(1)
            feats = torch.cat((feats, feat), dim=0)
            outputs = torch.cat((outputs, output), dim=0)
            indexs = torch.cat((indexs, index))
            preds_mem = torch.cat((preds_mem, label))

        # 再处理无标签验证集，使用EMA模型输出
        for batch_idx, (x, label, index) in enumerate(val_loader):
            x, label = x.to(device), label.to(device)

            output, _ = ema_model(x)

            _, feat = model(x)
            feats = torch.cat((feats, feat), dim=0)
            outputs = torch.cat((outputs, output), dim=0)
            indexs = torch.cat((indexs, index))

            prob = F.softmax(output, dim=1)
            conf, pred = prob.max(1)

            preds_mem = torch.cat((preds_mem, pred))

            targets = np.append(targets, label.cpu().numpy())
            preds = np.append(preds, pred.cpu().numpy())
            confs = np.append(confs, conf.cpu().numpy())

    targets = targets.astype(int)
    cls_num = args.num_classes
    preds = preds.astype(int)

    # 渐进式学习阈值计算
    pls_thres = [1] * cls_num
    duration = min(1, int(args.kdur * (epoch/args.epochs) * 10)/10)
    for i in range(cls_num):
        conf_i = np.sort(confs[preds == i])
        if len(conf_i)>0:
            c_i = conf_i[-max(int(len(conf_i)*duration), 1)]
            pls_thres[i] = max(0.9, c_i)

    pls_thres = np.array(pls_thres)
    preds_confs_mem = preds_mem.clone().cpu().numpy()

    # 根据置信度阈值更新记忆库标签
    preds_confs_mem[-len(preds):] = (confs >= pls_thres[preds]) * preds + (confs < pls_thres[preds]) * -1
    memory.update(indexs.long(), feats.cpu().detach(), torch.tensor(preds_confs_mem))

    # 计算已见类和未见类的mask
    seen_mask = targets < labeled_num
    unseen_mask = ~seen_mask
    overall_acc = cluster_acc(preds, targets)  # 总准确率
    seen_acc = accuracy(preds[seen_mask], targets[seen_mask])  # 已见类准确率
    unseen_acc = cluster_acc(preds[unseen_mask], targets[unseen_mask])  # 未见类准确率
    unseen_nmi = metrics.normalized_mutual_info_score(targets[unseen_mask], preds[unseen_mask])  # 未见类NMI
    mean_uncert = 1 - np.mean(confs)  # 平均不确定性

    # 写入TensorBoard
    tf_writer.add_scalar('acc/overall', overall_acc, epoch)
    tf_writer.add_scalar('acc/seen', seen_acc, epoch)
    tf_writer.add_scalar('acc/unseen', unseen_acc, epoch)
    tf_writer.add_scalar('nmi/unseen', unseen_nmi, epoch)
    tf_writer.add_scalar('uncert/test', mean_uncert, epoch)
    print('{} epochs, [validate] overall acc {:.4f}, seen acc {:.4f}, unseen acc {:.4f}'.format(epoch, overall_acc,
                                                                                                  seen_acc, unseen_acc))
    return mean_uncert



# 测试函数，评估模型在测试集上的表现
def test(args, model, mlp, labeled_num, device, test_loader, logger, logger_en=False):
    model.eval()
    mlp.eval()
    preds = np.array([])
    targets = np.array([])

    with torch.no_grad():
        for batch_idx, (x, label, _) in enumerate(test_loader):
            x, label = x.to(device), label.to(device)
            output, feat = model(x)
            prob = F.softmax(output, dim=1)
            conf, pred = prob.max(1)

            targets = np.append(targets, label.cpu().numpy())
            preds = np.append(preds, pred.cpu().numpy())

    targets = targets.astype(int)
    preds = preds.astype(int)

    seen_mask = targets < labeled_num
    unseen_mask = ~seen_mask
    overall_acc = cluster_acc(preds, targets)
    seen_acc = accuracy(preds[seen_mask], targets[seen_mask])
    unseen_acc = cluster_acc(preds[unseen_mask], targets[unseen_mask])
    unseen_nmi = metrics.normalized_mutual_info_score(targets[unseen_mask], preds[unseen_mask])

    print('During test time, Test overall acc {:.4f}, seen acc {:.4f}, unseen acc {:.4f}'.format(overall_acc,
                                                                                                 seen_acc, unseen_acc))

    # 可选：记录日志
    if logger_en:
        logger.info(
            'Dataset: {}, Note: {}, Test overall acc {:.4f}, seen acc {:.4f}, unseen acc {:.4f}'.format(args.dataset,
                                                                                                        args.name,
                                                                                                        overall_acc,
                                                                                                        seen_acc,
                                                                                                        unseen_acc))




# 加载断点恢复模型参数
def load_resume(model, ema_model, optimizer, mlp, ema_mlp, epoch, args):
    ema_model.load_state_dict(torch.load('./checkpoints/' + str(epoch) + args.name + '_ema_model_' + args.dataset + '.pth.tar'))
    model.load_state_dict(torch.load('./checkpoints/' + str(epoch) + args.name + '_model_' + args.dataset + '.pth.tar'))
    optimizer.load_state_dict(torch.load('./checkpoints/' + str(epoch) + args.name + '_model_optimizer' + args.dataset + '.pth.tar'))
    ema_mlp.load_state_dict(torch.load('./checkpoints/' + str(epoch) + args.name + '_ema_mlp_' + args.dataset + '.pth.tar'))
    mlp.load_state_dict(torch.load('./checkpoints/' + str(epoch) + args.name + '_mlp_' + args.dataset + '.pth.tar'))
    return model, ema_model, optimizer, mlp, ema_mlp


# 主函数，负责参数解析、模型初始化、训练与验证流程
def main(logger):
        # 采样各loader前5个样本，输出原始图像路径和映射后标签
        def print_sample_info(loader, loader_name):
            print(f"\n[{loader_name}] 前5个batch原始数据：")
            dataset = loader.dataset
            for i, batch in enumerate(loader):
                print(f"  batch {i+1}: {batch}")
                # 输出额外信息
                if hasattr(dataset, 'data_raw'):
                    # train_label/unlabel: batch[2]=target, batch[3]=index
                    if isinstance(batch, (list, tuple)) and len(batch) >= 4:
                        indices = batch[3].cpu().numpy() if hasattr(batch[3], 'cpu') else batch[3]
                        targets = batch[2].cpu().numpy() if hasattr(batch[2], 'cpu') else batch[2]
                    else:
                        indices = batch[-1].cpu().numpy() if hasattr(batch[-1], 'cpu') else batch[-1]
                        targets = batch[-2].cpu().numpy() if hasattr(batch[-2], 'cpu') else batch[-2]
                    for j in range(min(5, len(indices))):
                        idx = indices[j]
                        mapped_label = targets[j]
                        raw_path = dataset.data_raw[idx]
                        print(f"    样本{j+1}: 路径: {raw_path}, 映射后标签: {mapped_label}")
                else:
                    print("    (不支持的数据集类型)")
                if i >= 4:
                    break

        print_sample_info(train_label_loader, 'train_label_loader')
        print_sample_info(train_unlabel_loader, 'train_unlabel_loader')
        print_sample_info(val_loader, 'val_loader')
        print_sample_info(val_l_loader, 'val_l_loader')
        print_sample_info(test_loader, 'test_loader')
    parser = argparse.ArgumentParser(description='orca')
    # 解析命令行参数
    # parser.add_argument('--milestones', nargs='+', type=int, default=[140, 180])
    parser.add_argument('--milestones', nargs='+', type=int, default=[170])
    parser.add_argument('--dataset', default='cifar100', help='dataset setting')
    parser.add_argument('--labeled-num', default=50, type=int)
    parser.add_argument('--labeled-ratio', default=0.5, type=float)
    parser.add_argument('--weight_decay', type=float, default=5e-4)
    parser.add_argument('--seed', type=int, default=1, metavar='S', help='random seed (default: 1)')
    parser.add_argument('--datseed', type=int, default=0, metavar='S', help='random data seed (default: 0)')
    parser.add_argument('--name', type=str, default='debug')
    parser.add_argument('--exp_root', type=str, default='./results/')
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('-b', '--batch-size', default=16, type=int,
                        metavar='N',
                        help='mini-batch size') # 原来是512
    parser.add_argument('--default', action='store_true')
    # 新增：自定义已知/未知类别和自定义标注样本数
    parser.add_argument('--known-classes', nargs='+', type=int, default=None, help='list of known (labeled) class indices, e.g. 0 1 3 4 5 6')
    parser.add_argument('--unknown-classes', nargs='+', type=int, default=None, help='list of unknown (unlabeled) class indices, e.g. 2')
    parser.add_argument('--custom-labeled-num', type=int, default=None, help='custom total labeled samples, split evenly among known classes; disables labeled-ratio')
    # 下面是各类超参数
    parser.add_argument('--weight_entropy', default=2.0, type=float, help='the hyperparameter $\\lambda_{ent}$ in the paper')
    parser.add_argument('--weight_p_to_p', default=1.0, type=float, help='the hyperparameter $\\lambda_p$ in the paper')
    parser.add_argument('--weight_f_to_f', default=2.0, type=float, help='the hyperparameter $\\lambda_f$ in the paper')
    parser.add_argument('--weight_p_to_f', default=1.0, type=float, help='the hyperparameter $\\lambda_{p\\to f}$ in the paper')
    parser.add_argument('--weight_f_to_p', default=1.0, type=float, help='the hyperparameter $\\lambda_{f\\to p}$ in the paper')
    parser.add_argument('--kdur', default=1., type=float, help='the hyperparameter controlling the speed, in the paper, delta t = epochs / (kdur * 10)')
    parser.add_argument('--resume', default=-1, type=int)
    parser.add_argument('--no_pretrained', action='store_true')
    args = parser.parse_args()
    args.cuda = torch.cuda.is_available()
    device = torch.device("cuda" if args.cuda else "cpu")
    # 设置随机种子，保证实验可复现
    random.seed(args.seed)
    np.random.seed(args.seed)
    if args.cuda:
        torch.cuda.manual_seed_all(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # torch.backends.cudnn.enabled = False
    args.default = False
    args.mb = 0.3  # margin参数
    # 根据数据集设置默认参数
    if args.default:
        if args.dataset == 'cifar100':
            args.labeled_num, args.weight_decay, args.weight_entropy = 50, 5e-4, 2
            if not args.no_pretrained:
                args.milestones, args.epochs = [450], 450
            else:
                args.milestones, args.epochs = [1200], 1200
        elif args.dataset == 'cifar10':
            args.labeled_num, args.weight_decay, args.weight_entropy, args.weight_p_to_p, weight_f_to_f = 5, 5e-4, 5, 0.25, 2.5
            args.kdur = 1.5
            if not args.no_pretrained:
                args.milestones, args.epochs = [450], 450
            else:
                args.milestones, args.epochs = [1200], 1200
        elif args.dataset == 'imagenet100':
            args.no_pretrained = False
            args.kdur = 3
            args.labeled_num, args.milestones, args.epochs, args.weight_decay, args.weight_entropy = 50, [230], 230, 1e-4, 2
        elif args.dataset == 'rafdb':
            args.kdur = 1.0
            args.labeled_num, args.milestones, args.epochs, args.weight_decay, args.weight_entropy = 7, [100], 100, 5e-4, 2  # 修改了: RAF-DB 默认设置，7 类，100 epochs

    # 创建实验结果保存目录
    args.savedir = os.path.join(args.exp_root, args.name)
    if not os.path.exists(args.savedir):
        os.makedirs(args.savedir)

    # 初始化数据集划分，传递自定义类别参数
    train_label_loader, train_unlabel_loader, val_loader, val_l_loader, test_loader = getdataset(
        args,
        known_classes=args.known_classes,
        unknown_classes=args.unknown_classes,
        custom_labeled_num=args.custom_labeled_num
    )

    # 输出标签映射信息，便于检查
    # 只取train_label_loader.dataset（GenericDataset）
    label_map = getattr(train_label_loader.dataset, 'label_map', None)
    inv_label_map = getattr(train_label_loader.dataset, 'inv_label_map', None)
    if label_map is not None and inv_label_map is not None:
        print("\n标签映射信息如下：")
        print("原始类别 -> 新类别 (映射后索引):")
        for k, v in label_map.items():
            print(f"  原始类别 {k} -> 新类别 {v}")
        print("新类别 -> 原始类别:")
        for k, v in inv_label_map.items():
            print(f"  新类别 {k} -> 原始类别 {v}")
        print("请确认映射关系与预期一致，避免标签错乱。\n")

    N = len(train_unlabel_loader.dataset.data_raw)  # 无标签样本总数
    # 初始化模型
    model, ema_model, mlp, ema_mlp = getmodels(args)

    # 设置优化器
    optimizer = optim.SGD([{'params': model.parameters()}, {'params': mlp.parameters()}], lr=1e-1,
                          weight_decay=args.weight_decay, momentum=0.9)
    scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=args.milestones, gamma=0.1)

    ema_optimizer = WeightEMA(args, model, ema_model, mlp, ema_mlp)  # EMA优化器

    tf_writer = SummaryWriter(log_dir=args.savedir)  # TensorBoard记录器
    memory = MemoryBank(N=N, c=args.feat_channel, cls_num=args.num_classes)  # 记忆库

    # 如果需要断点恢复，加载模型参数
    if args.resume>0:
        model, ema_model, optimizer, mlp, ema_mlp = load_resume(model, ema_model, optimizer,
                                                                mlp, ema_mlp, args.resume, args)

    # 训练主循环
    for epoch in range(args.resume+1, args.epochs):
        # 验证并分配伪标签
        # mean_uncert 平均不确定性
        mean_uncert = validate(args, model, ema_model, ema_mlp, args.labeled_num, device, val_loader,
                               val_l_loader, epoch, tf_writer, memory)
        # 全数据集邻居搜索，更新记忆库
        load_neighbor(args, memory, train_label_loader, train_unlabel_loader, epoch / args.epochs)

        # 训练一个epoch
        loss_avg = train(args, model, device, train_label_loader, train_unlabel_loader,
                         optimizer, mean_uncert, epoch, tf_writer, mlp, ema_optimizer, ema_model, memory)
        scheduler.step()

        # 最后一个epoch保存模型
        if epoch == args.epochs - 1:
            torch.save(ema_model.state_dict(), './checkpoints/' + args.name + '_ema_model_' + args.dataset + '.pth.tar')
            torch.save(optimizer.state_dict(),
                       './checkpoints/' + args.name + '_model_optimizer' + args.dataset + '.pth.tar')
            torch.save(model.state_dict(), './checkpoints/' + args.name + '_model_' + args.dataset + '.pth.tar')
            torch.save(ema_mlp.state_dict(), './checkpoints/' + args.name + '_ema_mlp_' + args.dataset + '.pth.tar')
            torch.save(mlp.state_dict(), './checkpoints/' + args.name + '_mlp_' + args.dataset + '.pth.tar')

    # 最后在验证集上测试
    test(args, ema_model, mlp, args.labeled_num, device, val_loader, logger, logger_en=True)


# 程序入口
if __name__ == '__main__':
    main(logger)
