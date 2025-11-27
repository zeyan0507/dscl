# 双空间对比学习用于开放世界半监督分类
Pytorch 实现论文 “Dual-Space Contrastive Learning for Open-World Semi-Supervised Classification”（TNNLS 2025 接收）。
_________________

**依赖项**

要启动此项目，你需要安装一些包。我们的实现基于 [PyTorch](https://pytorch.org/)。我们建议使用 `conda` 创建环境并安装依赖，所有依赖项列在 `./requirements.txt` 中。

**使用方法**

**数据集和预训练参数准备**

- 数据准备与 ORCA 相同（参见 ORCA 仓库）。对于 `cifar100` 和 `cifar10`，数据将会自动下载，不需要额外配置。对于 `Imagenet100`，你需要先下载 ImageNet 数据集，然后通过 `gen_imagenet_list.py` 生成相应的拆分列表。
- 我们使用 SimCLR 进行预训练。论文中使用的权重可以从此链接下载： https://drive.google.com/file/d/19tvqJYjqyo9rktr3ULTp_E33IqqPew0D/view?usp=sharing
- 预训练的检查点会保存在 `./pretrained/`，数据集将保存在 `./datasets/`。这些设置与 ORCA 一致。
- **你还需要在工程根目录下新建一个名为 `./checkpoints/` 的空文件夹来存放模型参数。**

**快速开始**

- 在特定数据集上训练时，可以将参数 `dataset` 配置为 `cifar10`, `cifar100`, `imagenet100` 之一。注意像 `labeled-num` 和 `labeled-ratio` 之类的其他参数在代码中有固定设置。如果你想修改，请参考代码。
- 我们的代码会根据 `CUDA_VISIBLE_DEVICES` 指定的设备数量自动选择使用单 GPU 还是多 GPU。
- 例如，在 GPU 0 上以 50 个标注样本和 0.5 标注比例在 CIFAR-100 上训练，可以运行以下命令：
```bash
export CUDA_VISIBLE_DEVICES=0
python train.py --dataset cifar100 --labeled-num 50 --labeled-ratio 0.5 --name 'cifar100_experiment'
```

**许可**

我们使用 MIT 许可证。详情见 `LICENSE` 文件。

**联系方式**

如有问题，可在 issue 区提问或发送邮件到 `1120220290@mail.nankai.edu.cn`。很高兴与你讨论！
# Dual-Space Contrastive Learning for Open-World Semi-Supervised Classification
Pytorch implement of "Dual-Space Contrastive Learning for Open-World Semi-Supervised Classification" in TNNLS 2025 (Accepted). 
_________________



## Dependencies

To start up, you need to install some packages. Our implementation is based on [PyTorch](https://pytorch.org/). We recommend using `conda` to create the environment and install dependencies and all the requirements are listed in `./requirements.txt`.



## Usage


**Preparation for Dataset and Pretrained Parameters**


- The data preparation is the same as ORCA [link](https://github.com/snap-stanford/orca). For cifar100 and cifar10, they will be downloaded automantically and you don't need to configure the dataset. For the Imagenet100, you need to download the ImageNet dataset first and then generate corresponding splitting lists via ```gen_imagenet_list.py``` .
- For We use SimCLR for pretraining. The weights used in our paper can be downloaded in this [link](https://drive.google.com/file/d/19tvqJYjqyo9rktr3ULTp_E33IqqPew0D/view?usp=sharing).
- The pretrained checkpoints will be saved in ```./pretrained/``` while the datasets will be saved in ```./datasets/```. These settings are the same with the ORCA [link](https://github.com/snap-stanford/orca).
- **You also need to create a empty folder name ```./checkpoints/''' under the root path to store the parameters of the model.**

**Get Started**

- For training on a certain dataset, you can config the argument `dataset` as one of `cifar10,cifar100,imagenet100`. Note that the other argument like `labeled-num` and `labeled-ratio` are fixed in the code. If you want to config it, please refer to the code. 

- Our code automatically selects whether to run on a single GPU or multiple GPUs based on the number of devices specified in CUDA_VISIBLE_DEVICES.

- For example, to train on CIFAR-100 with 50 labeled samples and 0.5 labeled ratio on GPU 0, you can run the following command:
```bash
export CUDA_VISIBLE_DEVICES=0
python train.py --dataset cifar100 --labeled-num 50 --labeled-ratio 0.5 --name 'cifar100_experiment'
python train.py --dataset rafdb --labeled-num 5 --labeled-ratio 0.5 --name 'rafdb_exp_1'
```



## License

We use the MIT License. Details see the LICENSE file.



## Contact Us

If you have any questions, you can turn to the issue block or send emails to [1120220290@mail.nankai.edu.cn](mailto:1120220290@mail.nankai.edu.cn). Glad to have a discussion with you!
