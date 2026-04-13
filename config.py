
"""
config.py
~~~~~~~~~
这个文件专门负责“集中管理超参数”。

你后续只需要改这里，就能影响整个项目：
- 数据路径
- 模型结构参数
- 训练参数
- LightGBM 参数
- 输出目录

这样做的好处是：
1. main.py 会非常干净；
2. 后续你想做 LSTM / CNN / CNN-LG 对比实验时，不会到处改数字；
3. 写论文时，也方便你统一整理“实验参数设置”。
"""

from dataclasses import dataclass, field
from pathlib import Path
import torch


@dataclass
class Config:
    # =========================
    # 1. 路径相关
    # =========================
    # 这里默认使用你项目中的原始数据路径。
    # 如果你之后把数据换成新的 csv，只改这里即可。
    data_path: str = "data/raw/data.csv"

    # 输出目录：模型、图像、日志等都会保存到这里
    checkpoint_dir: str = "checkpoints"
    result_dir: str = "results"

    # =========================
    # 2. 数据字段相关
    # =========================
    # SGCC 常见字段
    id_col: str = "CONS_NO"
    label_col: str = "FLAG"

    # =========================
    # 3. 数据预处理相关
    # =========================
    # 允许样本最大缺失率；超过这个比例就删除该样本
    missing_threshold: float = 0.80

    # 是否执行 3σ 离群值修复
    use_outlier_repair: bool = False

    # 按论文思路，将日数据整理为“周矩阵”
    # SGCC 原始公开数据通常是 1035 天，论文中使用 147×7 的输入
    days_per_week: int = 7
    target_weeks: int = 147

    # 数据集划分比例
    train_ratio: float = 0.70
    val_ratio: float = 0.10
    test_ratio: float = 0.20

    random_state: int = 42

    # 低信息过滤容易误删真实异常，默认关闭
    use_low_information_filter: bool = False
    # 加权采样会增加每个 batch 的波动，默认关闭以换取更平稳的训练
    use_weighted_sampler: bool = False
    # 用损失函数类别权重处理不平衡，通常比采样更稳定
    use_class_weight_loss: bool = True

    # =========================
    # 4. CNN 特征提取器参数
    # =========================
    # 卷积结构尽量贴近论文图 4 / 表 1：
    # Conv(3x3) -> Pool(3x3) -> Conv(3x3) -> Pool(2x2) -> FC(64)
    in_channels: int = 1
    conv_channels: int = 16
    conv_kernel_size: int = 3

    # 注意：为了复现论文中的尺寸变化：
    # 147×7 -> 池化后约 49×2 -> 再池化后约 24×1
    pool1_kernel_size: int = 3
    pool1_stride: int = 3
    pool1_padding: int = 1

    pool2_kernel_size: int = 2
    pool2_stride: int = 2
    pool2_padding: int = 1

    fc_dim: int = 64
    num_classes: int = 2
    dropout: float = 0.20

    # =========================
    # 5. CNN 预训练参数
    # =========================
    batch_size: int = 128
    cnn_epochs: int = 80
    cnn_lr: float = 3e-3
    weight_decay: float = 5e-4
    early_stop_patience: int = 20
    grad_clip_norm: float = 1.0
    lr_scheduler_patience: int = 3
    lr_scheduler_factor: float = 0.5
    min_lr: float = 1e-5

    # =========================
    # 6. LightGBM 参数
    # =========================
    # 尽量贴近论文表 1：
    # num_leaves = 25, max_depth = 5, learning_rate = 0.1
    lgbm_params: dict = field(default_factory=lambda: {
        "objective": "binary",
        "n_estimators": 500,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "max_depth": 6,
        "min_child_samples": 30,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.2,
        "reg_lambda": 0.5,
        "random_state": 42,
        "class_weight": "balanced",
        "verbosity": -1,
        "n_jobs": 1,
    })

    # =========================
    # 7. 运行设备
    # =========================
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    def make_dirs(self):
        """创建输出目录。"""
        Path(self.checkpoint_dir).mkdir(parents=True, exist_ok=True)
        Path(self.result_dir).mkdir(parents=True, exist_ok=True)


config = Config()
