"""
================================================================================
PyTorch PPO (Proximal Policy Optimization) 智能体 - CartPole 环境
================================================================================

PPO 算法概述:
-------------
PPO 是一种策略梯度算法，由 OpenAI 在 2017 年提出。它通过限制策略更新的幅度来
保证训练的稳定性，同时保持较高的样本效率。

核心思想:
1. Actor-Critic 架构: 策略网络 π(a|s) 输出动作概率，值网络 V(s) 估计状态价值
2. GAE (广义优势估计): 平衡偏差与方差，提供更稳定的优势函数估计
3. PPO-Clip: 通过裁剪概率比率，限制策略更新幅度，避免过大更新导致性能崩溃

算法流程:
---------
1. 收集经验: 使用当前策略与环境交互，收集 (s, a, r, s', done) 元组
2. 计算优势: 使用 GAE 计算每个时间步的优势估计 A_t
3. 多轮更新: 对收集的数据进行多个 epoch 的小批量梯度下降
4. 裁剪损失: 使用 PPO-Clip 目标函数，限制策略变化幅度

关键公式:
---------
- TD 残差: δ_t = r_t + γ·V(s_{t+1}) - V(s_t)
- GAE: A_t = Σ_{l=0}^{∞} (γλ)^l · δ_{t+l}
- PPO 目标: L^{CLIP}(θ) = E[min(r_t(θ)·A_t, clip(r_t(θ), 1-ε, 1+ε)·A_t)]
  其中 r_t(θ) = π_θ(a_t|s_t) / π_{θ_old}(a_t|s_t) 是概率比率

文件结构:
---------
- PolicyNet: 策略网络，输出动作的概率分布
- ValueNet: 值网络，估计状态价值
- PPOConfig: 超参数配置类
- PPOSolver: PPO 智能体主类，实现完整的 PPO 算法

API 兼容性:
-----------
与 DQN 接口保持一致，可在 train.py 中直接切换算法:
- act(state, evaluation_mode): 选择动作
- step(s, a, r, s', done): 存储经验并触发学习
- save(path) / load(path): 模型持久化

阅读建议:
---------
1. 先看 PPOConfig 了解可调节的超参数
2. 再看 PPOSolver.__init__ 了解整体结构
3. act() 展示动作选择逻辑
4. step() → learn() → _compute_gae() 展示完整训练流程

参考文献:
---------
- Schulman et al. "Proximal Policy Optimization Algorithms" (2017)
- Schulman et al. "High-Dimensional Continuous Control Using GAE" (2015)
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import LambdaLR
from typing import List, Tuple, Dict, Dict


# ================================================================================
# 默认超参数配置
# ================================================================================
# 这些参数经过调优，适用于 CartPole-v1 环境

# γ (gamma): 折扣因子，控制对未来奖励的重视程度
# - 接近 1: 更重视长期回报
# - 接近 0: 更重视即时奖励
# - CartPole 需要平衡长期稳定性，使用 0.99
GAMMA = 0.99

# λ (lambda): GAE 的平滑系数，平衡偏差与方差
# - λ=0: 退化为单步 TD，低方差但高偏差
# - λ=1: 等价于蒙特卡洛，低偏差但高方差
# - λ=0.95: 经典设置，在偏差和方差之间取得良好平衡
GAE_LAMBDA = 0.95

# 学习率: Adam 优化器的步长
# - 太大: 训练不稳定，可能发散
# - 太小: 收敛缓慢
# - 0.0005 是 PPO 的常用设置
LR = 0.0005

# ε (epsilon): PPO 裁剪阈值，限制策略更新幅度
# - 概率比率 r(θ) 被裁剪到 [1-ε, 1+ε] 范围内
# - 较小值(0.1-0.2): 更保守的更新，更稳定
# - 较大值(0.3+): 更激进的更新，可能不稳定
CLIP_RATIO = 0.15

# 每次 PPO 更新的训练轮数
# - 更多轮次: 更充分利用数据，但可能过拟合
# - 较少轮次: 更接近在线学习，但样本效率低
EPOCHS_PER_UPDATE = 10

# 小批量大小: 每次梯度更新使用的样本数
# - 较大: 梯度估计更稳定，但内存占用高
# - 较小: 更多更新次数，但梯度噪声大
BATCH_SIZE = 64

# Rollout 长度: 触发一次 PPO 更新需要收集的步数
ROLLOUT_LENGTH = 256

# 值函数损失系数: 控制值网络损失在总损失中的权重
# - 典型值 0.5-1.0
VALUE_LOSS_COEF = 0.5

# 熵系数: 鼓励策略探索，防止过早收敛到次优策略
# - 较大: 更多探索，策略更随机
# - 较小: 更少探索，策略更确定
# - 对于简单任务，0.01-0.02 通常足够
ENTROPY_COEF = 0.02


class PolicyNet(nn.Module):
    """
    策略网络 (Actor) π(a|s)
    ========================
    
    功能: 给定状态，输出每个动作的概率分布
    
    网络结构:
    ---------
    输入层:  obs_dim 维状态向量 (CartPole: 4维 = [位置, 速度, 角度, 角速度])
       ↓
    隐藏层1: 64 神经元 + Tanh 激活
       ↓
    隐藏层2: 64 神经元 + Tanh 激活  
       ↓
    输出层:  act_dim 维 logits (CartPole: 2维 = [左, 右])
    
    为什么使用 Tanh 而不是 ReLU?
    - Tanh 输出范围 [-1, 1]，有助于稳定梯度
    - 在强化学习中，Tanh 通常比 ReLU 表现更好
    - ReLU 的"死神经元"问题在 RL 中更严重
    
    关于正交初始化:
    - 正交初始化能保持梯度的方差，避免梯度消失/爆炸
    - gain=√2 是 Tanh 激活函数的推荐值
    - 对于 RL 任务，正交初始化通常优于 Xavier/He 初始化
    """
    
    def __init__(self, obs_dim: int, act_dim: int):
        """
        初始化策略网络。
        
        参数:
            obs_dim: 观察空间维度 (CartPole: 4)
            act_dim: 动作空间维度 (CartPole: 2)
        """
        super().__init__()
        
        # 构建前馈神经网络
        # Sequential 将多个层按顺序组合
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 64),   # 输入层 → 隐藏层1
            nn.Tanh(),                 # 激活函数
            nn.Linear(64, 64),         # 隐藏层1 → 隐藏层2
            nn.Tanh(),                 # 激活函数
            nn.Linear(64, act_dim),    # 隐藏层2 → 输出层 (logits)
        )
        
        # 正交初始化 (Orthogonal Initialization)
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                # 权重使用正交矩阵初始化，gain 控制初始值的尺度
                nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
                # 偏置初始化为 0
                nn.init.constant_(layer.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播: 计算动作的 logits (未归一化的对数概率)。
        
        参数:
            x: 状态张量，形状 [batch_size, obs_dim]
            
        返回:
            logits: 动作 logits，形状 [batch_size, act_dim]
            
        注意:
            - logits 不是概率！需要 softmax 转换
            - 使用 logits 而非概率可以提高数值稳定性
        """
        return self.net(x)

    def sample_action(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        从策略分布中采样动作 (用于训练时的探索)。
        
        参数:
            x: 状态张量，形状 [batch_size, obs_dim]
            
        返回:
            actions: 采样的动作，形状 [batch_size]
            log_probs: 动作的对数概率 log π(a|s)，形状 [batch_size]
            entropy: 策略熵的均值 (标量)，用于鼓励探索
            
        采样过程:
        1. 计算 logits
        2. softmax 转换为概率分布
        3. 创建 Categorical 分布对象
        4. 从分布中采样动作
        5. 计算采样动作的 log_prob 和分布的熵
        """
        # 1. 获取 logits
        logits = self.forward(x)
        
        # 2. 转换为概率分布 (softmax 确保和为1)
        probs = torch.softmax(logits, dim=-1)
        
        # 3. 创建离散分布对象
        # Categorical 分布用于离散动作空间
        dist = torch.distributions.Categorical(probs)
        
        # 4. 从分布中采样动作
        # 这是随机策略的核心：动作是根据概率采样的，而非确定性选择
        actions = dist.sample()
        
        # 5. 计算对数概率 (PPO 损失需要)
        log_probs = dist.log_prob(actions)
        
        # 6. 计算熵 (衡量策略的随机性)
        # 熵越高 = 策略越随机 = 探索越多
        # 熵越低 = 策略越确定 = 利用越多
        entropy = dist.entropy().mean()
        
        return actions, log_probs, entropy

    def evaluate(self, x: torch.Tensor, actions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        评估给定动作的概率 (用于 PPO 损失计算)。
        
        与 sample_action 的区别:
        - sample_action: 采样新动作 (用于收集数据)
        - evaluate: 评估旧动作在当前策略下的概率 (用于计算概率比率)
        
        参数:
            x: 状态张量，形状 [batch_size, obs_dim]
            actions: 已执行的动作，形状 [batch_size]
            
        返回:
            log_probs: 动作的对数概率，形状 [batch_size]
            entropy: 策略熵的均值 (标量)
        """
        logits = self.forward(x)
        probs = torch.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs)
        
        # 计算指定动作的 log_prob (而非采样新动作)
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy().mean()
        
        return log_probs, entropy


class ValueNet(nn.Module):
    """
    值函数网络 (Critic) V(s)
    ========================
    
    功能: 估计给定状态的期望累积回报 (状态价值)
    
    V(s) = E[R_t | s_t = s] = E[Σ_{k=0}^{∞} γ^k · r_{t+k} | s_t = s]
    
    在 Actor-Critic 中的作用:
    --------------------------
    1. 计算优势函数: A(s,a) = Q(s,a) - V(s) ≈ r + γV(s') - V(s)
       - 优势函数表示某动作比"平均动作"好多少
       - 正优势 = 好于预期，应该增加该动作的概率
       - 负优势 = 差于预期，应该减少该动作的概率
    
    2. 作为基线减少方差:
       - 直接使用回报 R_t 训练策略梯度方差很大
       - 减去基线 V(s) 后方差大大降低，但期望不变
    
    网络结构:
    ---------
    输入层:  obs_dim 维状态向量
       ↓
    隐藏层1: 64 神经元 + Tanh 激活
       ↓
    隐藏层2: 64 神经元 + Tanh 激活
       ↓
    输出层:  1 维标量 (状态价值)
    
    初始化说明:
    - 值网络使用 gain=1.0 (比策略网络小)
    - 这是因为值函数输出应该从较小的值开始，逐渐学习正确的价值
    """
    
    def __init__(self, obs_dim: int):
        """
        初始化值函数网络。
        
        参数:
            obs_dim: 观察空间维度 (CartPole: 4)
        """
        super().__init__()
        
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 64),   # 输入层 → 隐藏层1
            nn.Tanh(),                 # 激活函数
            nn.Linear(64, 64),         # 隐藏层1 → 隐藏层2
            nn.Tanh(),                 # 激活函数
            nn.Linear(64, 1),          # 隐藏层2 → 输出层 (单个标量)
        )
        
        # 正交初始化，但 gain=1.0 (比策略网络的 √2 小)
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, gain=1.0)
                nn.init.constant_(layer.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播: 估计状态价值。
        
        参数:
            x: 状态张量，形状 [batch_size, obs_dim]
            
        返回:
            values: 状态价值，形状 [batch_size]
            
        注意:
            - squeeze(-1) 将 [B, 1] 压缩为 [B]，方便后续计算
        """
        return self.net(x).squeeze(-1)  # [B, 1] → [B]


@dataclass
class PPOConfig:
    """
    PPO 超参数配置类
    ================
    
    使用 dataclass 装饰器，自动生成 __init__ 和其他方法。
    所有参数都有默认值，可以直接使用 PPOConfig() 或按需覆盖。
    
    使用示例:
    ---------
    # 使用默认配置
    cfg = PPOConfig()
    
    # 自定义部分参数
    cfg = PPOConfig(lr=0.001, clip_ratio=0.2)
    
    # 传入智能体
    agent = PPOSolver(obs_dim, act_dim, cfg=cfg)
    
    参数分类:
    ---------
    1. 基础 RL 参数: gamma, gae_lambda
    2. 优化参数: lr, epochs_per_update, batch_size
    3. PPO 特有参数: clip_ratio, rollout_length
    4. 稳定性参数: value_loss_coef, entropy_coef, max_grad_norm
    5. 创新功能: adaptive_entropy, lr_scheduler
    """
    
    # ==================== 基础 RL 参数 ====================
    
    # 折扣因子 γ: 控制对未来奖励的重视程度
    # 范围 [0, 1]，越接近 1 越重视长期回报
    gamma: float = GAMMA
    
    # GAE 的 λ 系数: 平衡 TD 偏差与蒙特卡洛方差
    # λ=0 纯 TD(高偏差低方差)，λ=1 蒙特卡洛(低偏差高方差)
    gae_lambda: float = GAE_LAMBDA
    
    # ==================== 优化参数 ====================
    
    # Adam 优化器学习率
    lr: float = LR
    
    # PPO 裁剪阈值 ε: 限制策略更新幅度
    # 概率比率被裁剪到 [1-ε, 1+ε]
    clip_ratio: float = CLIP_RATIO
    
    # 每次更新的训练轮数: 对同一批数据训练多少次
    epochs_per_update: int = EPOCHS_PER_UPDATE
    
    # 小批量大小: 每次梯度更新使用的样本数
    batch_size: int = BATCH_SIZE
    
    # Rollout 长度: 收集多少步后触发一次 PPO 更新
    rollout_length: int = ROLLOUT_LENGTH
    
    # ==================== 损失函数权重 ====================
    
    # 值函数损失系数: 控制 Critic 损失在总损失中的权重
    value_loss_coef: float = VALUE_LOSS_COEF
    
    # 熵系数: 鼓励探索，防止策略过早收敛
    entropy_coef: float = ENTROPY_COEF
    
    # ==================== 创新功能配置 ====================
    
    # 是否启用学习率衰减调度器
    # - True: 随训练进行逐渐降低学习率
    # - False: 保持恒定学习率 (推荐用于 CartPole)
    use_lr_scheduler: bool = False
    
    # LR 衰减率: 每次更新后 lr = lr * decay_rate
    lr_decay_rate: float = 0.99
    
    # 是否标准化优势函数: (A - mean) / std
    # 标准化可以稳定训练，几乎总是建议开启
    normalize_advantage: bool = True
    
    # 奖励缩放因子: r_scaled = r * reward_scaling
    # 用于处理奖励尺度过大或过小的情况
    reward_scaling: float = 1.0
    
    # 梯度裁剪阈值: 防止梯度爆炸
    # 如果梯度范数超过此值，会被缩放
    max_grad_norm: float = 0.5
    
    # 是否监控 KL 散度 (仅记录，不早停)
    # KL 散度衡量新旧策略的差异
    track_kl: bool = True
    
    # ==================== 自适应熵系数配置 ====================
    # 
    # 自适应熵系数的设计思路:
    # - 训练初期: 高熵系数 → 鼓励探索 → 发现好的策略
    # - 训练后期: 低熵系数 → 减少探索 → 稳定利用已学到的策略
    #
    # 这类似于 DQN 中的 ε-greedy 探索策略
    
    # 是否启用自适应熵系数
    adaptive_entropy: bool = True
    
    # 初始熵系数 (训练开始时)
    entropy_start: float = 0.06
    
    # 最终熵系数 (衰减完成后)
    entropy_end: float = 0.0
    
    # 熵系数衰减的 episode 数
    # 在这么多 episode 内线性衰减
    entropy_decay_episodes: int = 400
    
    # 总训练 episode 数
    total_episodes: int = 500
    
    # ==================== 设备配置 ====================
    
    # 计算设备: "cuda" (GPU) 或 "cpu"
    # 自动检测 CUDA 可用性
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


class PPOSolver:
    """
    PPO (Proximal Policy Optimization) 智能体
    ==========================================
    
    这是 PPO 算法的完整实现，包含策略网络、值网络、GAE 优势估计和 PPO-Clip 损失。
    
    PPO 算法核心思想:
    -----------------
    1. 收集经验: 使用当前策略与环境交互，收集一批 (s, a, r, s', done) 数据
    2. 计算优势: 使用 GAE 计算每个时间步的优势 A_t
    3. 多轮更新: 对同一批数据进行多个 epoch 的小批量 SGD
    4. 裁剪损失: 使用 PPO-Clip 限制策略更新幅度，保证稳定性
    
    为什么 PPO 有效?
    ----------------
    - 传统策略梯度: 一次更新可能导致策略剧烈变化，训练不稳定
    - PPO 解决方案: 通过裁剪概率比率，确保新策略不会偏离旧策略太远
    
    PPO-Clip 损失函数:
    ------------------
    L^{CLIP} = E[min(r_t * A_t, clip(r_t, 1-ε, 1+ε) * A_t)]
    
    其中:
    - r_t = π_new(a|s) / π_old(a|s) 是概率比率
    - A_t 是优势估计
    - ε 是裁剪阈值 (如 0.2)
    
    当 A_t > 0 (好动作):
    - 我们想增加 π_new(a|s)，即 r_t 增大
    - 但 clip 限制 r_t ≤ 1+ε，防止过度增加
    
    当 A_t < 0 (坏动作):
    - 我们想减少 π_new(a|s)，即 r_t 减小
    - 但 clip 限制 r_t ≥ 1-ε，防止过度减少
    
    类属性:
    -------
    - policy_net: 策略网络 (Actor)
    - value_net: 值函数网络 (Critic)
    - cfg: 超参数配置
    - 各种缓存和统计变量
    
    公共方法 (与 train.py 兼容的 API):
    ----------------------------------
    - act(state, evaluation_mode): 选择动作
    - step(s, a, r, s', done): 存储经验并可能触发学习
    - save(path): 保存模型
    - load(path): 加载模型
    """

    def __init__(self, observation_space: int, action_space: int, cfg: PPOConfig | None = None):
        """
        初始化 PPO 智能体。
        
        参数:
            observation_space: 观察空间维度 (CartPole: 4)
            action_space: 动作空间大小 (CartPole: 2)
            cfg: 超参数配置，None 则使用默认值
            
        初始化流程:
        1. 保存维度信息和配置
        2. 创建策略网络和值网络
        3. 创建优化器
        4. 初始化自适应熵系数
        5. (可选) 创建学习率调度器
        6. 初始化经验缓存和统计变量
        """
        # ==================== 基础配置 ====================
        self.obs_dim = observation_space  # 观察维度
        self.act_dim = action_space       # 动作数量
        self.cfg = cfg or PPOConfig()     # 使用提供的配置或默认配置

        # 设备选择: GPU 优先，否则 CPU
        self.device = torch.device(self.cfg.device)

        # ==================== 创建神经网络 ====================
        # 策略网络 (Actor): 输出动作概率分布
        self.policy_net = PolicyNet(self.obs_dim, self.act_dim).to(self.device)
        # 值函数网络 (Critic): 估计状态价值
        self.value_net = ValueNet(self.obs_dim).to(self.device)

        # ==================== 创建优化器 ====================
        # 策略网络和值网络使用独立的 Adam 优化器
        # 这允许它们以不同的速率学习
        self.policy_optim = optim.Adam(self.policy_net.parameters(), lr=self.cfg.lr)
        self.value_optim = optim.Adam(self.value_net.parameters(), lr=self.cfg.lr)

        # ==================== 自适应熵系数 ====================
        # 熵系数控制探索程度
        # 自适应版本: 随训练进行逐渐降低，从探索过渡到利用
        if self.cfg.adaptive_entropy:
            self.current_entropy_coef = self.cfg.entropy_start
        else:
            self.current_entropy_coef = self.cfg.entropy_coef
        self.episode_count = 0  # 内部 episode 计数器，用于熵衰减

        # ==================== 学习率调度器 ====================
        self.policy_scheduler = None
        self.value_scheduler = None
        if self.cfg.use_lr_scheduler:
            # 指数衰减: lr(t) = lr_0 * decay_rate^t
            # 每次 PPO 更新后调用 scheduler.step()
            self.policy_scheduler = LambdaLR(
                self.policy_optim,
                lr_lambda=lambda update: self.cfg.lr_decay_rate ** update
            )
            self.value_scheduler = LambdaLR(
                self.value_optim,
                lr_lambda=lambda update: self.cfg.lr_decay_rate ** update
            )

        # ==================== 训练统计追踪 ====================
        # 记录训练过程中的各项指标，用于监控和可视化
        self.training_stats: Dict[str, List[float]] = {
            'policy_loss': [],     # 策略损失
            'value_loss': [],      # 值函数损失
            'entropy': [],         # 策略熵
            'kl_divergence': [],   # KL 散度 (新旧策略差异)
            'grad_norm_policy': [],# 策略网络梯度范数
            'grad_norm_value': [], # 值网络梯度范数
            'learning_rate': []    # 当前学习率
        }

        # ==================== 经验缓存 ====================
        # PPO 使用 on-policy 学习，需要缓存一批经验后一起更新
        self.states: List[np.ndarray] = []   # 状态
        self.actions: List[int] = []          # 动作
        self.rewards: List[float] = []        # 奖励
        self.values: List[float] = []         # 值估计 (GAE 计算需要)
        self.log_probs: List[float] = []      # 对数概率 (未使用，可移除)
        self.dones: List[bool] = []           # 终止标志

        # ==================== 全局计数器 ====================
        self.steps = 0     # 总训练步数
        self.episodes = 0  # 总 episode 数

    # ================================================================================
    # 动作选择 (Acting)
    # ================================================================================
    
    def act(self, state_np: np.ndarray, evaluation_mode: bool = False) -> int:
        """
        根据当前策略选择动作。
        
        这是智能体与环境交互的核心方法。根据模式不同，采用不同的动作选择策略:
        
        训练模式 (evaluation_mode=False):
        ----------------------------------
        - 从策略分布中随机采样动作
        - 允许探索，可能选择非最优动作
        - 这对于发现新的好策略至关重要
        
        评估模式 (evaluation_mode=True):
        ---------------------------------
        - 贪心选择概率最高的动作 (argmax)
        - 完全确定性，用于测试学到的策略
        - 用于评估训练效果
        
        参数:
            state_np: 环境状态，numpy 数组
                      形状可以是 [obs_dim] 或 [1, obs_dim]
            evaluation_mode: 是否为评估模式
            
        返回:
            action: 选择的动作 (整数)，对于 CartPole 是 0 (左) 或 1 (右)
            
        实现细节:
        ---------
        1. 确保状态是 2D 张量 [1, obs_dim]
        2. 用 torch.no_grad() 禁用梯度计算 (提高效率)
        3. 根据模式选择动作
        """
        # 确保输入是 float32 numpy 数组
        state_np = np.asarray(state_np, dtype=np.float32)
        
        # 确保是 2D: [obs_dim] → [1, obs_dim]
        if state_np.ndim == 1:
            state_np = state_np[None, :]

        # 禁用梯度计算，因为这不是训练步骤
        with torch.no_grad():
            # 转换为 PyTorch 张量并移到正确的设备
            s = torch.as_tensor(state_np, dtype=torch.float32, device=self.device)

            if evaluation_mode:
                # ===== 评估模式: 贪心选择 =====
                # 直接选择 logit 最大的动作
                logits = self.policy_net(s)
                action = int(torch.argmax(logits, dim=1).item())
            else:
                # ===== 训练模式: 随机采样 =====
                # 从策略分布中采样，允许探索
                action, _, _ = self.policy_net.sample_action(s)
                action = int(action.item())

            # 计算状态价值 (虽然这里没用到，但保留以备扩展)
            value = self.value_net(s).item()

        return action

    # ================================================================================
    # 记忆与学习 (Memory and Learning)
    # ================================================================================
    
    def step(self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray, done: bool):
        """
        处理一步环境交互，存储经验并在适当时机触发学习。
        
        这是 train.py 在每个时间步调用的方法，负责:
        1. 检测 episode 结束并更新熵系数
        2. 将经验存入缓存
        3. 当缓存满时触发 PPO 更新
        
        PPO 的 On-Policy 特性:
        ----------------------
        与 DQN 不同，PPO 是 on-policy 算法:
        - DQN: 可以使用任何旧经验训练 (experience replay)
        - PPO: 只能使用当前策略收集的经验
        
        因此 PPO 需要:
        1. 收集一批经验 (rollout)
        2. 用这批经验更新策略
        3. 丢弃旧经验，重新收集
        
        参数:
            state: 当前状态
            action: 执行的动作
            reward: 获得的奖励
            next_state: 下一状态 (这里未直接使用，因为 GAE 用 values 列表)
            done: 是否终止
        """
        # ===== 检测 episode 结束，更新熵系数 =====
        # 自适应熵: 随着训练进行逐渐降低探索
        if done and self.cfg.adaptive_entropy:
            self.episode_count += 1
            self.update_entropy_coef(self.episode_count)

        # ===== 存储经验到缓存 =====
        self._store_transition(state, action, reward, next_state, done)

        # ===== 检查是否应该更新 =====
        # 当缓存中的样本数达到 rollout_length 时，执行一次 PPO 更新
        if len(self.states) >= self.cfg.rollout_length:
            self.learn()          # 执行 PPO 更新
            self._clear_buffers() # 清空缓存，准备收集新经验

    def _store_transition(self, state: np.ndarray, action: int, reward: float,
                          next_state: np.ndarray, done: bool):
        """
        将一步经验存入缓存。
        
        这是一个内部方法 (以 _ 开头)，负责处理数据格式并存储。
        
        参数:
            state: 当前状态
            action: 执行的动作
            reward: 获得的奖励
            next_state: 下一状态 (这里未使用)
            done: 是否终止
            
        存储的数据将在 learn() 方法中用于:
        - 计算 GAE 优势估计
        - 计算 PPO 损失
        """
        # 确保状态是 1D 数组 [obs_dim]
        state = np.asarray(state, dtype=np.float32)
        if state.ndim == 2:
            state = state.squeeze(0)

        # 奖励缩放 (可选)
        # 当原始奖励尺度不适合网络学习时，可以缩放
        scaled_reward = reward * self.cfg.reward_scaling

        # 存入缓存
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(scaled_reward)
        self.dones.append(done)

        # ===== 估计并记录状态价值 =====
        # 这个值将用于 GAE 计算: δ_t = r_t + γ*V(s') - V(s)
        with torch.no_grad():
            s = torch.as_tensor(state[None, :], dtype=torch.float32, device=self.device)
            value = self.value_net(s).item()
            self.values.append(value)

    def learn(self):
        """
        执行一次完整的 PPO 更新。
        
        这是 PPO 算法的核心，包含以下步骤:
        
        算法流程:
        ---------
        1. 计算 GAE 优势估计和回报
        2. 记录旧策略的 log_prob (用于计算概率比率)
        3. 多轮小批量 SGD 更新:
           a. 计算新策略的 log_prob
           b. 计算概率比率 r = π_new / π_old
           c. 计算 PPO-Clip 策略损失
           d. 计算值函数损失
           e. 添加熵奖励
           f. 反向传播并更新参数
        
        PPO 损失函数详解:
        -----------------
        
        1. 策略损失 (PPO-Clip):
           L^{CLIP} = -E[min(r*A, clip(r, 1-ε, 1+ε)*A)]
           
           - r = exp(log_π_new - log_π_old) 是概率比率
           - A 是优势估计
           - ε 是裁剪阈值
           - min 确保我们选择更保守的更新
        
        2. 值函数损失:
           L^{VF} = 0.5 * E[(V(s) - V_target)²]
           
           - V_target = A + V_old (优势 + 旧价值估计)
           - 也使用裁剪防止价值估计剧烈变化
        
        3. 熵奖励:
           L^{ENT} = -β * H(π)
           
           - H(π) 是策略的熵
           - β 是熵系数
           - 负号使最大化熵等价于最小化损失
        
        总损失:
           L = L^{CLIP} + c1 * L^{VF} + c2 * L^{ENT}
        """
        # ==================== 步骤 1: 计算优势与回报 ====================
        # GAE 计算优势，回报 = 优势 + 价值
        advantages, returns = self._compute_gae()

        # ==================== 准备张量 ====================
        # 将 numpy 数组转换为 PyTorch 张量
        states_t = torch.as_tensor(np.stack(self.states), dtype=torch.float32, device=self.device)
        actions_t = torch.as_tensor(self.actions, dtype=torch.int64, device=self.device)
        advantages_t = torch.as_tensor(advantages, dtype=torch.float32, device=self.device)
        returns_t = torch.as_tensor(returns, dtype=torch.float32, device=self.device)

        # ==================== 优势标准化 ====================
        # 标准化优势可以稳定训练
        # A_normalized = (A - mean(A)) / std(A)
        if self.cfg.normalize_advantage:
            advantages_t = (advantages_t - advantages_t.mean()) / (advantages_t.std() + 1e-8)

        # ==================== 步骤 2: 记录旧策略概率 ====================
        # 这些是更新前的 log_prob，用于计算概率比率
        with torch.no_grad():
            old_log_probs, _ = self.policy_net.evaluate(states_t, actions_t)

        # ==================== 步骤 3: 多轮小批量 SGD ====================
        # 统计信息收集
        epoch_stats = {'policy_loss': [], 'value_loss': [], 'entropy': [], 'kl': []}
        num_samples = len(self.states)
        indices = np.arange(num_samples)

        # 进行多个 epoch 的训练
        for epoch in range(self.cfg.epochs_per_update):
            # 每个 epoch 开始时打乱数据
            np.random.shuffle(indices)

            # 小批量遍历
            for start_idx in range(0, num_samples, self.cfg.batch_size):
                # 获取当前小批量的索引
                batch_idx = indices[start_idx:start_idx + self.cfg.batch_size]

                # 提取小批量数据
                batch_states = states_t[batch_idx]
                batch_actions = actions_t[batch_idx]
                batch_advantages = advantages_t[batch_idx]
                batch_returns = returns_t[batch_idx]
                batch_old_log_probs = old_log_probs[batch_idx]

                # ===== 计算当前策略输出 =====
                # 评估当前策略对这些动作的概率
                new_log_probs, entropy = self.policy_net.evaluate(batch_states, batch_actions)
                values = self.value_net(batch_states)

                # ===== PPO 策略损失 (PPO-Clip) =====
                # 概率比率: r = π_new(a|s) / π_old(a|s) = exp(log_new - log_old)
                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                
                # 两个替代目标
                surr1 = ratio * batch_advantages                    # 未裁剪
                surr2 = torch.clamp(ratio, 1 - self.cfg.clip_ratio, # 裁剪
                                   1 + self.cfg.clip_ratio) * batch_advantages
                
                # 取较小值，这是 PPO 的核心思想
                # 当 A > 0 且 r > 1+ε: 用裁剪版本，限制增加幅度
                # 当 A < 0 且 r < 1-ε: 用裁剪版本，限制减少幅度
                policy_loss = -torch.min(surr1, surr2).mean()

                # ===== 值函数损失 (带裁剪) =====
                # 基础值函数损失
                value_loss_unclipped = (values - batch_returns) ** 2
                
                # 裁剪版本: 限制值估计的变化幅度
                values_clipped = batch_returns + torch.clamp(
                    values - batch_returns,
                    -self.cfg.clip_ratio,
                    self.cfg.clip_ratio
                )
                value_loss_clipped = (values_clipped - batch_returns) ** 2
                
                # 取较大值，确保保守更新
                value_loss = 0.5 * torch.max(value_loss_unclipped, value_loss_clipped).mean()

                # ===== 熵损失 (鼓励探索) =====
                # 负熵作为损失，最小化它等于最大化熵
                entropy_loss = -entropy

                # ===== 组合总损失 =====
                total_loss = (policy_loss +
                             self.cfg.value_loss_coef * value_loss +
                             self.current_entropy_coef * entropy_loss)

                # ===== 反向传播与优化 =====
                self.policy_optim.zero_grad()  # 清零梯度
                self.value_optim.zero_grad()
                total_loss.backward()          # 计算梯度

                # 梯度裁剪: 防止梯度爆炸
                policy_grad_norm = nn.utils.clip_grad_norm_(
                    self.policy_net.parameters(),
                    max_norm=self.cfg.max_grad_norm
                ).item()
                value_grad_norm = nn.utils.clip_grad_norm_(
                    self.value_net.parameters(),
                    max_norm=self.cfg.max_grad_norm
                ).item()

                self.policy_optim.step()  # 更新参数
                self.value_optim.step()

                # ===== 记录统计信息 =====
                epoch_stats['policy_loss'].append(policy_loss.item())
                epoch_stats['value_loss'].append(value_loss.item())
                epoch_stats['entropy'].append(entropy.mean().item())

                # KL 散度监控 (衡量策略变化程度)
                if self.cfg.track_kl:
                    with torch.no_grad():
                        # 近似 KL 散度: D_KL(π_old || π_new) ≈ E[log_old - log_new]
                        approx_kl = (batch_old_log_probs - new_log_probs).mean().item()
                        epoch_stats['kl'].append(approx_kl)

        # ==================== 更新全局步数 ====================
        self.steps += len(self.states)

        # ==================== 更新学习率调度器 ====================
        if self.policy_scheduler is not None:
            self.policy_scheduler.step()
            self.value_scheduler.step()

        # ==================== 保存统计信息 ====================
        if epoch_stats['policy_loss']:
            self.training_stats['policy_loss'].append(np.mean(epoch_stats['policy_loss']))
            self.training_stats['value_loss'].append(np.mean(epoch_stats['value_loss']))
            self.training_stats['entropy'].append(np.mean(epoch_stats['entropy']))
            if self.cfg.track_kl and epoch_stats['kl']:
                self.training_stats['kl_divergence'].append(np.mean(epoch_stats['kl']))
            # 记录当前学习率
            current_lr = self.policy_optim.param_groups[0]['lr']
            self.training_stats['learning_rate'].append(current_lr)

    def update_entropy_coef(self, episode: int):
        """
        更新自适应熵系数。
        
        熵系数控制探索与利用的平衡:
        - 高熵系数 → 策略更随机 → 更多探索
        - 低熵系数 → 策略更确定 → 更多利用
        
        自适应策略:
        -----------
        训练初期: 使用较高的熵系数鼓励探索，帮助发现好的策略
        训练后期: 逐渐降低熵系数，专注于利用已学到的知识
        
        这类似于 ε-greedy 策略中的 ε 衰减。
        
        衰减公式 (线性衰减):
        -------------------
        progress = episode / decay_episodes
        entropy_coef = start * (1 - progress) + end * progress
        
        时间线示例 (默认参数):
        ----------------------
        Episode 1:   entropy = 0.06 (最大探索)
        Episode 200: entropy = 0.03 (中等探索)
        Episode 400: entropy = 0.00 (停止探索)
        Episode 500: entropy = 0.00 (纯利用)
        
        参数:
            episode: 当前 episode 数 (1-based)
        """
        if not self.cfg.adaptive_entropy:
            return  # 未启用自适应熵，直接返回

        decay_episodes = self.cfg.entropy_decay_episodes

        if episode <= decay_episodes:
            # ===== 线性衰减阶段 =====
            # 从 entropy_start 线性衰减到 entropy_end
            progress = episode / decay_episodes  # 0 → 1
            self.current_entropy_coef = (
                self.cfg.entropy_start * (1 - progress) +  # 递减部分
                self.cfg.entropy_end * progress             # 递增部分
            )
        else:
            # ===== 衰减完成后保持最终值 =====
            self.current_entropy_coef = self.cfg.entropy_end

    def get_training_stats(self) -> Dict[str, List[float]]:
        """
        获取训练过程的统计信息。
        
        返回一个包含各项指标历史记录的字典，可用于:
        - 绘制学习曲线
        - 分析训练过程
        - 调试和优化
        
        返回:
            Dict 包含以下键:
            - 'policy_loss': 策略损失历史
            - 'value_loss': 值函数损失历史
            - 'entropy': 策略熵历史
            - 'kl_divergence': KL 散度历史
            - 'grad_norm_policy': 策略网络梯度范数
            - 'grad_norm_value': 值网络梯度范数
            - 'learning_rate': 学习率历史
        """
        return self.training_stats.copy()

    def _compute_gae(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        计算广义优势估计 (Generalized Advantage Estimation, GAE)。
        
        GAE 是 PPO 中用于估计优势函数的关键技术，由 Schulman et al. 2015 提出。
        
        为什么需要 GAE?
        ---------------
        优势函数 A(s,a) = Q(s,a) - V(s) 表示某动作比平均动作好多少。
        
        估计优势有两种极端方法:
        1. TD(0): A_t = r_t + γV(s_{t+1}) - V(s_t)
           - 优点: 低方差
           - 缺点: 高偏差 (依赖于可能不准确的 V)
        
        2. 蒙特卡洛: A_t = Σ_{k=0}^{T} γ^k r_{t+k} - V(s_t)
           - 优点: 无偏差
           - 缺点: 高方差 (累积的随机性)
        
        GAE: 两者的插值
        ---------------
        通过 λ 参数在两个极端之间权衡:
        
        A_t^{GAE} = Σ_{l=0}^{∞} (γλ)^l δ_{t+l}
        
        其中 δ_t = r_t + γV(s_{t+1}) - V(s_t) 是 TD 残差
        
        - λ = 0: 退化为 TD(0)
        - λ = 1: 退化为蒙特卡洛
        - λ = 0.95: 经典设置，良好的偏差-方差平衡
        
        计算方法 (反向递推):
        -------------------
        从最后一个时间步开始，反向计算:
        
        GAE_{T-1} = δ_{T-1}
        GAE_t = δ_t + γλ * GAE_{t+1}  (如果 t+1 未终止)
        
        返回:
            advantages: 优势估计数组，形状 [num_steps]
            returns: 值函数目标 = advantages + values
        """
        advantages = []
        gae = 0.0

        # ==================== 反向遍历计算 GAE ====================
        for t in reversed(range(len(self.states))):
            
            # ===== 确定下一状态的价值 =====
            if t == len(self.states) - 1:
                # 最后一个时间步: 需要特殊处理
                if self.dones[t]:
                    # Episode 终止: 没有下一状态，价值为 0
                    next_value = 0.0
                else:
                    # Episode 未终止 (被 rollout 截断): 
                    # 使用 bootstrap，估计最后状态的价值
                    last_state_np = np.asarray(self.states[t], dtype=np.float32)
                    with torch.no_grad():
                        s = torch.as_tensor(last_state_np[None, :], dtype=torch.float32, device=self.device)
                        next_value = self.value_net(s).item()
            else:
                # 其他时间步: 使用已记录的下一状态价值
                next_value = self.values[t + 1]

            # ===== 计算 TD 残差 =====
            # δ_t = r_t + γ * V(s_{t+1}) * (1 - done) - V(s_t)
            # 乘以 (1 - done) 确保终止状态后价值为 0
            delta = (self.rewards[t] + 
                    self.cfg.gamma * next_value * (1 - self.dones[t]) - 
                    self.values[t])

            # ===== GAE 递推 =====
            # GAE_t = δ_t + γλ * GAE_{t+1} * (1 - done)
            gae = delta + self.cfg.gamma * self.cfg.gae_lambda * (1 - self.dones[t]) * gae
            
            # 插入到列表开头 (因为是反向遍历)
            advantages.insert(0, gae)

        # ==================== 转换为数组 ====================
        advantages = np.array(advantages, dtype=np.float32)
        
        # 回报 = 优势 + 价值估计
        # 这是值函数的训练目标
        returns = advantages + np.array(self.values, dtype=np.float32)

        return advantages, returns

    def _clear_buffers(self):
        """
        清空经验缓存。
        
        PPO 是 on-policy 算法，每次更新后必须丢弃旧经验。
        这与 DQN 的 experience replay 不同。
        """
        self.states.clear()
        self.actions.clear()
        self.rewards.clear()
        self.values.clear()
        self.log_probs.clear()
        self.dones.clear()

    # ================================================================================
    # 模型持久化 (Persistence)
    # ================================================================================
    
    def save(self, path: str):
        """
        保存模型到磁盘。
        
        保存内容:
        - 策略网络权重
        - 值网络权重
        - 配置信息 (用于加载时验证)
        
        参数:
            path: 保存路径，如 "models/cartpole_ppo.torch"
        """
        torch.save(
            {
                "policy": self.policy_net.state_dict(),  # 策略网络参数
                "value": self.value_net.state_dict(),    # 值网络参数
                "cfg": self.cfg.__dict__,                # 配置信息
            },
            path,
        )

    def load(self, path: str):
        """
        从磁盘加载模型。
        
        注意:
        - 加载前需要先创建 PPOSolver 实例
        - 加载会覆盖网络权重，但不会改变配置
        
        参数:
            path: 模型文件路径
        """
        # 加载检查点，自动处理 CPU/GPU 映射
        ckpt = torch.load(path, map_location=self.device)
        
        # 加载网络权重
        self.policy_net.load_state_dict(ckpt["policy"])
        self.value_net.load_state_dict(ckpt["value"])
