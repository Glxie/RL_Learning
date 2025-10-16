## 1. 第一章：强化学习的基本问题
- 三个基本特征：
闭环控制、没有直接的动作指引、动作和奖励都是延后的

- 组成部分：动作策略、价值函数、场景理解模型

- 分类： 基于策略的、基于价值的；有模型的和免模型的

- Agent的是那个方面要注意：
Sensation, action and goal.

- 强化学习用于推断、生成这样的动作，使得它可以在训练集外的数据也能执行。
  

- 四个子元素：
  - 策略（动作）
  - 奖励信号
    - Reward决定了短时的、内在的环境状态的需求，而价值反应了长期的需求，它考虑后续的状态及其奖励，预测价值是为了获得更多的奖励。
  - 价值函数
    - 我们要求动作带来的最高价值的状态，因为长期看来，这些状态得到最高的奖励，然而，价值比奖励的界定难得多！
  - 环境建模（可选）

- 基于**价值**的智能体和基于**策略**的智能体
  - 基于价值的迭代方法只能应用在不连续的、离散的环境下，如：围棋；
    - 如：Q-learning，需要为每个可能的动作计算Q值，但在连续动作空间中，会导致计算量爆炸，难以高效实现。
  - 基于策略的方法：应用于连续的环境下，如：机器人控制
    - DDPG（Deterministic Policy Gradian）： 用于连续的任务，如：机械臂抓取、运动控制等；
    - PPO（Proximal Policy Optimization）：用于工业机器人控制。

- 有模型的方法和**无模型（免模型方法）**
  - 有模型的强化学习通过学习状态转移函数采取动作
    - 就像提前知道游戏规则（例如迷宫地图，知道每个动作会导致什么结果），可以直接根据规则规划最优的决策
    - 如：动态规划（Dynamic Programming, DP），例如应用于Alpha Go

  - 免模型（Model-free）强化学习没有直接估计状态的转移，也没有得到环境的具体转移变量，它通过学习价值函数和策略函数进行决策，它也没有环境转移的模型；
    - 不知道游戏规则，只能通过不断试错来学习最佳路径。
    - 模型就是rules
      - 如：蒙特卡洛方法（Monte Carlo Methods）：依赖于完整轨迹的采样来评估策略
      - 时序差分学习（Temporal Difference Learing, TD）：结合即时奖励和下一状态的价值估计来进行学习，如SARSA和Q-learning
      - 深度强化学习：如DQN和DDPG，都是利用神经网络来近似价值函数或策略；

- 概率转移函数
  - 描述的是从当前状态$s$执行动作$a$后转移到下一个状态$s'$的概率，记为$P(s'|s,a)$, 是环境的一部分
- 价值函数：
    - 通过学习价值函数来间接地推导出策略，包括：状态价值函数以及动作状态函数，适合离散空间的问题，通常涉及对所有可能的动作进行评估。
- **策略函数**：
    - 直接学习策略函数$\pi(s,a)$, 该函数直接给出在状态$s$下执行每个动作$a$的概率。适合大规模或连续空间，可以直接输出动作的概率分布，而不是遍历所有可能的动作。

## 2. 第二章：马尔可夫决策过程
### 2.1. 马尔可夫过程 
  - 是一组具有马尔克夫性质的随机变量序列，$s_1, s_2... s_t$，其下一个时刻状态$s_{t+1}$只取决于当前的时刻。

#### 2.1.1. 马尔可夫性质
  - 是所有马尔可夫过程的基础，未来的转移与过去是独立的。未来状态的条件概率分布仅依赖于当前的状态。

### 2.2. 马尔可夫奖励过程(Markov reward process, MRP)
  - 是马尔可夫链加上奖励函数，奖励函数$R$是一个期望，表示我们到达某一个状态的时候，可以获得多大的奖励。定义折扣因子$\gamma$.
- 范围(Horizon)是指一个回合的长度，每个回合最大的时间步数。它是由有限个步数决定的.
- 回报（Return）可以定义为奖励的逐步累加，计作$G_t$
  - $G_t=\gamma ^0 r_{t+1}+\gamma^1 r_{t+2}+\gamma^2 r_{t+3}+...+\gamma^{T-t-1} r_{T}$
  
  - 其中，T是最终时刻，$\gamma$是折扣因子，越往后得到的奖励，折扣越大。

#### 2.2.1. 使用蒙特卡洛方法计算**马尔可夫奖励过程**价值

1. 蒙特卡洛采样
    
    比如我们要计算$s_4$状态的价值，可以从$s_4$状态开始,随机产生很多轨迹，例如把小船放到状态转移矩阵里面，然后他就会随波逐流，产生轨迹，每个轨迹都会得到一个回报，我们得到大量的回报，比如100个、1000个，然后直接取平均值就可以等于现在$s_4$的价值，因为$s_4$的价值$V(s_4)$定义了我们未来可能得到多少的奖励，这就是蒙特卡洛采样的方法。
2. bootstrap
    
    这个翻译为自助法代表着不是从一开始就知道靠自己一步一步的常识逐步的更改，靠自己来提升自己的水平的方法。  

3. 备份backup
  
    将未来状态的信息备份到当前状态或状态、动作对中。

4. 马尔可夫过程中的价值函数
     - **动作价值函数**
      
        Q函数（Q-function），Q函数也被称为动作价值函数（action-value function），Q函数的定义是在某一个状态采取某一个动作，它有可能得到的回报$G_t$的一个期望。简言之就是，在状态下$s$下采取动$s$的长期价值。

     - **状态价值函数**
        
        $V$函数$V(s)$就是评估在状态$s$下，遵循某个策略的长期价值，即所有动作中的最优动作。
    $$ \begin{aligned}
      V^{t}(s) &=\mathbb{E}\left[G_{t} \mid s_{t}=s\right] \\
      &=\mathbb{E}\left[r_{t+1}+\gamma r_{t+2}+\gamma^{2} r_{t+3}+\ldots+\gamma^{T-t-1} r_{T} \mid s_{t}=s\right]\end{aligned} $$
#### 2.2.2. 贝尔曼方程（Bellman equation）
- 它定义了当前状态与未来状态的迭代关系，表示当前状态的价值函数可以通过下个状态的价值函数来计算，下式中$s'$是未来的某个状态。
    $$ V(s)=\underbrace{R(s)}_{\text {即时奖励}}+\underbrace{\gamma \sum_{s^{\prime} \in S} p\left(s^{\prime} \mid s\right) V\left(s^{\prime}\right)}_{\text {未来奖励的折扣总和}}$$
  
#### 2.2.3. 马尔可夫决策过程
1. 贝尔曼期望方程（Bellman expectation equation）

    里面的即时奖励和未来奖励折扣的总和就是贝尔曼方程

    $$V_{\pi}(s)=\mathbb{E}_{\pi}\left[r_{t+1}+\gamma V_{\pi}\left(s_{t+1}\right) \mid s_{t}=s\right] \tag{2.6} $$

2. 预测和控制

    预测（prediction）和控制（control）是马尔可夫决策过程里面的核心问题。

    预测（评估一个给定的策略）的输入是马尔可夫决策过程 $<S,A,P,R,\gamma>$ 和策略 $\pi$， 输出是价值函数 $V_{\pi}$。预测是指给定一个马尔可夫决策过程以及一个策略 $\pi$ ，计算它的价值函数，也就是计算每个状态的价值。

    控制（搜索最佳策略）的输入是马尔可夫决策过程 $<S,A,P,R,\gamma>$，输出是最佳价值函数（optimal value function）$V^*$ 和最佳策略（optimal policy）$\pi^*$。控制就是我们去寻找一个最佳的策略，然后同时输出它的最佳价值函数以及最佳策略。
    
  - 这两者是递进的关系，在强化学习中，我们通过解决预测问题，进而解决控制问题。 

3. 动态规划（dynamic programming，DP）
    
    **动态规划**适合解决满足**最优子结构（optimal substructure）**和**重叠子问题（overlapping subproblem）**两个性质的问题。最优子结构意味着，问题可以拆分成一个个的小问题，通过解决这些小问题，我们能够组合小问题的答案，得到原问题的答案，即最优的解。重叠子问题意味着，子问题出现多次，并且子问题的解决方案能够被重复使用，我们可以保存子问题的首次计算结果，在再次需要时直接使用。
4. 价值迭代
    
    **最优性原理定理**（principle of optimality theorem）：
    一个策略$\pi(a|s)$ 在状态 $s$ 达到了最优价值，也就是 $V_{\pi}(s) = V^{*}(s)$ 成立，当且仅当对于任何能够从 $s$ 到达的 $s'$，都已经达到了最优价值。也就是对于所有的 $s'$，$V_{\pi}(s') = V^{*}(s')$ 恒成立。

    解释：无论你过去做了什么决定，只要你现在站在某个状态上，接下来为了达到最好的结果，你应该只关心从现在这个状态出发，怎样才是最优的。

## 第五章：近端策略优化（同策略算法, On-Policy）

  - 如果要学习的智能体与环境交互的智能体是同一个，称之为同策略On-Policy；否则，称之为异策略，Off-Policy.
   - 近端策略优化（Proximal Policy Optimization, PPO）是策略梯度的变形，是目前OpenAI的默认算法。
   - 策略梯度算法的最大缺点在于需要完成整个回合Episode，才能更新参数，因此非常花时间；假设我们能用$\theta'$采样到的数据去训练$\theta$，多次使用$\theta'$的数据执行梯度上升可以减少很多时间。

 - **所谓的近端是指，新策略$\theta'$要和旧策略$\theta$“距离足够近”，从而避免策略更新过大导致性能下降，这种距离可以通过KL散度来控制**


### 重要性采样Importance Sampling
1. 




### 使用PPO算法来解决连续控制序列问题
```Python
import gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Normal
import matplotlib.pyplot as plt

# 设置设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 神经网络定义
class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(ActorCritic, self).__init__()
        self.shared_layers = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU()
        )
        #shared_layers: 用于从状态中提取特征。

        # Actor 网络（策略网络）
        self.mu_layer = nn.Linear(64, action_dim)
        self.sigma_layer = nn.Linear(64, action_dim)

        #动作服从正态分布：a ~ Normal(μ, σ)，用正态分布去拟合这个分布

        # Critic 网络（价值网络）
        self.value_layer = nn.Linear(64, 1)
        #输出状态价值 V(s)，用于评估当前状态的好坏

    def forward(self, x):
        shared = self.shared_layers(x)
        mu = torch.tanh(self.mu_layer(shared))  # 动作均值归一化到 [-1, 1]
        sigma = F.softplus(self.sigma_layer(shared)) + 1e-5  # 确保标准差 > 0
        value = self.value_layer(shared)
        return mu, sigma, value


# PPO Agent
class PPOAgent:
    def __init__(self, state_dim, action_dim, max_action=2.0):
        # max_action=2是Pendulum动作的上限；

        # Instanciate Python
        self.policy = ActorCritic(state_dim, action_dim).to(device)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=3e-4)
        # 这个3e-4是ppo的常用值

        # PPO 超参数
        self.clip_epsilon = 0.2
        #PPO的折扣范围
        self.gamma = 0.99
        #关注长期回报
        self.gae_lambda = 0.95
        #GAE的平衡偏差和方差的参数
        self.entropy_coef = 0.01
        # 熵的正则化系数，鼓励探索用
        self.batch_size = 64
        self.update_epochs = 10

        # 存储经验
        self.states = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.values = []
        self.dones = []

    def select_action(self, state):
        state_tensor = torch.FloatTensor(state).to(device)
        mu, sigma, value = self.policy(state_tensor)
        dist = Normal(mu, sigma) 
        # 构造分布
        action = dist.sample() 
        # 从分布中采样一个动作（带探索的）
        log_prob = dist.log_prob(action).sum(-1)
        # 计算该动作的对数概率
        return action.cpu().numpy(), log_prob.item(), value.item()

    def update(self):
        # 将经验转为 tensor
        states = torch.FloatTensor(np.array(self.states)).to(device)
        actions = torch.FloatTensor(np.array(self.actions)).to(device)
        old_log_probs = torch.FloatTensor(np.array(self.log_probs)).to(device)
        rewards = torch.FloatTensor(np.array(self.rewards)).unsqueeze(-1).to(device)
        dones = torch.FloatTensor(np.array(self.dones)).unsqueeze(-1).to(device)
        values = torch.FloatTensor(np.array(self.values)).unsqueeze(-1).to(device)

        # 计算 GAE 和 returns
        # GAE是Generalized Advantage Estimation, GAE
        advantages = self._calculate_gae(rewards, values, dones)
        returns = advantages + values
        # 蒙特卡罗目标，returns, or 累积奖励的概念
        # 实际上是指的是 累积奖励 或者说 目标价值，用于更新价值网络（Critic）。
        #这里结合了两种不同的评估方式：优势函数 (Advantage) 和 价值函数 (Value Function)。

        #advantages: 表示相对于一个基准（通常是状态价值函数 V(s)），采取某个行动有多好或多坏
        #values：由 Critic 网络预测的状态价值 V(s) ，表示从该状态开始按照当前策略可以获得的预期回报

        # 标准化 advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        #对优势函数进行标准化（零均值、单位方差），稳定训练。

        # 更新策略
        for _ in range(self.update_epochs):
            mu, sigma, new_values = self.policy(states)
            dist = Normal(mu, sigma)
            new_log_probs = dist.log_prob(actions).sum(-1).unsqueeze(-1)

            # 策略比值
            ratio = (new_log_probs - old_log_probs).exp()

            #重要性采样比值：π(a|s)/π_old(a|s)

            # PPO 目标函数
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * advantages
            policy_loss = -torch.min(surr1, surr2).mean()


            # Critic 损失
            value_loss = F.mse_loss(new_values, returns)
            # 预测值 V(s) 与目标 returns 的均方误差

            # 熵正则化
            entropy = dist.entropy().mean()
            #熵衡量策略的不确定性，越大表示越随机

            # 总损失
            loss = policy_loss + 0.5 * value_loss - self.entropy_coef * entropy

            # 梯度更新
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

        # 清空经验
        self.states, self.actions, self.log_probs, self.rewards, self.values, self.dones = [], [], [], [], [], []
        # 每轮训练之后清空

    def _calculate_gae(self, rewards, values, dones):
        # 受保护的方法，类内部使用，外部不要直接调动
        # 计算 GAE
        advantages = torch.zeros_like(rewards).to(device)
        gae = torch.zeros_like(rewards[-1]).to(device)
        for t in reversed(range(len(rewards) - 1)):
            delta = rewards[t] + self.gamma * values[t + 1] * (1 - dones[t]) - values[t]
            # TD误差
             
            gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * gae
            # 累积的带衰减的TD误差

            advantages[t] = gae
        return advantages


# 训练主循环
def train():
    env = gym.make("Pendulum-v1")
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    max_action = float(env.action_space.high[0])

    agent = PPOAgent(state_dim, action_dim, max_action)

    max_episodes = 1000
    max_timesteps = 200
    episode_rewards = []

    for episode in range(max_episodes):
        state = env.reset()
        if isinstance(state, tuple):  # 兼容 Gym >= 0.26
            state = state[0]
        state = np.array(state, dtype=np.float32)

        total_reward = 0.0

        for t in range(max_timesteps):
            action, log_prob, value = agent.select_action(state)
            next_state, reward, done, _ = env.step(action)
            next_state = np.array(next_state, dtype=np.float32)

            # 存储经验
            agent.states.append(state)
            agent.actions.append(action)
            agent.log_probs.append(log_prob)
            agent.rewards.append(reward)
            agent.values.append(value)
            agent.dones.append(done)

            # 缓存经验
            total_reward += reward
            state = next_state

            if done:
                break

        # 每回合结束后更新策略
        agent.update()
        episode_rewards.append(total_reward)
        print(f"Episode: {episode+1}, Reward: {total_reward:.2f}")

    # 绘制奖励曲线
    plt.plot(episode_rewards)
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.title("PPO on Pendulum-v1")
    plt.grid(True)
    plt.show()
    env.close()


if __name__ == "__main__":
    train()
```
- 没有 TD 误差，就没有现代强化学习的高效训练
- TD误差就是 $\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$，前面两项是TD的目标，后面的一个是当前的预测。

## 第六章：深度Q网络（DQN， 无策略OffPolicy（动作价值函数）、无模型的（不建模环境的转移规律、例如s状态下， s'状态的出现概率））
传统的强化学习算法会使用表格的形式存储状态价值函数 $V(s)$ 或动作价值函数 $Q(s,a)$，但往往存储的空间只能很小。为了在连续的状态和动作空间中计算值函数 $Q_{\pi}(s,a)$，我们可以用一个函数 $Q_{\phi}(\boldsymbol{s},\boldsymbol{a})$ 来表示近似计算，称为**价值函数近似（value function approximation）**。
$$
    Q_{\phi}(\boldsymbol{s}, \boldsymbol{a}) \approx Q_{\pi}(\boldsymbol{s}, \boldsymbol{a})
$$

函数 $Q_{\phi}(\boldsymbol{s}, \boldsymbol{a})$ 通常是一个参数为 $\phi$ 的函数，比如神经网络，其输出为一个实数，称为 **Q 网络（Q-network）**。

$Q$的含义：Qulity，表示“采取某个动作后，能带来的长期回报的质量”，最早可以追溯到Q-learning算法的提出者，Christopher J. C. H. Watkins (1989年)的论文《Learning from Delayed Rewards》。

$V(s)$用来表示状态价值函数，而$Q$函数的核心是选择动作，$Q(s,a)$关系到动作的优劣。

### 状态价值函数
1. 深度Q网络是基于价值的算法，学习的不是策略，而是评论员（Critic），任务是评价现在的动作的好坏。
2. 怎么衡量状态价值函数 $V_{\pi}(s)$ 呢？有两种不同的方法：基于蒙特卡洛的方法和基于时序差分的方法。基于蒙特卡洛的方法就是让演员与环境交互，让评论员统计接下来的累计奖励$G_a$有多大。它是一个回归的问题，输出的是一个值。这个方法需要从某个状态$s_a$一直持续到游戏结束，才能更新网络。**在长任务中效率极低。**
3. 基于时序差分的方法不需要玩到游戏结束，只需要在游戏的某一个状态 $s_t$ 的时候，采取动作 $a_t$ 得到奖励$r_t$ ，接下来进入状态 $s_{t+1}$，就可以使用时序差分的方法。
   $$
    V_{\pi}\left(s_{t}\right)=V_{\pi}\left(s_{t+1}\right)+r_{t} \tag{6.1}$$

4. 蒙特卡洛方法最大的问题就是$G_a$方差很大，因为 $G_a$ 是很多个不同的步骤的奖励的和。时序差分的奖励$r$的方差比$G_a$要小，这是因为$r$只需要考虑某一个时刻：
   $$
    V_{\pi}\left(s_{t}\right) \longleftrightarrow r+V_{\pi}\left(s_{t+1}\right) \tag{6.3}$$
5. 实际上，时序差分比较常用，而蒙特卡洛比较少用。


### 动作价值函数

1. 另外一种评论员称为**Q函数**，它又被称为动作价值函数。输入是一个状态，它根据状态计算出这个状态以后的期望的累积奖励（expected accumulated reward）的大小。

2. 有了Q函数以后，就能根据最优动作策略$\pi'$找到最优的动作：
    $$
    \pi^{\prime}(s)=\underset{a}{\arg \max} Q_{\pi}(s, a) \tag{6.4}
    $$
    上式应解释为：策略$\pi'$在状态$s$下等于使$Q_{\pi}(s, a)$达到最大值的那个动作$a$


### 深度Q网络中的技巧
1. **目标网络**：在学习Q函数的时候，也会用到时序差分方法的概念；比如在状态 $s_t$ 采取动作 $a_t$ 以后，得到奖励 $r_t$ ，进入状态 $s_{t+1}$。根据Q函数，我们可知
    $$
    Q_{\pi}\left(s_{t}, a_{t}\right) 
    =r_{t}+Q_{\pi}\left(s_{t+1}, \pi\left(s_{t+1}\right)\right) \tag{6.5}
    $$
    然而，$Q_{\pi}\left(s_{t}, a_{t}\right)$ 是网络的输出，$r_{t}+Q_{\pi}\left(s_{t+1}, \pi\left(s_{t+1}\right)\right)$ 是目标，目标是会变动的。这样会导致网络无法收敛，因此，在训练的时候，我们只更新左边的 Q 网络的参数，而右边的 Q 网络的参数会被固定。因为右边的 Q 网络负责产生目标，所以被称为目标网络。

2. **探索**：当我们使用 Q 函数的时候，策略完全取决于 Q 函数。给定某一个状态，我们就穷举所有的动作，采取让Q值最大的动作，即
    $$
        a=\underset{a}{\arg \max} Q(s, a) \tag{6.6}
    $$

    探索问题定义为：**探索-利用窘境（exploration-exploitation dilemma）**，有两个方法可以解决这个问题：$\pmb{\varepsilon}$**-贪心**和**玻尔兹曼探索（Boltzmann exploration）**。

    $\varepsilon$-贪心是指我们有 $1-\varepsilon$ 的概率会按照Q函数来决定动作，可写为
    $$
        a=
        \begin{cases}
            \underset{a}{\arg \max} Q(s, a) & \text {, 有 } 1-\varepsilon \text { 的概率 } \\
            \text { 随机动作} & \text {, else }  
        \end{cases}
    $$

3. 经验回放

    经验回放会构建一个**回放缓冲区（replay buffer）**，回放缓冲区又被称为**回放内存（replay memory）**。回放缓冲区是指现在有某一个策略$\pi$ 与环境交互，它会去收集数据，我们把所有的数据放到一个数据缓冲区（buffer）里面，数据缓冲区里面存储了很多数据。
    这些数据可以用于训练网络。

4. 深度Q网络
    
    初始化两个网络：$Q$ 和 $\hat{Q}$，一开始目标网络$\hat{Q}$与原来的 Q 网络是一样的。在每一个回合中，我们用演员与环境交互，在每一次交互的过程中，都会得到一个状态 $s_t$，会采取某一个动作 $a_t$。根据Q函数和探索机制收集数据$\{s_t$、$a_t$ 、$r_t$、$s_{t+1} \}$，将其放到回放缓冲区里面。接下来就是计算目标$y$，假设我们采样出一笔数据，根据这笔数据去计算目标。目标要用目标网络 $\hat{Q}$ 来计算。目标是：
    $$
        y=r_{i}+\max _{a} \hat{Q}\left(s_{i+1}, a\right)
    $$

    这样就能用深度学习的方法来近似动作价值函数。
    
    深度Q网络与Q学习主要的不同点在于：深度Q网络将Q学习与深度学习结合，用深度网络来近似动作价值函数，而Q学习则是采用表格存储；

## 第七章：深度Q网络的技巧及代码实现

### 双深度Q网络（Double DQN, DDQN）
1. 原来的训练任务是：看哪一个$a$可以获得最大的$Q$值，就把它加上去变成目标

    $$
    Q\left(s_{t}, a_{t}\right) \longleftrightarrow r_{t}+\max _{a} Q\left(s_{t+1}, a\right) \tag{7.1}$$   

2. 假设我们有两个$Q$函数，$Q$和$Q’$，如果$Q$高估了它选出的动作，只要$Q’$没有高估，那么就可以选择$Q’$的值，vice versa
    $$
    Q\left(s_{t}, a_{t}\right) \longleftrightarrow r_{t}+Q^{\prime}\left(s_{t+1}, \arg \max _{a} Q\left(s_{t+1}, a\right)\right) \tag{7.2}
    $$

3. DQN相较于原来的深度Q网络的更改是最少的，它几乎没有增加任何的运算量，也不需要新的网络，因为原来就有两个网络。我们只需要做一件事：本来是用目标网络 $Q'$ 来找使 $Q$ 值最大的 $a$，现在改成用另外一个会更新的$Q$ 网络来找使 $Q$ 值最大的 $a$。**如果只选一个技巧，我们一般都会选DDQN，因为其很容易实现**。


### 优先级经验回放（Prioritized Experience Replay, PER）
1. 对于时序差分误差特别大（时序差分误差就是网络的输出与目标之间的差距）的数据，（这些数据是比较不好训练的）既然比较不好训练，就应该给它们比较大的概率被采样到，即给它**优先权（priority）**。

### 在蒙特卡洛方法和时序差分方法中取得平衡
1. 在蒙特卡洛方法和时序差分方法中取得平衡，这个方法也被称为多步方法
2. 它的逻辑是采样N个步骤，才进行估值，这个N是超参数。


### 噪声网络
1. **噪声网络（noisy net）**，它是在参数的空间上加噪声。噪声网络是指，每一次在一个回合开始的时候，在智能体要与环境交互的时候，智能体使用Q函数来采取动作，Q函数里面就是一个网络，在网络的每一个参数上加上一个高斯噪声（Gaussian noise）， 

### 彩虹方法（rainbow method）
1. 假设上面的每一个方法有一种自己的颜色（如果每一个单一颜色的线代表只用某一个方法），把所有的颜色组合起来，就变成“彩虹”。横轴代表训练过程的帧数，纵轴代表十几个游戏的分数归一化后的中位数。



### 深度Q网络（DQN）解决OpenAI Gym中CartPole-v0问题（离散序列问题）
以下是使用深度Q网络（DQN）解决OpenAI Gym中CartPole-v0问题的完整代码。代码使用PyTorch框架实现，包含经验回放和目标网络等关键DQN组件。



```Python
import gym
import numpy as np
import random
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from collections import deque, namedtuple

# 定义DQN网络结构
class DQN(nn.Module):
    def __init__(self, state_size, action_size):
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(state_size, 24)
        self.fc2 = nn.Linear(24, 24)
        self.fc3 = nn.Linear(24, action_size)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)

# 经验回放类
class ReplayBuffer:
    def __init__(self, buffer_size, batch_size):
        self.memory = deque(maxlen=buffer_size) # 双重队列
        self.batch_size = batch_size
        self.experience = namedtuple("Experience", 
                                   ["state", "action", "reward", 
                                    "next_state", "done"]) 
                                    # Python的不可变名元祖
    def add(self, state, action, reward, next_state, done):
        e = self.experience(state, action, reward, next_state, done)
        self.memory.append(e)
        
    def sample(self):
        if len(self.memory) < self.batch_size:
            return None
        
        batch = random.sample(self.memory, k=self.batch_size)
        states = torch.from_numpy(np.vstack([e.state for e in batch])).float()
        actions = torch.from_numpy(np.vstack([e.action for e in batch])).long()
        rewards = torch.from_numpy(np.vstack([e.reward for e in batch])).float()
        next_states = torch.from_numpy(np.vstack([e.next_state for e in batch])).float()
        dones = torch.from_numpy(np.vstack([e.done for e in batch]).astype(np.uint8)).float()
        return (states, actions, rewards, next_states, dones)
    
    def __len__(self): # 注意这个函数已经重写了
        return len(self.memory)

# DQN代理类
class DQNAgent:
    def __init__(self, state_size, action_size):
        self.state_size = state_size
        self.action_size = action_size
        
        # 超参数
        #self.buffer_size = 10000
        #self.batch_size = 64
        #self.gamma = 0.99  # 折扣因子
        #self.lr = 0.001      # 学习率
        #self.update_every = 4  # 每4步更新目标网络
        

        self.gamma = 0.995  # 增大折扣因子
        self.lr = 0.0005     # 调整学习率
        self.batch_size = 128  # 增大批量大小
        self.buffer_size = 100000  # 增大经验回放缓冲区
        self.update_every = 2  # 更频繁更新目标网络
        self.tau = 5e-3  # 加快目标网络软更新


        # 网络和优化器
        self.qnetwork_local = DQN(state_size, action_size)
        self.qnetwork_target = DQN(state_size, action_size)
        self.optimizer = optim.Adam(self.qnetwork_local.parameters(), lr=self.lr)
        
        # 初始化回放缓冲区
        self.memory = ReplayBuffer(self.buffer_size, self.batch_size)
        self.t_step = 0
    
    def step(self, state, action, reward, next_state, done):
        # 存储经验
        self.memory.add(state, action, reward, next_state, done)
        
        # 每隔一定步数进行学习
        self.t_step = (self.t_step + 1) % self.update_every  
        if self.t_step == 0 and len(self.memory) > self.batch_size:
            experiences = self.memory.sample()
            if experiences is not None:
                self.learn(experiences)
    
    def act(self, state, eps=0.0):
        # ε-greedy策略
        state = torch.from_numpy(state).float().unsqueeze(0)
        self.qnetwork_local.eval()
        with torch.no_grad():
            action_values = self.qnetwork_local(state)
        self.qnetwork_local.train()
        
        # 选择动作
        if random.random() > eps:
            return np.argmax(action_values.cpu().data.numpy())
        else:
            return random.choice(np.arange(self.action_size))
    
    def learn(self, experiences):
        states, actions, rewards, next_states, dones = experiences

        # 获取最大后续Q值
        Q_targets_next = self.qnetwork_target(next_states).detach().max(1)[0].unsqueeze(1)
        
        # 计算目标Q值
        Q_targets = rewards + (self.gamma * Q_targets_next * (1 - dones))
        
        # 获取当前Q值
        Q_expected = self.qnetwork_local(states).gather(1, actions)
        
        # 计算损失
        loss = F.mse_loss(Q_expected, Q_targets)
        
        # 反向传播
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # 更新目标网络
        self.soft_update(self.qnetwork_local, self.qnetwork_target, tau=1e-3)
    
    def soft_update(self, local_model, target_model, tau):
        for target_param, local_param in zip(target_model.parameters(), local_model.parameters()):
            target_param.data.copy_(tau*local_param.data + (1.0-tau)*target_param.data)

# 训练函数
def dqn():
    env = gym.make('CartPole-v0')
    state_size = env.observation_space.shape[0]
    action_size = env.action_space.n
    agent = DQNAgent(state_size, action_size)
    
    # 超参数
    n_episodes = 1000
    max_t = 1000
    eps_start = 1.0
    eps_end = 0.01
    eps_decay = 0.995
    
    scores = []
    eps = eps_start
    
    for i_episode in range(1, n_episodes+1):
        state = env.reset()
        score = 0
        done = False
        
        while not done:
            action = agent.act(state, eps)
            next_state, reward, done, _ = env.step(action)
            agent.step(state, action, reward, next_state, done)
            state = next_state
            score += reward
            
        scores.append(score)
        eps = max(eps_end, eps_decay*eps)
        
        # 打印进度
        if i_episode % 10 == 0:
            print(f'Episode {i_episode}\tAverage Score: {np.mean(scores[-10:]):.2f}\tEps: {eps:.2f}')
        
        # 当平均分数超过195时停止训练
        if np.mean(scores[-10:]) >= 195:
            print(f"环境已解决！在第{i_episode}个episode中达到平均分数195")
            torch.save(agent.qnetwork_local.state_dict(), 'cartpole_dqn.pth')
            break
            
    return scores

# 运行训练
scores = dqn()

# 绘制训练结果
plt.plot(np.arange(len(scores)), scores)
plt.xlabel('Episode')
plt.ylabel('Score')
plt.title('DQN Training on CartPole-v0')
plt.show()

```
训练结果：环境已解决！在第1385个episode中达到平均分数195。


## 第十章： 稀疏奖励
一个真正厉害的人工智能应该能够在稀疏奖励的情况下也学到怎么与环境交互。

### 设计奖励（reward shaping）
- 利用专业知识设计的奖励是困难的，它需要领域知识（domain knowledge）；
- 例如：让机器人学会某些动作，如何奖励需要涉及运动学等。


### 好奇心
1. 好奇心驱动的奖励（curiosity driven reward）：输入某个状态和某个动作到奖励函数中，奖励函数就会输出在这个状态采取这个动作会得到的奖励。
2. 内在好奇心模块（intrinsic curiosity module，ICM），它用于给智能体加上好奇心
   1. 在内在好奇心模块里面，有一个网络$\alpha$，这个网络会接收输入$a_t$ 与$s_t$，输出 $\hat{s}_{t+1}$。$\hat{s}_{t+1}$ 与真实的情况 $s_{t+1}$ 越不相似得到的奖励就越大。
   2. 同时，需要警惕这个网络让智能体关注一些不可预测的东西，例如：盯着树叶飘动这样的不可预测的行为；
   3. 为了让Agent知道什么是真正重要的，要加上另一个模块：特征提取器$\phi$（feature extractor）；它负责将无关紧要的信息过滤掉，要训练另一个网络$\beta$，它把向量 $\pmb{\phi}(s_t)$和$\pmb{\phi}(s_{t+1})$ 作为输入，输出是预测动作$a$，它希望这个动作$a$ 与真正的动作$a$ 越接近越好。

### 课程学习（Curriculum learning）
1. 课程学习是指我们为智能体的学习做规划，给他“喂”的训练数据是有顺序的，通常都是由简单到难的。例如：给智能体先看短的序列，再喂它看长的序列，通常它会学得更好。

2. 逆向课程生成（reverse curriculum generation）：假设我们一开始有一个状态$s_\mathrm{g}$，这是**黄金状态（gold state）**，也就是最后最理想的结果；我们要根据任务来设计怎么从 $s_\mathrm{g}$ 采样出 $s_1$。接下来，智能体再从 $s_1$ 开始与环境交互，看它能不能够达到黄金状态$s_\mathrm{g}$。在每一个状态下，智能体与环境交互的时候，都会得到一个奖励。

### 分层强化学习（Hierachical reinforcement learning, IRL）
- 分层强化学习是指，我们有多个智能体，一些智能体负责比较高级的东西，它们负责定目标，定完目标以后，再将目标分配给其他的智能体，让其他智能体来执行目标。


## 第十一章：模仿学习

- 模仿学习（imitation learning，IL）：其讨论我们没有奖励或者无法定义奖励但是有与环境进行交互时怎么进行智能体的学习。
- 模仿学习主要有两种：行为克隆（behavior cloning）和逆强化学习（inverse reinforcement learning，IRL），它也被称为逆最优控制（Inverse Optimal Control）

### 行为克隆
1. 对于自动驾驶，可以把它看成监督学习问题；专家作示范，汽车学习；
2. 面对无法处理的问题，行为克隆是不够的，还需要结合：**数据集聚合（dataset aggregation，DAgger）**；例如：主动收集机器人犯错时候的数据，并让专家补充这些数据，让训练数据越来越全面，减少“未见过”的场景。
3. 固有的问题：智能体会完全模仿专家的行为，不管专家的行为是否有道理，它也不知道哪些行为重要，哪些行为不重要。

### 逆强化学习
1. 逆强化学习没有奖励函数，它只有专家示范和环境；假设有一些专家的示范，用$\hat{\tau}$表示，如果在玩电玩，每个${\tau}$是一个玩家的游戏记录；

    **专家示范+环境输入到逆强化学习中，输出是奖励函数，并用奖励函数找到最优演员**


2. 逆强化学习的流程
   1. 首先，有一个专家$\hat{\theta}$，这个专家与环境交互，产生很多轨迹 $\{\hat{\tau}_1,\hat{\tau}_2,\cdots,\hat{\tau}_N\}$。接下来，我们有一个演员$\theta$，一开始演员玩得很烂，这个演员也与环境交互。它也去玩了 $N$ 场游戏，它也有 $N$ 场游戏的记录。
   2. 接下来，我们要反推出奖励函数。原则就是专家永远是最棒的，是先射箭，再画靶的概念。这个奖励函数的原则就是专家得到的分数要比演员得到的分数高（先射箭，再画靶），所以我们就学习出一个奖励函数。有了新的奖励函数以后，我们就可以使用一般强化学习的方法训练一个演员。这个演员会在玩游戏中，不断提升自己。
   3. 接下来，我们就更改奖励函数，演员就必须重新学习；这样演员再与环境交互，提高分数。重复地，我们就可以得到新的演员，重新定义新的奖励函数.....
   

3. 奖励函数也许就是神经网络。神经网络的输入为$\tau$，输出就是应该要给 $\tau$ 的分数。
   - 向它输入一个 $s$ 和 $a$ 的对，它会输出一个实数。把整个 $\tau$ 会得到的实数加起来就得到 $R(\tau)$。在训练的时候，对于 $\left\{\hat{\tau}_{1}, \hat{\tau}_{2}, \cdots, \hat{\tau}_{N}\right\}$，我们希望它输出的 $R$ 值越大越好。对于 $\left\{\tau_{1}, \tau_{2}, \cdots, \tau_{N}\right\}$，我们就希望 $R$ 值越小越好。
4. 逆强化学习的过程与深层对抗网络是一模一样的：
   - 奖励函数就是Discriminator, 通过它来找到获得高分的演员；
   - 专家的画或轨迹就是真值，演员的表演就是生成器的值；
5. **逆强化学习有一个有趣的地方，通常不需要太多的数据**

### 第三人称模仿学习
- 第三人称视角模仿学习技术其实不只用到了模仿学习，它还用到了**领域对抗训练（domain-adversarial training）**，也是一种生成对抗网络的技术。

### 序列生成和聊天机器人
- 把句子生成或聊天机器人理解为模仿学习


## 第十二章：深度确定性策略梯度及其解决连续动作问题
- 当前测试了三种解决连续控制问题的算法，分别是PPO、DDPG和SAC（Soft Actor-Critc），其中SAC是一种用于深度学习的方法，特别适合用于具有连续动作空间的问题。
  
### 离散动作与连续动作的区别
1. 随机性策略$\pi_\theta(a_t|s_t)$ ：输入某一个状态$s$，经过策略网络，根据随机性策略（softmax），随机抽取一个动作。
2. 确定性策略$\mu_{\theta}(s_t)$ ：输入某一个状态$s$，经过策略网络，通过确定性策略（tanh），输出连续的动作。
3. 要输出离散动作，我们就加入一个softmax层来确保所有的输出层动作概率，并且所有的动作概率和为1；要输出连续动作，我们一般在输出层加入一层tanh函数，把输出限制到[-1, 1]，然后根据实际动作范围将其缩放。

<div align=center>
<img width="550" src="imgs/RL_12.3.png"/>
</div>
<div align=center>图12.1 使用神经网络输出离散动作与连续动作</div>



### 深度确定性策略梯度（Deep deterministic policy gradient, DDPG）
1. “确定性”：代表DDPG使用的是一个确定性的动作，用于连续动作环境；策略代表它用的是策略网络；
2. REINFORCE 算法每隔一个回合就更新一次，但 DDPG 是每个步骤都会更新一次策略网络，它是一个单步更新的策略网络。
3. DDPG是DQN的一个扩展版本，借鉴了DQN的技巧：**目标网络和经验回放**。它在DQN的基础上加了一个策略网络来直接输出动作值，所以 DDPG 需要一边学习 Q 网络，一边学习策略网络。
4. Q 网络的参数用 $w$ 来表示。策略网络的参数用 $\theta$ 来表示。我们称这样的结构为**演员-评论员**的结构。Q 网络就是评论员，它会在每一个步骤都对演员输出的动作做一个评估，打一个分，估计演员的动作未来能有多少奖励，也就是估计演员输出的动作的 Q 值大概是多少，即 $Q_w(s,a)$。演员根据评委的打分来调整自己的策略，也就是更新演员的神经网络参数 $\theta$，争取下次可以做得更好。
5. 最开始训练的时候，这两个神经网络的参数是随机的。所以评论员最开始是随机打分的，演员也随机输出动作。但是由于有环境反馈的奖励存在，因此评论员的评分会越来越准确，所评判的演员的表现也会越来越好。
6. DQN和DDPG的相似之处：DQN的最佳策略是想要学出一个很好的 Q 网络，学出这个网络之后，我们希望选取的那个动作使 Q 值最大。DDPG 的目的也是求解让 Q 值最大的那个动作，所以优化策略网络的梯度就是要最大化这个 Q 值。
7. 注意，因为 DDPG 使用了经验回放技巧，所以 DDPG 是一个异策略的算法。


### 使用深度确定性策略梯度解决倒立摆的问题

```Python
import gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from collections import deque
import random
import matplotlib.pyplot as plt  # 新增：用于绘图

# 设置设备
#device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
import gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

# 确保使用GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, max_action):
    #max_action: 动作的最大绝对值。
        super(Actor, self).__init__()
        self.max_action = max_action
        self.layers = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, action_dim),
            nn.Tanh()
            #通过Tanh激活函数将输出限制在[−1,1] 范围内
        ).to(device)

    def forward(self, x):
        return self.max_action * self.layers(x)

class Critic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(Critic, self).__init__()
        self.state_layers = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU()
        ).to(device)
        #state_layers: 处理状态输入的网络层。
        self.action_layers = nn.Sequential(
            nn.Linear(action_dim, 256),
            nn.ReLU()
        ).to(device)
        #
        self.q_layers = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        ).to(device)
        #q_layers: 合并状态和动作特征后进行预测Q值的网络层
    def forward(self, state, action):
        state_out = self.state_layers(state)
        action_out = self.action_layers(action)
        q_input = torch.cat([state_out, action_out], dim=1)
        return self.q_layers(q_input)

class ReplayBuffer:
    def __init__(self, max_size=int(1e6)):
        self.max_size = max_size #max_size: 缓冲区最大容量
        self.ptr = 0 #ptr: 当前指针位置
        self.size = 0

        self.state = np.zeros((max_size, 3))
        self.action = np.zeros((max_size, 1))
        self.next_state = np.zeros((max_size, 3))
        self.reward = np.zeros((max_size, 1))
        self.done = np.zeros((max_size, 1))

    def add(self, state, action, next_state, reward, done):
        self.state[self.ptr] = state
        self.action[self.ptr] = action
        self.next_state[self.ptr] = next_state
        self.reward[self.ptr] = reward
        self.done[self.ptr] = done

        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def sample(self, batch_size):
        ind = np.random.randint(0, self.size, size=batch_size)

        return (
            torch.FloatTensor(self.state[ind]).to(device),
            torch.FloatTensor(self.action[ind]).to(device),
            torch.FloatTensor(self.next_state[ind]).to(device),
            torch.FloatTensor(self.reward[ind]).to(device),
            torch.FloatTensor(self.done[ind]).to(device)
        )

class DDPG:
    def __init__(self, state_dim, action_dim, max_action):
        self.actor = Actor(state_dim, action_dim, max_action).to(device)
        self.actor_target = Actor(state_dim, action_dim, max_action).to(device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=1e-4)

        self.critic = Critic(state_dim, action_dim).to(device)
        self.critic_target = Critic(state_dim, action_dim).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=1e-3)

        self.replay_buffer = ReplayBuffer()
        self.discount = 0.99
        self.tau = 0.005
        #设置折扣因子discount和目标网络更新比例tau

    def select_action(self, state):
        state = torch.FloatTensor(state.reshape(1, -1)).to(device)
        return self.actor(state).cpu().data.numpy().flatten()

    def train(self, batch_size=64):
        if self.replay_buffer.size < batch_size:
            return

        state, action, next_state, reward, done = self.replay_buffer.sample(batch_size)
        #从经验回放缓冲区采样一批经验

       
        target_Q = self.critic_target(next_state, self.actor_target(next_state))
       
        #self.actor_target(next_state): 计算目标Q值，即在下一个状态下采取最优动作时的预期回报

        #self.critic_target(next_state, self.actor_target(next_state))：
        #将这个最优动作传递给目标Critic网络（critic_target），得到在下一个状态next_state下执行最优动作的Q值
        target_Q = reward + ((1 - done) * self.discount * target_Q).detach()
        #结合当前的即时奖励reward和未来的预期回报，形成完整的Q值目标
        #如果集未结束，则计算未来的预期回报；如果集结束，则这部分为0
        #.detach()：将张量从计算图中分离出来，使其不参与梯度计算。

        current_Q = self.critic(state, action)
        #计算当前状态下执行特定动作的实际Q值

        critic_loss = nn.MSELoss()(current_Q, target_Q)
        #计算均方误差损失critic_loss
    
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        actor_loss = -self.critic(state, self.actor(state)).mean()
        #反向传播并更新Critic网络参数
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        #定期地使用软更新机制更新Critic和Actor的目标网络参数
        for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

        for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

def normalize_state(state):
    theta, theta_dot, _ = state
    normalized_theta = theta / np.pi
    normalized_theta_dot = theta_dot / 8  # 根据实际情况调整
    return np.array([normalized_theta, normalized_theta_dot, state[2]])

def main():
    env = gym.make('Pendulum-v1')
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    max_action = float(env.action_space.high[0])

    ddpg = DDPG(state_dim, action_dim, max_action)

    max_episodes = 1000
    max_timesteps = 2000
    exploration_noise = 0.1
    replay_start_size = 1000
    batch_size = 64

    episode_rewards = []

    for episode in range(max_episodes):
        state = env.reset()
        state = normalize_state(state)  # 归一化初始状态
        episode_reward = 0

        for t in range(max_timesteps):
            if ddpg.replay_buffer.size < replay_start_size:
                action = env.action_space.sample()
            else:
                action = ddpg.select_action(np.array(state))
                noise = np.random.normal(0, max_action * exploration_noise, size=action_dim)
                action = (action + noise).clip(-max_action, max_action)

            next_state, reward, done, _ = env.step(action)
            next_state = normalize_state(next_state)  # 归一化下一个状态

            #将经验添加到回放缓冲区
            ddpg.replay_buffer.add(state, action, next_state, reward, float(done))

            #如果回放缓冲区中有足够的经验，开始训练
            if ddpg.replay_buffer.size >= replay_start_size:
                ddpg.train(batch_size)

            state = next_state
            episode_reward += reward

            if done:
                break

        episode_rewards.append(episode_reward)
        print(f'Episode {episode+1}/{max_episodes}, Reward: {episode_reward}')

        # Early stopping condition
        if np.mean(episode_rewards[-100:]) > -20 and episode > 100:
            print("Early stopping due to satisfactory performance.")
            break

    # Plot training curve
    plt.figure(figsize=(10, 5))
    plt.plot(episode_rewards, label='Episode Rewards')
    plt.xlabel('Episodes')
    plt.ylabel('Total Reward')
    plt.title('Training Curve')
    plt.legend()
    plt.show()

if __name__ == '__main__':
    main()
    #每回合奖励应稳定在 -150（理论最大值）
    #-120- -150

```

### SAC（Soft Actor-Critic）算法
1. 核心思想：最大熵强化学习

    SAC 是一种基于 最大熵框架 的深度强化学习算法，其核心目标是在最大化累积奖励的同时，最大化策略的熵（Entropy）

    数学目标：
    $$
    \pi^*=\mathop{\arg\max}\limits_{\pi}\mathbb{E}_{\tau \sim \pi}[\sum_{t}\gamma^t(r(s_t,a_t)+\alpha H(\pi(\cdot|s_t)))]

    $$

    - 其中，$\alpha$是温度参数（控制熵的重要程度）
    - $H(\pi(\cdot|s_t))$ 代表策略在状态$s_t$下的熵，衡量策略的随机性
  
    - 作用：
      1. 探索与利用的平衡：通过熵正则化鼓励策略保持随机性，避免过早收敛到次优策略；
      2. 鲁棒性：策略在面对干扰时能够更灵活调整动作选择。

2. 技术特点
   
   - 随机策略：
      - 输出动作的概率分布，而非确定性的动作；
      - 通过重参数化技巧（Reparameterization Trick）实现动作采样，提高梯度估计的稳定性；
   - 双Q网络：
     - 使用两个独立的Q网络$Q_1, Q_2$估计状态-动作值，减少高估偏差（Overestimation Bias）。

    - 目标网络：
      - 引入延迟更新的Q网络（$Q_{target}$）和策略网络（$\pi_{target}$），稳定训练过程
    - 自动温度调节：
      - 动态调整$\alpha$，无需手动调参
3. 算法架构
   
   SAC采用三网络架构：
   - 策略网络(Actor)
     - 输入：状态$s$，输出：动作的概率分布(均值和方差)，通过熵正则化优化策略
   - Q网络(Critic)
     - 两个独立的Q网络$Q_1, Q_2$估计状态-动作对的价值，通过最小化贝尔曼误差更新参数
   - 目标网络（Target Network）
     - 延迟更新的Q网络（$Q_{target}$）和策略网络（$\pi_{target}$）
4. 公式解释
   
   1. 目标函数公式 

    $$
        J(\pi)=\mathbb{E}_{\tau \sim \pi}[\sum_{t}\gamma^t(r(s_t,a_t)+\alpha H(\pi(\cdot|s_t)))]

        $$

   - 解释：
     - 目标是让每一步既获得高奖励（$r$），又尽可能随机($H$)
     - $r(s_t,a_t)$在状态$s$下采取动作$a$的即时奖励
     - $H(\pi(\cdot|s_t))$策略在状态$s_t$下的熵（随机性），值越大，策略越“犹豫不决”
     - $\tau$是一个轨迹变量，表示从初始状态$s_0$开始，智能体按照策略$\pi$与环境交互产生的完整路径：$\tau=(s_0,a_0,s_1,a_1,...,s_t,a_t)$
    2. Q值函数公式
   $$
    Q^\pi(s,a)=\mathbb{E}_{s' \sim p}[r(s_t,a_t)+\gamma V^\pi(s'))]
   $$

   - 解释：
     - Q值：在状态$s$下采取动作$a$后，预期能获得的总奖励；
     - $V^\pi(s')$下一个状态$s'$下的总价值（由策略$\pi$决定）
         - 上标$\pi$：表示函数是“基于策略$\pi$”的，如$Q^\pi,V^\pi$
         - 下标$\pi$：通常表示参数、条件或索引，如$\pi_\theta,p_\pi$
  
    3. 策略更新公式
     $$
    \pi_{new}=\mathop{\arg\min}\limits_{\pi'}\mathbb{E}_{s \sim D}[\mathbb{E}_{a \sim \pi'}[\alpha \log \pi'(a|s)-Q(s,a)]]  $$

   - 解释
     - $\alpha \log \pi'(a|s)$：惩罚策略太确定（例如总是选同一个），鼓励随机性;
         - 在概率论中，概率的对数（即 $\log p$）可以衡量事件的“信息量”或“不确定性”
         - 当概率 $p$ 接近 1（事件确定发生）时，$\log p$ 接近 0（信息量低），熵很低
         - 当概率 $p$ 接近 0（事件几乎不发生）时，$\log p$ 趋向于负无穷（信息量高），熵会更高
         - 在SAC中，我们用策略的熵来衡量策略的随机性，而熵的定义直接依赖于对数：
            $$
                \begin{aligned}
                H(\pi(\cdot|s_t))
                
                &=-\mathbb{E}_{a \sim \pi}[\log \pi(a|s)] \\
                
                &=-\sum_{a} \pi(a|s) \log \pi(a|s)
               \end{aligned}
            $$
        - 这里的$\log \pi(a|s)$是每个动作的概率的对数。
     - $-Q(s,a)$：惩罚策略选低Q值的动作
     - $\pi_{new}$：新的策略
     - $\pi'$：候选策略（需要优化的策略）
     - $\mathbb{E}_{s \sim D}$：对状态$s$从经验池$D$中采样取期望，其中$D$是经验池（Replay Buffer），存储了智能体与环境交互的历史数据($s,a, r$以及下一状态$s'$)
         - 这个期望对所有历史状态$s$取平均（经验池中的状态分布）
         - 目的：确保策略在所有可能的状态下都能表现良好，而不是只优化某个特定状态
  
     - $\mathbb{E}_{a \sim \pi'}$：对动作$a$从策略$\pi'$中采样取期望
         - 对每个状态$s$下，策略$\pi'$生成的所有可能动作$a$取平均
         - 目的：确保策略在每个状态下对所有可能的动作进行权衡（探索 vs 利用）

    4. 值函数更新公式
   
     $$
    V^\pi(s)=\mathbb{E}_{a \sim \pi}[Q^\pi(s,a)-\alpha\log \pi(a|s)]
        $$
    - 解释：
         - $V$值：在状态下，策略$\pi$预期能获得的总奖励（扣除随机性成本）
         - $Q^\pi(s,a)$：选动作$a$的总奖励
         - $\alpha\log \pi(a|s)$：扣除策略的“随机性成本”


### 使用SAC算法解决倒立摆问题
```Python
import gym
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import deque
import matplotlib.pyplot as plt
import os

# ===============================
# GPU 设置
# ===============================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"训练设备: {device}")

# ===============================
# Actor 网络（策略网络）
# ===============================
class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, max_action):
        super(Actor, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU()
        )
        self.mean = nn.Linear(256, action_dim)
        self.log_std = nn.Linear(256, action_dim)
        self.max_action = max_action

    def forward(self, state):
        x = self.net(state)
        mean = self.mean(x)
        log_std = torch.clamp(self.log_std(x), -20, 2)
        std = torch.exp(log_std)
        return mean, std

    # 采样动作并计算 log_prob
    def sample(self, state):
        mean, std = self.forward(state)
        normal = torch.distributions.Normal(mean, std)
        x_t = normal.rsample()
        y_t = torch.tanh(x_t)
        action = y_t * self.max_action
        log_prob = normal.log_prob(x_t) - torch.log(1 - y_t.pow(2) + 1e-6)
        log_prob = log_prob.sum(1, keepdim=True)
        return action, log_prob

# ===============================
# Critic 网络（双 Q 网络）
# ===============================
class Critic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(Critic, self).__init__()
        # Q1
        self.q1 = nn.Sequential(
            nn.Linear(state_dim + action_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 1)
        )
        # Q2
        self.q2 = nn.Sequential(
            nn.Linear(state_dim + action_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 1)
        )

    def forward(self, state, action):
        sa = torch.cat([state, action], dim=1)
        return self.q1(sa), self.q2(sa)

# ===============================
# Replay Buffer
# ===============================
class ReplayBuffer:
    def __init__(self, max_size=1000000):
        self.buffer = deque(maxlen=max_size)

    def store(self, transition):
        self.buffer.append(transition)

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = zip(*batch)
        return (
            torch.FloatTensor(np.array(state)).to(device),
            torch.FloatTensor(np.array(action)).to(device),
            torch.FloatTensor(np.array(reward)).unsqueeze(1).to(device),
            torch.FloatTensor(np.array(next_state)).to(device),
            torch.FloatTensor(np.array(done)).unsqueeze(1).to(device)
        )

    def __len__(self):
        return len(self.buffer)

# ===============================
# SAC Agent
# ===============================
class SACAgent:
    def __init__(self, state_dim, action_dim, max_action):
        self.actor = Actor(state_dim, action_dim, max_action).to(device)
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=3e-4)

        self.critic = Critic(state_dim, action_dim).to(device)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=3e-4)

        self.critic_target = Critic(state_dim, action_dim).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())

        self.log_alpha = torch.zeros(1, requires_grad=True, device=device)
        self.alpha_optimizer = optim.Adam([self.log_alpha], lr=3e-4)
        self.target_entropy = -action_dim

        self.replay_buffer = ReplayBuffer()
        self.max_action = max_action
        self.gamma = 0.99
        self.tau = 0.005
        self.batch_size = 256

    # 选择动作
    def select_action(self, state, eval_mode=False):
        state = torch.FloatTensor(state).unsqueeze(0).to(device)
        if eval_mode:
            with torch.no_grad():
                mean, _ = self.actor.forward(state)
                action = torch.tanh(mean) * self.max_action
            return action.detach().cpu().numpy()[0]
        else:
            with torch.no_grad():
                action, _ = self.actor.sample(state)
            return action.detach().cpu().numpy()[0]

    # 网络更新
    def train_step(self):
        if len(self.replay_buffer) < self.batch_size:
            return

        state, action, reward, next_state, done = self.replay_buffer.sample(self.batch_size)

        with torch.no_grad():
            next_action, next_log_prob = self.actor.sample(next_state)
            target_q1, target_q2 = self.critic_target(next_state, next_action)
            target_q = torch.min(target_q1, target_q2) - torch.exp(self.log_alpha) * next_log_prob
            target_q = reward + (1 - done) * self.gamma * target_q

        # Critic loss
        current_q1, current_q2 = self.critic(state, action)
        critic_loss = nn.MSELoss()(current_q1, target_q) + nn.MSELoss()(current_q2, target_q)
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        # Actor loss
        action_pi, log_prob_pi = self.actor.sample(state)
        q1_pi, q2_pi = self.critic(state, action_pi)
        min_q_pi = torch.min(q1_pi, q2_pi)
        actor_loss = (torch.exp(self.log_alpha) * log_prob_pi - min_q_pi).mean()
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # Alpha loss
        alpha_loss = -(self.log_alpha * (log_prob_pi + self.target_entropy).detach()).mean()
        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()

        # Soft update
        for target_param, param in zip(self.critic_target.parameters(), self.critic.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

# ===============================
# 训练主函数
# ===============================
def train_sac():
    env = gym.make("Pendulum-v1")
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    max_action = float(env.action_space.high[0])

    agent = SACAgent(state_dim, action_dim, max_action)

    max_episodes = 200
    max_steps = 200
    warmup_steps = 1000
    total_steps = 0
    rewards_history = []

    save_dir = "models_sac0814"
    os.makedirs(save_dir, exist_ok=True)
    actor_path = os.path.join(save_dir, "actor.pth")
    critic_path = os.path.join(save_dir, "critic.pth")

    print("开始训练 SAC ...")
    for episode in range(max_episodes):
        state = env.reset()
        episode_reward = 0
        for step in range(max_steps):
            if total_steps < warmup_steps:
                action = env.action_space.sample()
            else:
                action = agent.select_action(state)

            next_state, reward, done, info = env.step(action)
            scaled_reward = reward / 10.0
            agent.replay_buffer.store((state, action, scaled_reward, next_state, done))

            state = next_state
            episode_reward += reward
            total_steps += 1

            if total_steps >= warmup_steps:
                agent.train_step()

        rewards_history.append(episode_reward)
        print(f"Episode {episode+1}, Reward: {episode_reward:.2f}")

    torch.save(agent.actor.state_dict(), actor_path)
    torch.save(agent.critic.state_dict(), critic_path)
    print(f"模型已保存到 {save_dir}")

    # 收敛曲线
    plt.figure(figsize=(8,5))
    plt.plot(rewards_history)
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title("SAC Training Reward Curve (Pendulum-v1)")
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, "training_curve.png"))
    plt.show()

    return actor_path, critic_path

# ===============================
# 测试函数
# ===============================
def test_sac(actor_path):
    env = gym.make("Pendulum-v1", render_mode="human")
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    max_action = float(env.action_space.high[0])

    agent = SACAgent(state_dim, action_dim, max_action)
    agent.actor.load_state_dict(torch.load(actor_path, map_location=device))
    agent.actor.to(device)

    for ep in range(5):
        state = env.reset()  # Gym 0.25.2 reset 返回 (obs, info)
        done = False
        total_reward = 0
        while not done:
            action = agent.select_action(state, eval_mode=True)
            step_result = env.step(action)

            if len(step_result) == 5:
                state, reward, terminated, truncated, info = step_result
                done = terminated or truncated
            else:
                state, reward, done, info = step_result

            total_reward += reward

        print(f"Test Episode {ep+1}, Reward: {total_reward:.2f}")

    env.close()


# ===============================
# 主程序
# ===============================
if __name__ == "__main__":
    #actor_path, critic_path = train_sac()
    actor_path="/mnt/c/Users/ROG_XGL/Documents/111Codes/easy-rl-1.0.6/docs/chapter12/models_sac0814/actor.pth"
    test_sac(actor_path)


##
# Test Episode 1, Reward: -122.59
# Test Episode 2, Reward: -122.41
# Test Episode 3, Reward: -252.19
# Test Episode 4, Reward: -123.13
# Test Episode 5, Reward: -118.59
```