# 管道温度场深度学习预测程序设计说明书

# 1. 程序整体说明
## 1.1 程序功能
本程序用于**根据 【环境温度】和 【管壁保温系数】 工况参数 及 【几个监测点温度】，自动预测【管道截面温度场分布】和【阀门泄露量】**，并自动输出：
    >>训练好的神经网络模型
    >>温度场对比图
    >>误差指标表（RMSE、MAE、R²）
    >>预测温度场数据文件

## 1.2 文件总览
```
项目文件夹/
│—— requirments.txt        环境依赖
│—— config.py              总配置文件（所有路径、模型参数、管道几何定义等）
│—— dataset_builder.py     数据集划分
│—— trainer.py             模型训练
│—— predictor.py           预测、评估、绘图
│—— data/temp_data         存放温度场数据
│—— utils/
│   │—— data_process.py    数据处理与温度场投影
│   │—— postprocess.py     评估指标 + 可视化绘图
│—— models/
    │—— model.py           深度学习模型
```
## 使用流程
### 步骤 1：安装环境依赖
---
>> pip install -r requirements.txt
---

### 步骤 2：获取数据
CFD计算，提取流场数据或温度场数据，以.CSV格式导出保存
文件名格式：newresult_温度_系数_流量_001.csv    #如果文件名为其他格式，可修改data_process.py中的第42行
把所有 CSV 放入
---
./data/temp_data/
---

### 步骤 3：划分数据集
---
>> python dataset_builder.py
---

### 步骤 4：训练模型
---
>> python trainer.py
---

### 步骤 5：预测新工况
---
>> python predictor.py
---

### 步骤 6：查看结果
---
results/
---


# 2. 程序详细说明

# 2.1 config.py
## 设置所有固定参数、路径、管道形状、管内判断逻辑。可根据实际的物理模型进行相应的修改

```python
# ====================== 路径配置
DATA_DIR                    # 程序读取CSV温度数据的文件夹
SPLIT_SAVE_PATH             # 数据集划分结果保存文件
RESULTS_DIR                 # 结果输出文件夹
VIS_FIELD_COMPARE           # 输出温度场对比图片
VIS_R2_PLOTS                # 输出散点图及拟合曲线
VIS_FIELD_CSV               # 输出温度场的数值表格
METRICS_FILE                # 输出预测结果的性能评价
BEST_MODEL                  # 输出最佳表现的模型
LOSS_CURVE                  # 输出训练曲线

# ====================== 数据划分
TRAIN_RATIO = 0.7
VAL_RATIO = 0.2
SEED = 42       #随机种子，保证可复现
- 70%训练、20%验证、10%测试

# ====================== 网格与坐标范围
GRID_SIZE = 256             # 设置投影的温度场分辨率 256×256
X_RANGE = [11.5, 12.5]      # 投影区域管道的坐标范围，可按管道坐标修改
Z_RANGE = [-1.0, 0.0]

# ====================== 管道几何定义
HORIZONTAL_PIPE = {"x": [...], "z": [...]}
BEND_PIPE = {"center": ..., "r_min": ..., "r_max": ...}   #弯管区域的圆心，半径
VERTICAL_PIPE = {"x": [...], "z": [...]}
- 定义横管、弯管、竖管的坐标范围，按管道实际的范围修改**

# ====================== 训练超参数
BATCH_SIZE = 16         #训练时每批样本的大小
EPOCHS = 1000           #训练轮次
LR = 0.01               #初始学习率
WEIGHT_DECAY = 1e-5     #权重衰退

# ====================== 管内判断函数
def is_point_in_pipe(x, z):
- 作用：输入 (x,z)，判断是否在管道内。返回布尔类型。在管道区域，返回Ture；不在管道区域，返回False
- 为后续温度投影提供判断依据


# ====================== 随机种子
def set_seed()
- 固定随机种子保证每次运行结果一致

# ====================== 运行配置
def get_device()
- 自动判断使用 **GPU（快）** 或 **CPU（慢）**
```

# 2.2 dataset_builder.py
## 自动扫描 CSV 文件，按 **7:2:1** 划分为训练集、验证集、测试集，并保存到 JSON。在训练前单独运行

```python
# 首先引入config.py文件，读取路径：DATA_DIR，划分比例TRAIN_RATIO等
from config import *

# 读取 temp_data 下所有 .csv 文件
files = sorted([f ...])
    
# 随机打乱文件顺序
random.shuffle(files)

# 按比例计算数量
n_train = 总数 × 0.7
n_val = 总数 × 0.2

# 划分成三部分
train、val、test

# 保存到 data_split.json
with open(...) as f:
    json.dump(...)
    
# 打印划分完成
```


# 2.3 utils/data_process.py
##数据处理,CSV 原始数据 投影成 256×256 标准温度场**

- TempFieldProjector 类：创建网格、判断管内、插值生成温度场
```python
class TempFieldProjector:
    def __init__(self):
        # 读取 config 中的坐标范围、网格大小
        # 生成 256×256 网格
        self.x_grid = ...
        self.z_grid = ...
        self.X_grid, self.Z_grid = 网格矩阵

    def project_single(self, filtered_data):
        # 创建 256×256 的全零温度场
        grid_temp = np.zeros(...)
        # 读取原始坐标、温度
        raw_x = ...
        raw_z = ...
        raw_temp = ...
        
        # 双层循环遍历每个网格点（i,j）
        for i in 0~255:
            for j in 0~255:
                # 当前网格坐标 (x,z)，调用 config 判断是否在管道内
                if not in_pipe:
                    温度=0
                    continue
                
                # 如果在管内，插值计算温度(逻辑为，若有距离当前网格点小于0.05的真实温度点，直接把它的温度赋值给当前格子。否则就按距离加权插值)
        
        # 最后：返回 256×256 温度场矩阵

def parse_working_conditions(file_path)
- 作用：从文件名解析 3 个工况参数
- 格式：newresult_T_K_Q_001.csv
- 输出：[温度，系数，流量]

def extract_monitor_temps()
- 提取监测点的温度

def load_true_temp_field(csv_path, projector)
- 返回投影区域的真实温度场

```


# 2.4 utils/postprocess.py
## 预测时的后处理可视化，计算误差、绘制温度场对比图、绘制 R² 散点图、绘制损失曲线

```python
def calculate_metrics_masked(true, pred)
- 只在**管道内**计算误差
- 输出指标：
  #RMSE：均方根误差
  #MAE：平均绝对误差
  #R²：决定系数（越接近1越好）

def plot_loss_curve()
- 作用：绘制训练损失曲线
- 输出：loss_curve.png

def plot_prediction_comparison()
- 绘制三张图：真实温度场 | 预测温度场 | 相对误差

def plot_r2_scatter()
- 作用：绘制预测值 vs 真实值散点图

```

# 2.5 models/model.py

## 多输出深度学习模型：一组输入，同时输出两类结果（一个二维场/图像类输出 + 一个标量泄漏值输出），整体采用“共享特征提取 + 分支头”的网络架构。

## 网络结构
（1）共享特征提取层
```python
self.shared = nn.Sequential(
    nn.Linear(input_dim,16),
    nn.LeakyReLU(0.1),
    nn.Linear(16,32),
    nn.LeakyReLU(0.1),
    nn.Linear(32,64),
    nn.LeakyReLU(0.1),
    nn.Linear(64,128),
    nn.LeakyReLU(0.1),
    nn.Linear(128,256),
    nn.LeakyReLU(0.1)
)
```
- 类型：全连接（MLP）层，由5层线性层 + LeakyReLU激活组成
- 输入：`input_dim`
- 输出：256维的特征向量，作为后续两个分支的共享特征
- 激活函数：`LeakyReLU(0.1)`。

（2）反卷积生成分支
```python
self.deconv = nn.Sequential(
    nn.ConvTranspose2d(16,32,3,2,1,1),
    nn.LeakyReLU(0.1),
    nn.ConvTranspose2d(32,64,3,2,1,1),
    nn.LeakyReLU(0.1),
    nn.ConvTranspose2d(64,128,3,2,1,1),
    nn.LeakyReLU(0.1),
    nn.ConvTranspose2d(128,64,3,2,1,1),
    nn.LeakyReLU(0.1),
    nn.ConvTranspose2d(64,16,3,2,1,1),
    nn.LeakyReLU(0.1),
    nn.ConvTranspose2d(16,1,3,2,1,1),
    nn.Sigmoid()
)
```
- 类型：转置卷积（反卷积）层，共6层，用于将一维特征向量还原为二维空间输出
- 输入处理：将256维共享特征 `feat` 重塑为 `(-1, 16, 4, 4)`（批量维度 + 通道数16 + 4×4空间尺寸）
- 卷积核/步长/填充：统一使用 `3×3` 卷积核、步长2、填充1、输出填充1
- 输出：1通道的二维张量（`nn.Sigmoid()` 激活，输出值∈[0,1]，符合图像/场分布的取值范围）
- 激活函数：前5层用 `LeakyReLU(0.1)`，最后一层用 `Sigmoid` 归一化输出。

（3）泄漏值回归分支
```python
self.leak_head = nn.Sequential(
    nn.Linear(256,64),
    nn.LeakyReLU(0.1),
    nn.Linear(64,16),
    nn.LeakyReLU(0.1),
    nn.Linear(16,1)
)
```
- 类型：全连接层，用于回归预测标量“泄漏值”（`leak_out`）
- 输入：256维共享特征 `feat`
- 输出：1维标量（无激活函数，回归任务直接输出连续值）
- 结构：3层线性层 + LeakyReLU激活，逐步将256维特征压缩至1维

## 前向传播（`forward`）

```python
def forward(self, x):
    feat = self.shared(x)
    field_in = feat.view(-1,16,4,4)  # 特征向量→二维张量
    field_out = self.deconv(field_in)
    leak_out = self.leak_head(feat)
    return field_out, leak_out
```
- 输入 `x` 经共享层得到256维特征 `feat`
- `feat` 重塑为4×4的二维张量，经反卷积分支输出 `field_out`
- `feat` 直接经泄漏值分支输出 `leak_out`
- 返回两个输出：`field_out, leak_out`


# 2.6 trainer.py
## 训练主程序

```python
# 导入库、配置、工具
import

# ================初始化
#固定随机种子
#选择 GPU/CPU
#创建结果保存文件夹
set_seed()
DEVICE = get_device()
os.makedirs(RESULTS_DIR, exist_ok=True)

# =================读取数据划分文件
with open(data_split.json) as f:
    读取 train/val 文件列表

# ===============创建温度场投影器
projector = TempFieldProjector()

# ================读取训练集、验证集数据
# 解析输入和输出
train_input = np.array(train_input)
train_leak = np.array(train_leak)
train_target = np.array(train_target)

val_input = np.array(val_input)
val_leak = np.array(val_leak)
val_target = np.array(val_target)

# ================数据标准化（缩放到 0~1）
# 归一化函数：MinMaxScaler() 函数
scaler_wc、scaler_temp  

#得到标准化后的工况参数和温度数据，并转换为张量
train_wc_norm >  train_wc
train_temp_norm > train_temp
val_wc_norm  > val_wc
val_temp_norm > val_temp

# ================构建模型、损失、优化器、学习率调整
model = FlowFieldROM()
criterion = MSELoss()
optimizer = Adam()
scheduler = lr_scheduler.StepLR()

# ================训练循环（共 EPOCHS 轮）
for epoch in 每一轮:
    model.train()
    批量读取数据 > 前向预测 > 计算训练误差 > 反向传播更新模型
    
    model.eval()  #82-90行
    验证集误差计算
    
    如果当前模型最好 > 保存模型  #96-103行

#每10个轮次打印一次训练进度
if (epoch+1) % 10 == 0:
    print(f"Epoch {epoch+1:4d}/{EPOCHS:4d} | Train {train_rmse:.6f} | Val {val_rmse:.6f}")

# 最后画损失曲线
plot_loss_curve()
```


# 2.7 predict_ver3.py
## 预测主程序

```python
# 导入库
from config import *

# 创建输出文件夹
field_compare、R2_plots、field_csv

# 第15行：读取测试集
test_files = json["test"]

# 加载训练好的模型
model = torch.load(best_model.pth)

# 遍历每个测试文件，进行预测
for f in test_files:
    解析参数 → 生成真实温度场
    模型预测 → 反标准化得到预测温度场
    计算误差指标
    画对比图
    画R²图
    保存温度场CSV

# 保存所有测试集指标总表
test_metrics.csv
```