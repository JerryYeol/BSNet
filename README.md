# BSNet

基于**图拉普拉斯 + 双锥对数(bicone-log)读出**的多分支时空卷积脑电(EEG)解码模型,支持电极增益一致性自监督训练与 T-session 度校准,面向跨 session / 跨受试的脑机接口分类任务。

> 模型代码位于 [BSNet.py](BSNet.py)。文件中类的命名前缀为 `CSNet_*`(历史命名),对外统一称为 **BSNet**。

## 1. 模型结构

输入 EEG 形状为 `(batch, n_chans, time)`,依次经过:

1. **多尺度空间卷积** — 按通道数选择基 `base_size`(≤64 通道取 2,≤128 取 3,否则 4),多分支 `Conv2d` 提取不同尺度的空间特征,拼接后经合并卷积 + `BatchNorm2d` 压缩到 `spatial_merge` 通道;
2. **多分支时序卷积** — 深度可分离 `Conv2d`(groups=`spatial_merge`),默认核长 `[41, 51, 61]`,每分支扩展 `temporal_expansion` 倍,展平为 `(batch, n_features, time)` 的特征轨迹;
3. **特征图构建** — 每条特征轨迹是一个图节点;边权 `exp(-MSE 距离 / tau²)`,拉普拉斯矩阵 `L = D - A`,图矩阵 `M = L + eps·I`;
4. **双锥对数读出** — `_BiconeLog` 用**一次对称特征分解**同时计算两个矩阵对数分支 `log(M/(I+M))` 与 `-log(I+M)`,取 svec 对称向量化后拼接;
5. **线性分类头** — `fc` 输出类别 logits(输入维数 `2 · n_features · (n_features+1) / 2`)。

反向传播通过**差商公式**实现,避免对特征向量求导;特征值重复时取标量导数极限,数值稳定。

## 3. 依赖与安装

- Python ≥ 3.8
- PyTorch(使用 `torch.linalg.eigh`、`torch.autograd.Function`)

模型文件自包含(仅依赖 `math`、`torch`),直接拷贝 `BSNet.py` 并 import 即可:

```python
from BSNet import PivotMarginGraphBicone
```

## 4. 快速开始

```python
import torch
from BSNet import PivotMarginGraphBicone

x = torch.randn(1, 62, 1000)   # (batch, n_chans, time)
model = CSNet_PivotMarginGraphBicone(n_chans=62, n_class=4)
y = model(x)
print(y.shape)                 # torch.Size([1, 4])
```

注意:`n_chans` 必须与实际数据通道数一致。

## 5. 训练

**标准监督训练(基础模型):**

```python
model = CSNet(n_chans=62, n_class=4)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = torch.nn.CrossEntropyLoss()

model.train()
for eeg, labels in train_loader:          # eeg: (B, 62, T)
    optimizer.zero_grad()
    loss = criterion(model(eeg), labels)
    loss.backward()
    optimizer.step()
```

**一致性自监督训练(主模型及 Consistent/Margin 变体):**

训练时改用 `training_loss`,返回 `(干净样本 logits, 组合损失)`;内部对每条 trial 采样电极增益构造增强视图,并与原视图共享同一批 BatchNorm 统计量:

```python
model = PivotMarginGraphBicone(n_chans=62, n_class=4)
model.train()

for eeg, labels in train_loader:
    optimizer.zero_grad()
    logits, loss = model.training_loss(eeg, labels, criterion)
    loss.backward()
    optimizer.step()
```

**T-session 度校准(跨 session 迁移):**

先用无标签的 T-session 数据拟合节点度统计,再继续训练或微调:

```python
model.eval()
with torch.no_grad():
    model.fit_degree_calibration(t_batches)   # 任意可迭代的无标签 EEG batch
model.train()
```

## 6. 超参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `n_chans` | — | EEG 通道数(必填,决定空间卷积结构) |
| `n_class` | 4 | 类别数 |
| `spatial_expansion` | 240 | 空间特征图扩展宽度 |
| `spatial_merge` | 32 | 空间特征压缩后通道数 |
| `filters` | `[41, 51, 61]` | 时序卷积核长列表 |
| `temporal_expansion` | 2 | 时序通道扩展倍数 |
| `gain_limit` | 1.1 | 电极增益增强幅度上限(≥1) |
| `graph_weight` | 1.0 | 图一致性正则权重(≥0) |
| `margin_weight` | 0.25 | 间隔保持正则权重(≥0) |
| `degree_gamma` | 0.25 | 度校准强度(0 = 关闭,≥0) |
| `degree_delta` | 1e-3 | 度 IQR 平滑项(>0) |

图构建相关的 `graph_tau`(=1.0)与 `graph_eps`(=1e-3)为模块属性,可在构造后直接修改。

## 7. 注意事项

- `training_loss` 必须在 `model.train()` 状态下调用,否则抛 `RuntimeError`;
- `fit_degree_calibration` 必须在 `model.eval()` 状态下调用,且 T-session 数据不能为空;
- 输入形状固定为 `(batch, n_chans, time)`;标签可为类别索引(1 维)或 one-hot,视损失函数而定;
- `_BiconeLog` 依赖对称特征分解,建议保持 float32 训练。

## 8. 冒烟测试

```bash
python BSNet.py
# torch.Size([1, 4])
```

文件自带 `__main__` 测试:62 通道、1000 采样点、4 类。
