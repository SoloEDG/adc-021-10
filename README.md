# 分布式对比学习训练引擎 · adc-021

Python 3.9+ / NumPy 2.0.2，CPU 实际独立进程。`make check`、`make demo`、`make bench`；先 `python3 -m pip install -r requirements.txt`。合成数据，无现实个人数据，原创实现，MIT。

当前语义是每次成对发生各有一个正配对。不同发生即使两侧实体名称重复也保留各自的位置；只有同一 occurrence、相同内容的重传由登记器去重，冲突拒绝。不是默认的实体级多正样本目标。JSONL 每行包含 occurrence/left_id/right_id 三个非空身份，left/right 为有限浮点向量；两侧维数分别一致。一条发生的左右输入总是一起分派。

双塔为独立两层全连接：第一层仿射及 tanh，第二层线性，输出除以平方和加 1e-12 后的平方根。参数采用 float64。log_scale 为可训练的对数逆温度，支持 [-12,12]；初值1。得分是两侧编码向量内积乘 exp(log_scale)。每个方向的目标是每次发生正确搭档的负对数归一概率，各方向对全部实际发生取平均，再平均两方向。所有发生都参与负样本集合；填充位置不存在。空批不执行更新，空进程仍参与协议。分片是同一批发生的连续片段，可任意不等长。

Adam 无权重衰减，默认 lr=.001，beta1=.9，beta2=.999，epsilon=1e-8，偏差修正按实际更新步计数。所有参数及log_scale、两类矩和步号一起形成新状态；输入旧State不原地改变。浮点归约不承诺逐位相同：公开验证以绝对误差1e-11核对参数/梯度，微扰梯度按1e-6中心差分核对。测试的更小例可收紧误差，但不扩展公开模型定义。

职责及所有权：pairs保存接受的发生及冲突规则；schedule划分逻辑批和真实分片；towers拥有本地编码激活与反向导数；transport管理步/阶段消息与公共超时边界；objective为本进程锚点产生全局键导数；gradients合并导数并取回所属输入行；state维护完整Adam候选并提交；checkpoint持久化完整步的自校验状态。engine连接它们，CLI不是独立能力模块。

worker_traced_peak_bytes 从接收本步原始输入和模型后开始，覆盖编码、交换、目标、导数回传及参数梯度生成的全部Python/NumPy分配，初始输入/模型不计入。在最终参数梯度发送完成后停止，包含其序列化缓冲；随后只发送峰值数字。缓存释放后才接受下一步；不等同于RSS。父进程工作集须由调用方从 step 调用前开始单独追踪。

每个工作进程编码自己的原始输入；向协调进程发布特征。协调进程向各进程分发完整特征，进程只计算自己的锚点损失，但为全局键产生导数。协调进程合并后将各行导数传回拥有编码激活的进程，该进程再反传到参数。原始输入由入口调度，交换阶段不再传播原始向量。参数导数最终汇合才执行一次更新。进程失败不返回部分更新，回收整组工作进程，下一步重新建立连接。整步检查点支持更换进程数恢复；步内（一个训练步尚未完成时）不做状态迁移，坐标迁移只在已确认完整步之间发生，见下节。

## 嵌入坐标迁移（adc-021 迭代）

服务侧要求更换双塔输出坐标时，不必再单独手改投影权重：`contrastive/coords.py` 提供有限且可验证正交的坐标变换（符号置换、二维旋转块、QR 稠密正交、“稠密正交×二维旋转”），`contrastive/migration.py` 把一份**已确认完整步**状态与同一个 `Q`（两塔共用）迁移为带坐标说明的 `CoordinateState`；迁移不推进 `step`、不消耗训练步、不改动输入 State。检查点升级为 `adam-v2-coords`（`checkpoint.save/load` 自动识别，旧 `adam-v1` 仍可加载并按恒等坐标继续），原子写入（临时文件+fsync+rename）。

坐标约定为行向量 `y_new = y_old @ Q`，`QᵀQ = QQᵀ = I`；投影 `w2_new = w2 @ Q`，特征梯度 `g_new = g_old @ Q`、回映 `g_old = g_new @ Qᵀ`。正交变换保持内积、归一化、双向 NLL 目标与原始输入导数（`towers.input_gradient`）不变。

关键语义：Adam 的逐元素二阶矩 `v` 是各参数梯度平方的 EMA，对**稠密**坐标混合不正交协变（只有符号置换/坐标重排是精确协变）；仅把 `w2/m/v` 直接乘 `Q` 后继续原有 Adam，三步后参数会偏离“不迁移参考逐完成步转换到新坐标”的轨迹约 1e-3 量级，无法满足 1e-10。因此本实现把**权威 Adam 状态保留在原规范坐标帧**（原始 `State` 的参数、`m`、`v`、步号与 log_scale 矩完全连续，优化器语义与超参不变），`CoordinateState.params/m` 提供新坐标下的可见视图；坐标感知的 `Trainer.step`/`reference` 让工作进程在新坐标中编码与反传，汇合后的可见帧 `w2` 梯度经 `@Qᵀ` 映射回规范帧再调用原有 `state.commit`。于是继续训练得到的可见投影与全部参数，逐step 等于不迁移参考在每步完成后转换到新坐标的结果——任何正交 `Q`、连续两次迁移（链合成 `Q_total=Q1@Q2`）都成立，float64 实测对应误差 ~1e-16。交付物是可继续计算、可再次保存/恢复的完整 Adam 状态加版本化坐标说明（`CoordinateSpec` 含合成 Q、逐次变换记录与哈希，加载时重验正交与链合成），不是只返回转换权重。

多进程可见性：每个训练步的 start 帧携带 `{version,hash,dim}` 坐标栅栏记录，工作进程在 features 回帧中回执所用坐标版本；父进程 `check_feature_versions` 要求三个进程同一步只有同一版本，否则中止会话且不提交更新（异常路径回收整组进程，原 `CoordinateState` 指纹不变，下一步可重建连接）。迁移只在步间同步点进行：先校验 Q 与状态完整性，再原子落盘新检查点，之后才发布新版本；非正交 Q、状态不完整或哈希损坏时直接报错，目标文件不生成，原检查点（含原地迁移场景）字节不变且仍可 `load` 训练。迁移本身只新增 16×16 的 Q 与链元数据，不复制 Adam 状态，tracemalloc 峰值远低于“同时保留迁移前后两套完整训练状态”的参照，也不重放任何历史输入。

入口与验收：

```python
from contrastive.checkpoint import load, migrate_checkpoint
from contrastive.migration import migrate_state
from contrastive.coords import dense_orthogonal_with_rotation
from contrastive.engine import Trainer, reference

ck = load('complete_step.json')                 # adam-v1 或 adam-v2-coords
Q  = dense_orthogonal_with_rotation(16, seed=129, angle=0.73)
coord = migrate_state(ck, Q, kind='dense-rot') # 内存迁移；step 不变
with Trainer(3) as tr:
    coord, report = tr.step(coord, pairs)      # 坐标感知分布式 Adam
migrate_checkpoint('complete_step.json', Q, 'migrated.json')  # 原子文件迁移
```

命令行：`python3 -m contrastive.migrate_cli -i ck.json -o new.json --transform dense-rot:129:0.73`，或 `--q-file Q.json`（二维矩阵或 `{"Q":[...]}`）。

固定验收口径（种子129、512对、隐藏64、嵌入16、三进程、1e-10）由 `tests/test_migration.py` 覆盖：符号置换、含二维旋转的稠密正交、两次连续迁移（中间含一个训练步）；迁移当时的相似度矩阵、两个方向目标与原始输入导数；迁移后三步每一步的参数与参数导数对“不迁移参考 `reference` 链逐step `@Q`”的绝对差；坏 Q/不完整状态/损坏检查点的原子失效；崩溃工作进程不发布部分更新与版本栅栏；v2 检查点往返与再次恢复；迁移峰值内存上限；CLI。独立报告入口 `python3 benchmarks/migration_acceptance.py`（退出码非零即未达标）；本机实测三类场景三步参数/导数最大绝对差均 ≤ 2.3e-16，迁移时不变量 ≤ 9.8e-16。`make check` 现运行 27 个测试。

当前保留的扩展空间：实体级多对多正样本和矩形候选集合；受约束的编码激活保存/再计算与大批目标工作集。当前完整激活和每片锚点得分均保留到反向；没有把这些扩展答案预写进基线。

基准口径固定单线程数值后端；预热一次，记录五轮，中位数。进程启动不计入热训练计时。tracemalloc包含Python和NumPy追踪的分配，只表示对应进程被追踪的工作集，不是整机RSS；RSS单独报告且macOS单位为字节、Linux为KiB。不得把父进程峰值当作全进程峰值。所有原始轮次保留，不挑最快一次。本机CPU结果不能推称论文GPU成绩。

背景：[DisCo-CLIP](https://arxiv.org/abs/2304.08480)。只参考领域思想，未复制官方代码。项目不要求访问作者审计、技能或历史答案。

已知待解数值缺口：当一侧输入全部为零、双塔初始化隐藏偏置为零时，完整批与不同分片的微小浮点归约残差可经归一化和Adam放大；三步参数差可超过普通负载的1e-11阈值。当前基线未声称通过这一极端输入的多步一致性验收。诊断入口 `python3 benchmarks/diagnose_zero.py` 返回实际差异；不把诊断的成功运行误作数值一致性通过。此缺口未用另一题答案预先修复。
