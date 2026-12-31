# 魔搭 AI 公开赛 2027（AI Hackathon Tour 2027）报名与提交指南

> **重要时间节点**
> - **选手报名截止**：**2027 年 1 月 10 日 18:00（北京时间）**（滚动初筛，越早提交越早拿到立项资格 + 官方免费算力/Token + 导师对接）
> - **官方报名入口**：https://modelscope.cn/events/455/signup （赛事总览：https://modelscope.cn/active/AIHT2027）
> - **作品交付**：2027 年 3 月上旬（须在 **GitHub** 与 **魔搭社区 ModelScope** 同步开源并互附链接）

---

## 一、推荐填报课题

- **方向**：方向八 · 大模型数据（Data-Centric AI）
- **课题**：**构建 Agent 长程推理数据的开源工具——将真实科研或工业工作空间转化为可重置的 Agent 任务，沉淀高质量训练数据与评测基准**（北京大学 DCAI@PKU / OpenDCAI 社区 张文涛老师团队指导）
- **参赛形式**：**1 人独立参赛**（赛事明确欢迎 1 人独立出战）
- **费用**：0 元免费，入围立项后可申请官方免费算力与 Token 支持。

---

## 二、报名表直接复制文案

### 1. 项目名称
**ResetForge：面向真实科研与工业工作空间的可重置 Agent 任务与长程推理数据合成引擎**

### 2. 一句话简介
借鉴 OpenDCAI / DataFlow 算子范式（`__init__` + `run`），将任意真实科研实验仓与工业数据处理工作空间毫秒级封装为 SHA-256 可验证重置的沙箱任务，并一键采集、过滤、导出 SFT / DPO / RLVR（GRPO）长程推理训练数据与 One-Eval 兼容评测基准。

### 3. 技术方案与已完成原型进展（用于初筛脱颖而出）
> 我们在报名阶段已经完成**可运行、零外部付费依赖、测试全绿**的开源基础引擎 `ResetForge v0.1`：
> 1. **内容寻址快照与毫秒级确定性重置引擎（`WorkspaceSnapshotManager`）**：对真实科研/工业目录构建全文件 SHA-256 清单，支持受限路径防越界（Sandbox Guard）、精确文件级 Diff 审计，以及每次评测后 100% 字节级一致的毫秒级硬重置验证。
> 2. **DataFlow 风格任务合成与轨迹过滤算子库（`operators.py`）**：统一 `BaseOperator(__init__, run)` 接口，内置 `BugInjectionOperator`（可控代码缺陷注入）、`PipelineDriftOperator`（跨文件 Schema/配置漂移注入）、`ReproAuditOperator`（科研复现审计故障注入）及 `TrajectoryFilterOperator`（按确定性 Verifier 结果、步数下限、工具死循环率与重置一致性自动清洗）。
> 3. **受限工具沙箱与多后端 Agent 接入（`WorkspaceEnv` + `OpenAICompatibleAgent`）**：提供 6 类安全工作空间工具，内置离线零成本诊断求解器（用于端到端回归与黄金轨迹生成）以及零依赖 OpenAI 兼容接口（可直接接入魔搭 API / Qwen / DeepSeek / 本地 vLLM & SGLang）。
> 4. **内置 3 大真实域 × 9 道分层长程任务基准 + 一键多格式导出**：覆盖科研实验复现（`sci_repro`）、工业 IoT 传感器 ETL（`iot_etl`）、微服务账单结算核对（`billing_audit`），支持一键导出 SFT（OpenAI messages JSONL）、DPO 偏好对 JSONL 与 RLVR/One-Eval 评测集 JSONL。
>
> **立项后 2 个月迭代计划（至 3 月上旬）**：
> - 接入更多真实开源科研/工业仓库（扩展至 50+ 可重置长程任务，支持 Git Commit 回溯自动抽取真实 Issue/PR 为可重置沙箱）；
> - 申请官方免费算力与 Token，在 Qwen / DeepSeek 等开源模型上跑大规模多轮轨迹采样、DPO/GRPO 后训练实验与消融评测报告；
> - 与 OpenDCAI / DataFlow 及 One-Eval 生态深度对接并提交社区 PR。

---

## 三、你的 3 步操作清单（预计 3 分钟）

1. **推送代码到 GitHub**：告诉我一声“推到 GitHub”，我可直接用你已授权的 `PrairieSparks` 账号建公开仓库并推送；
2. **同步到魔搭社区**：登录 https://modelscope.cn 创建同名模型/创空间/项目页，粘贴 GitHub 仓库链接并互相引用；
3. **提交报名表**：打开 https://modelscope.cn/events/455/signup ，选 **方向八 · 大模型数据（OpenDCAI@PKU）**，把上面的文案和 GitHub 链接贴进去提交，等滚动初筛通过即可进入正式实战领算力！
