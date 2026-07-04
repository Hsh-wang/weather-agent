# 气象信息解读助手

技术组 T1「知识检索问答/RAG」演示版。应用基于本地 PDF 知识库，提供气象参数、气象预警、气象预报和 AI 气象模型的问答解读，并展示可复核的引用来源。

## 功能

- 启动时自动扫描项目内 `气象Agent资料包`
- 使用 `pypdf` 抽取 PDF 文本
- 按页和段落切分知识块
- 用关键词重叠、术语加权、来源加权和 FAQ 段落匹配做检索
- 回答优先采用知识库中的 FAQ 专业解释和通俗解释
- 引用依据优先展示 FAQ 中整理的外部资料来源
- 明显超出知识库范围的问题会拒答，避免误导
- 页面支持动态候选问题、历史记录和本地/大模型状态提示

## 项目结构

```text
.
├── app.py
├── requirements.txt
├── smoke_test.py
├── Procfile
├── render.yaml
├── runtime.txt
├── README.md
└── 气象Agent资料包/
```

## 本地运行

安装依赖：

```bash
pip install -r requirements.txt
```

启动服务：

```bash
python app.py
```

然后打开：

```text
http://127.0.0.1:8000
```

在 Codex 本地环境中，也可以使用 bundled Python：

```bash
/Users/hongsheng/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 app.py
```

## 环境变量

```text
HOST=127.0.0.1
PORT=8000
WEATHER_AGENT_KB_DIR=气象Agent资料包
LLM_API_KEY=
LLM_QUOTA_EXHAUSTED=
```

部署到 Render/Railway 时建议设置：

```text
HOST=0.0.0.0
```

`PORT` 通常由平台自动注入，不需要手动设置。

## Render 部署

在 Render 新建 Web Service，连接 GitHub 仓库后使用：

```text
Build Command: pip install -r requirements.txt
Start Command: python app.py
```

环境变量：

```text
HOST=0.0.0.0
```

项目也提供了 `render.yaml`，可以在 Render 中使用 Blueprint 方式部署。

## Railway 部署

在 Railway 选择 Deploy from GitHub Repo，连接仓库后使用：

```text
Start Command: python app.py
```

环境变量：

```text
HOST=0.0.0.0
```

Railway 会自动提供 `PORT`。

## 测试

```bash
python smoke_test.py
```

重点验证：

- 能读取更新后的 PDF 知识库
- FAQ 问题能命中正确答案
- 超出知识库范围的问题不会编造
- 引用依据不会错误展示内部 FAQ 文件路径

## 演示问题

- 降水概率 70% 是不是一定会下雨？
- 预警中的“预计”“可能”和“局地”分别是什么意思？
- 预警发布后为什么还会升级或降级？
- GraphCast 和传统数值天气预报有什么不同？
- Pangu-Weather 这类 AI 气象模型有什么优势？
- 天空为什么是蓝色的？

## 比赛说明写法

作品名称：气象信息解读助手

所属赛道：技术组 T1，知识检索问答/RAG

一句话介绍：把天气预报、预警、气象指标和 AI 气象模型资料转化为可理解、可引用、可复核的结构化解读。

关键能力：PDF 知识库抽取、知识块切分、本地检索、FAQ 精准匹配、引用来源、资料不足拒答。

