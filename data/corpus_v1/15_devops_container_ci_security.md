# AI 应用容器化部署与 DevSecOps 发布安全规范

## 第一章 容器镜像与运行时加固

### [DEVSEC-01] 最小化多阶段构建与非 Root 运行
AI 后端服务（FastAPI / MCP Server / Worker）构建 Docker 镜像时，必须采用 Multi-stage Build 剔除编译期工具链与测试凭据，并在 Dockerfile 中创建独立非特权用户（非 root）运行主进程，降低容器逃逸风险。

### [DEVSEC-02] 禁止将密钥与 .env 文件打入镜像层
`.gitignore` 与 `.dockerignore` 必须同时排除 `.env`、`*.pem`、`storage/*.db` 与本地缓存目录；任何包含硬编码 API Key 的提交须在 Git pre-commit 钩子与 CI 秘密扫描阶段被强制拦截。

### [DEVSEC-03] 容器资源配额与健康检查探针
`docker-compose.yml` 与 Kubernetes 部署清单必须为每个 AI 服务与向量库容器配置 CPU/内存 `limits` 上限以及 `/health` 存活与就绪探针，防止向量索引加载或批处理 OOM 导致宿主机雪崩。

### [DEVSEC-04] 内网服务最小暴露面原则
向量数据库（Milvus 19530）、对象存储（MinIO 9000）、元数据存储（etcd）与内部 MCP Server 严禁直接绑定公网 `0.0.0.0` 端口暴露至互联网；仅允许通过统一反向代理（Nginx / API 网关）对外暴露经过鉴权的 HTTPS 入口。

## 第二章 CI/CD 质量门禁与变更审计

### [DEVSEC-05] 自动化单测与静态代码安全扫描（SAST）
每次代码合入主干前，CI 流水线必须自动运行 `pytest` 单元测试（覆盖核心护栏、状态机与边界异常）、代码规范检查（`ruff`）以及静态代码安全扫描（SAST），拦截硬编码凭据、命令注入（`os.system` / `eval`）与不安全反序列化（`pickle.loads`）。

### [DEVSEC-06] 依赖版本锁定与可复现构建
生产项目必须使用 `pyproject.toml` 配合锁文件精确声明依赖版本范围，并在隔离虚拟环境或容器内验证全量依赖可复现安装，避免线上与本地因 SDK 大版本升级（如 MCP / LangGraph 破坏性变更）导致运行崩坏。

### [DEVSEC-07] 生产变更双人复核与灰度回滚演练
涉及安全护栏规则、MCP 工具权限白名单、数据库连接策略与知识库主版本的生产变更，必须经过至少 1 名资深研发或安全工程师 Code Review 批准，且每季度演练一次知识库与服务镜像回滚预案。

### [DEVSEC-08] 不可篡改安全审计日志归集
容器标准输出的结构化 JSON 安全事件日志（如提示词注入拦截、MCP 越权尝试、确定性校验降级回退）须实时归集至独立只读日志中心，确保攻击者即使入侵应用节点也无法抹除入侵痕迹。
