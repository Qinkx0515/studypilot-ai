# 贡献指南

1. 从 `main` 创建短生命周期分支，例如 `feat/web-import` 或 `fix/citation-page`。
2. 不要提交 `.env`、`config.local.json`、数据库、上传文档或任何真实密钥。
3. 安装开发依赖并运行测试：`python -m pip install -e '.[test]' && pytest`。
4. Pull Request 应说明目的、主要改动、验证方式和可能的配置/迁移影响。
5. 一个 Pull Request 尽量只解决一个问题；用户可见行为变更应同步更新 README 或 API 文档。

提交信息建议使用 `feat:`、`fix:`、`docs:`、`test:`、`refactor:`、`chore:` 前缀。
