# AstrBot / QQ 语料采集插件

把**明确同意采集**的 QQ 群文本转发到本机 MoonShadow 语料服务，供后续训练使用。

> 隐私优先：插件默认关闭；只采集群聊；必须填写群白名单；必须显式打开
> `consent_confirmed`。不要采集私聊，不要在成员不知情时启用。请先确认当地法律和
> 群规允许，并在群里发布采集说明与退出方式。

## 1. 启动本机接收服务

```bash
cd MoonShadowAI-v1-fast
python3 moonshadow.py ingest --token "换成随机长字符串" --port 8765
```

服务默认只监听 `127.0.0.1`，数据写入 `data/collected/messages.jsonl`。

## 2. 安装 AstrBot 插件

把本目录下的 `astrbot_plugin_moonshadow_collect/` 整个复制到 AstrBot 的
`data/plugins/` 目录，重启 AstrBot。

QQ 登录、OneBot/NapCat 连接由 AstrBot 负责，本插件只负责转发已授权的群文本，
不会登录 QQ，也不会自动回复。

在 AstrBot WebUI 的插件配置里填写：

- `enabled`: 打开
- `consent_confirmed`: 打开（确认已获得群成员同意）
- `endpoint`: `http://127.0.0.1:8765/v1/ingest`
- `token`: 与启动服务时一致
- `group_allowlist`: 要采集的 QQ 群号，逗号分隔

## 3. 导出为训练语料

```bash
python3 scripts/build_corpus.py --include-collected
python3 moonshadow.py train --data data/v2_corpus.txt ...
```

## 采集边界

- 仅群聊，且必须在白名单里；
- 过滤 URL、邮箱、电话、长数字、@ 提及；
- 服务端对群号和发送者做加盐哈希，不保存原始 QQ 号；
- 去重、长度过滤；
- 原始消息内容只保存在本机 `data/collected/messages.jsonl`，不会自动上传；
- 删除采集数据：删除 `data/collected/` 即可。
