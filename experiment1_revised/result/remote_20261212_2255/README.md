# 远端三模型并行训练

远端工作目录为 ubuntu@10.70.7.61 的 ~/casia_20261212_2255，SSH 端口 2013。训练由 tmux 会话 casia2255 启动，与客户端连接独立。仅本机的回传任务依赖本机在线。

| 模型 | GPU | 本地下载目录 |
|---|---:|---|
| BasicCNN | 0 | basic/ |
| SmallResNet | 1 | resnet/ |
| DS-CNN | 3 | dscnn/ |

各网络从头训练 50 轮。类别、划分、批大小 128、学习率及双验证集评分与新版 train_full.py 一致。每个进程独立选择权重并评估该模型的两个测试集。远端使用 6 个训练数据加载进程，公开验证使用 3 个。环境信息与训练脚本见 setup/。

progress.txt 约每三分钟更新。每个模型完成后，本机下载并校验 SHA-256，解包到对应目录，检查 50 轮记录、最终评估和两个权重文件，之后才写入对应的 .complete 标记。transfer.log 记录回传状态。中途掉线会自动重试，电脑睡眠时下载会暂停。已在本地运行的另一份训练与本目录相互独立。

如果本机重启、注销或接收进程退出，远端结果仍保存在服务器。确认没有其他回传进程后，在本目录用 PowerShell 运行以下命令，按提示输入 SSH 密码即可继续接收。脚本无需写入密码文件。

```powershell
$cred = Get-Credential -UserName ubuntu -Message 'SSH'
try {
    $env:CASIA_LOGIN = $cred.GetNetworkCredential().Password
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\fetch.ps1
} finally {
    Remove-Item Env:CASIA_LOGIN -ErrorAction SilentlyContinue
}
```

## 回传后的远端清理

每个模型的压缩包完成 SHA-256 核对后，verify_download.py 将本地解包文件逐个与归档比较，检查 50 轮记录、权重、两个测试集的评估样本数。三个模型全部复核成功后，cleanup.py 检查本次远端目录的绝对路径、目录标识、任务结束标记、文件锁与三个归档的哈希。检查通过后才删除本次创建的 /home/ubuntu/casia_20261212_2255 目录。transfer.log 的 REMOVED_VERIFIED_RUN 表示清理已完成。清理后只保留本地副本。
