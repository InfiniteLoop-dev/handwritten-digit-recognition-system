# 手写数字识别系统

## 在这台电脑上使用

双击 **start.cmd**，等模型加载完毕后，在左侧书写一个数字或上传图片，再点「识别」。识别成功后可清空画板继续输入。建议使用背景均匀、边缘留白的单个数字。程序没有多位数字分割功能。

默认使用 CNN。启动器调用项目内的 `.venv312`。在 PyCharm 中运行时，请将解释器选为本项目的 `.venv312\Scripts\python.exe`，运行 `main.py`。原有的两个 Python 3.14 环境没有修改。

| 在项目目录中运行 | 功能 |
| --- | --- |
| `.\start.cmd` | CNN 识别 |
| `.\start.cmd --model mlp` | MLP 识别 |
| `.\start.cmd --demo` | 旧版界面演示，固定返回 7，记录只在本次有效 |
| `.\.venv312\Scripts\python.exe -m unittest -v` | 接口、预处理、实际模型、界面及历史测试 |
| `.\.venv312\Scripts\python.exe -m unittest test_history -v` | 单独运行 9 项历史模块测试 |
| `.\.venv312\Scripts\python.exe evaluate.py` | 标准 MNIST 测试 |
| `.\.venv312\Scripts\python.exe evaluate.py --uploads` | 对同一批图片逐张调用上传预处理后评估 |

正式模式在本机离线识别。两个模型共用项目目录的 `history.json`，首次成功保存时自动创建。记录包含本地时间、预测数字和置信度，最新记录排在最上方。图片和模型名不会写入历史。旧版程序保存的记录可直接读取。

清空画板不影响记录。确认「清空历史」会删除历史文件，下一次成功识别时重新创建。若文件受损，程序提示读写失败并保留预测结果。需要找回记录时，请先备份文件再处理。请单实例运行，避免同时写入历史。

## 测试结果

2026-12-15 在本机用原始模型权重评估，每行均使用 10,000 张 MNIST 测试图。

| 输入方式 | CNN | MLP |
| --- | ---: | ---: |
| 标准测试集，仅调整形状和归一化 | 9,884（98.84%） | 9,697（96.97%） |
| 模拟上传，原始外框居中 | 9,489（94.89%） | 7,796（77.96%） |
| 模拟上传，增加笔迹重心居中 | 9,823（98.23%） | 9,483（94.83%） |

模拟上传使用 MNIST 灰度图，经过与画板相同的 `preprocess_image`。这组结果用于比较预处理方法，调整时已参考同一测试集，不能当作独立手写样本的准确率。可另收集带人工标签的真实手写图片，复用一个 `DigitPredictor.load()` 实例逐张调用 `predict(image)`，不会写入历史。

`training_history.csv` 保留原始训练和验证数据。CNN_16 与 MLP 标记为选中，CNN_32 仅有训练记录。第 5 轮的 CNN_16、MLP 验证准确率分别约为 98.77%、97.38%，与上表测试指标分开统计。

## 模块说明

- `preprocessing.py` 提供 `process_canvas(arr)`。白底深色笔迹反色，阈值 30，按比例缩放到最长边 20 像素，放入 28 × 28 画布。新增的 `preprocess_image(image)` 适配 Pillow 图片、正反色和透明背景，再按笔迹重心平移，不截断笔迹。输出为形状 (1, 28, 28, 1) 的 float32 数组，像素只归一化一次。修复了原稿中 `x_text` 拼写导致测试图保存为原始数组的问题。只有主动调用 `dataset()` 才导出四个 .npy 文件。
- `predictor.py` 和 `main.py` 负责模型预测和系统集成。启动时只加载选定模型一次。预测时检查输入和输出，返回数字和 0 到 9 的概率。每次成功识别保存一次，历史写入失败仍显示结果。
- `history.py` 负责保存、读取和清空本地识别记录。
- `gui.py` 提供画板和图片上传功能。每次识别由 `main.py` 保存一次结果。

## 在其他 Windows 电脑上配置

使用 64 位 Python 3.12，包含 Tkinter。安装当前版本的 Microsoft Visual C++ x64 运行库。在项目目录的 PowerShell 中执行以下命令。

```powershell
py -3.12 -m venv .venv312
.\.venv312\Scripts\python.exe -m pip install -r requirements.txt
.\start.cmd
```

本机测试环境为 Python 3.12.10、TensorFlow 2.22.0、Keras 3.15.1。因本机系统运行库较旧，在本机项目虚拟环境的 TensorFlow 目录内补充了经 Microsoft 签名的 `msvcp140.dll`、`msvcp140_1.dll` 和 `vcruntime140_threads.dll`。虚拟环境内的 `sitecustomize.py` 仅为该环境启动的进程添加运行库查找路径，未修改系统目录或全局 PATH。重建环境后如出现 DLL 加载错误，请检查 x64 运行库。源码包不包含虚拟环境或 Windows 运行库。

评估脚本首次运行需要联网获取 MNIST，默认缓存在 `tmp/keras/datasets`。本机已缓存。普通识别和自动化测试无需下载数据。
