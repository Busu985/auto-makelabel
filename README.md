# AutoMakeLabel · 石头标注工作台

按 [Issue #2](https://github.com/Busu985/auto-makelabel/issues/2) 实现的 Windows 桌面标注软件：

**图片文件夹 → YOLO 定位 → SAM 分割 → 人工修正 → YOLO 分割数据集。**

## 运行

执行下方安装命令后，双击项目根目录的 **`launch.cmd`** 启动桌面版。首次启动可点击“导入图片文件夹”。使用模型辅助标注时，在“模型设置”选择自己的 YOLO 分割权重和 SAM 权重。

也可在 PowerShell 运行：

```powershell
.venv\Scripts\python.exe -m makelabel --project "D:\path\to\project"
```

Windows 安装（Python 3.11/3.12、uv，GPU 版本需要兼容 CUDA 12.8 的 NVIDIA 驱动）：

```powershell
powershell -ExecutionPolicy Bypass -File install.ps1 -WithModels -DownloadSam
```

只安装人工标注功能可省略 `-WithModels -DownloadSam`。然后在“模型设置”选择自己的 YOLO **分割**模型和相应架构的 SAM 权重。

## 局域网工作台

在装有 AutoMakeLabel 的电脑上，从项目根目录运行。地址应是这台电脑当前的局域网 IPv4，网段应与局域网一致。

```powershell
.\launch-web.ps1 -ListenAddress 192.168.1.12 -Subnet 192.168.1.0/24 -ProjectsDir "D:\path\to\web-projects" -Yolo "D:\path\to\best.pt"
```

脚本输出包含访问码的邀请链接。同一网段的协作者打开浏览器，在“导入图片文件夹”选择自己电脑上的文件夹，可填写项目名称和类别。图片和标注默认保存在主机的 `D:\03_DataSet\AutoMakeLabel-Web`，“打开项目”可继续已保存的项目。也可用 `-Project` 登记一个主机已有项目，用 `-ProjectsDir` 更换网页项目保存目录。主机须保持开机、联网并运行工作台。

网页端可以指定类别、选择主机登记的 YOLO 和 SAM 权重、调整推理参数、运行批量标注和下载 YOLO 数据集 ZIP。导入已有标注时，分别选择对应的原图目录和包含 `project.json`、`annotations` 的项目目录。

桌面版和网页版均可在「导出数据集」中设置验证集比例，并勾选「增强训练集图片」。开启后，填写每张训练图要生成的增强份数（1～20），再选择局部强光、局部阴影、网格光影、色温及对比度、模糊噪声及压缩，或轮换使用这些效果。先划分原图，再增强训练图。启用增强时，内容完全相同的原图归到同一侧。增强图片保持原图尺寸和坐标，逐字复用 YOLO 标签，验证集使用原图。`manifest.json` 记录每张增强图的来源和效果。

两端的「保存到本机」都会将当前项目已保存的标注备份为 ZIP，包含待审核的标注，也可选择打包原图。网页版生成后可右键 ZIP 链接选择「链接另存为」。解压后，`labels` 是 YOLO 分割标签，`annotations` 是可继续编辑的项目标注。桌面版恢复时，在「导入图片文件夹」选择原图目录，再把解压后的 `project.json` 填入「已有标注项目」。

桌面版可打开网页项目的 `workbench\project.json`，两端共用该项目的标注。编辑不同图片可以并行操作。同一张图发生保存冲突时，用“重新载入”查看已保存的最新轮廓，再继续编辑。

## 使用顺序

1. 导入图片文件夹，选择独立的项目保存位置，填写模型类别顺序。单类石头默认 `stone`，类别编号为 `0`。支持中文路径、UNC 共享目录和嵌套子目录。
2. 点击“标注当前图片”或“批量标注未处理图片”。批量任务跳过所有已有处理记录的图片，避免覆盖人工修改。单图重标已有标签时会提示，可以撤销恢复。
3. 检查每块石头的轮廓，删除误标、补注漏检或修正顶点。所有修改都会取消图片的审核状态。
4. 使用 SAM 辅助工具修边：框选或添加正负点 → 生成预览 → 检查黄色虚线 → 采用预览。重新分割选中对象只替换该对象；其他对象保留。
5. “审核并下一张”保存并标记图片已审核。没有任何标签的图片会额外询问是否作为空图保留。
6. “导出数据集”默认只导出已审核图片。生成 `images/train`、`images/val`、对应的 `labels`、`data.yaml` 和来源映射 `manifest.json`。需要至少两张图片；分组划分需要至少两个采集日期/子目录。

默认采用按日期与子目录分组的划分方式，避免同组相邻帧分散到训练集和验证集；实际验证集比例可能偏离目标比例。关闭分组后是固定随机种子的逐图划分，使用前应自行检查相邻帧泄漏。

## 编辑操作

| 操作 | 方法 |
| --- | --- |
| 选择对象 / 编辑顶点 | `V`；重复点击切换重叠对象；拖动白色顶点；双击边线加点；右键顶点删点 |
| 多边形补注 | `D`；单击加点；双击、Enter 或 Shift+D 完成；Backspace 或 Shift+X 回退一点 |
| 自由描边 | `F`；按住左键沿边缘绘制，松开闭合 |
| SAM 框选 | `B`；拖动框住石头，可切换点选继续加提示 |
| SAM 点选 | `T` 或 `P`，左键加前景点，右键加背景点，Alt + 左键点击已有提示点可单独删除 |
| 连续 SAM 标注 | `K` 开启，拖框松手即分割并采用，再按 `K` 或 Esc 退出 |
| 删除选中对象 / 框选删除 | `X` 或 Delete / Shift+B，拖框删除框内完整轮廓 |
| 撤销 / 重做 | `Z` / Shift+Z，也可用 Ctrl+Z / Ctrl+Shift+Z |
| 保存 / 审核下一张 | Ctrl+S / Shift+E 或 Ctrl+Enter |
| 上一张 / 下一张 | `Q` / `E`，也可用 Alt+Left / Alt+Right |
| 放大缩小 / 平移 | 滚轮 / 中键拖动或 Space + 左键拖动 |
| 适应画布 / 清除提示与预览 | `W` 或 Ctrl+0 / `C` 或 Esc |

修改后约 1.5 秒自动保存，也可以手动保存。切图和关闭前会保存有效修改，并提示尚未完成的描边或尚未采用的预览。非法、自相交、越界多边形不会写入标签。

## 数据与模型行为

- **原始图片只读**，项目标注独立保存。修改采用临时文件与原子替换。重新打开时检查图片时间戳和文件大小，避免旧标签套用到被替换的图片。
- 相同文件名、不同扩展名和不同子目录不会覆盖彼此。导出使用唯一文件名和 PNG，清除 EXIF 旋转差异，保持标签坐标和训练图像一致。
- 自动结果先标记为待审核。未识别到石头会明确提示，不会自动当作已确认的空图。
- YOLO 负责定位，SAM 负责生成标注轮廓。YOLO 模型和 SAM 模型均复用；同一张图的 SAM 特征可重复使用。模型在后台线程中顺序调用，进度按当前阶段显示，支持在阶段/批次之间取消。
- 默认识别实现包括整图识别、重叠切块、密集区域递归拆分、轮廓去重和边界复查；仍有歧义时显示复核提示。区域或目标数量超限会报错，避免将截断结果当作成功。
- SAM 一次提示产生多个连通区域时保留各区域并标记复核提示，需要人工判断实例关系；YOLO 多边形标签使用外轮廓，不表示内部孔洞。
- SAM 预测分数和 YOLO 检测置信度含义不同，保存在项目中的 `confidence` 应结合 `source` 理解。

### 关于何总工提供的优化代码

Issue 中的 `fragment_predict()` 返回原图坐标的 CPU 检测框，`masks=None`。本软件按这个接口衔接 SAM，不读取预览图当作训练标签。

共享目录中的旧脚本和 Issue 粘贴片段缺少完整 `FragmentPredictConfig`、`_BatchMaskPredictor` 等实现。因此当前提供的是基于 Ultralytics 公共 API 的可运行切块识别实现，**并未宣称已经原样接入那套优化解码器**。

取得完整优化模块后，可以在“模型设置 → 大图与高级配置”填写 `module:factory` 或 `C:\path\adapter.py:factory`。工厂接收 `yolo_path` 和 `device`，返回提供以下方法的对象：

```python
def fragment_predict(self, img, config=None, progress_callback=None):
    # img: BGR uint8；Results.boxes.data: CPU [x1,y1,x2,y2,conf,class]
    # 可附加 Results.fragment_review = {"approximate": True/False}
    ...
```

外部模块会收到置信度、切块尺寸、推理尺寸、重叠比例、去重阈值、目标数与区域/复查预算配置。提供者必须自己适配其完整依赖，模型调用仍保持串行。

## 已执行验证与当前限制

- 自动化检查覆盖 YOLO 标签往返读写、非法轮廓、原图变更保护、同名文件、负样本、审核筛选、取消导出、撤销审核状态、大图坐标与切块覆盖、密集目标截断保护。
- Qt 交互检查覆盖鼠标绘制、顶点拖动、切图保存、SAM 预览替换与撤销、批量跳过已处理标签。
- 在本机 RTX 4070 Ti SUPER 上，用任务 1 的两张真实图片执行 YOLO＋SAM 自动标注和 SAM 点/框修边，导出后由 Ultralytics `YOLODataset` 实际读取训练/验证图片及分割掩膜。测试自动标签保持“待审核”，没有代替人工确认。
- 当前 `models/stone.pt` 来自指定共享代码目录的 `best.pt`，模型任务为 segment、类别为 rock。两张试验图片分别只得到 1、2 个实例，肉眼可见仍有漏检，**当前权重效果需要进一步评估和优化**。这次实现与检查不代表识别精度已经达标。
- 官方 SAM ViT-B 为通用分割权重；人工审核后的真实标签可用于下一步微调 YOLO。暂未进行训练、精度基准评估或独立 EXE 打包。

运行检查：

```powershell
.venv\Scripts\python.exe -m pytest -q
```

复现模型集成检查（会给尚未处理的前两张图片保存待审核自动标注，并在 `artifacts` 生成测试数据集）：

```powershell
.venv\Scripts\python.exe tools\verify_models.py --images "图片文件夹" --project "项目目录"
```

`artifacts/model-verification.json` 保存模型检查结果，`artifacts/workbench-preview.png` 保存界面预览，`artifacts/app.log` 为运行日志。`requirements-lock.txt` 记录本机验证依赖；GPU PyTorch 从上述官方 CUDA 索引安装。
