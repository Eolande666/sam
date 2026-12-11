# SAM 无人机前景分割

基于 Meta Segment Anything 的人工框选、批量分割实验。保留本地修改的 `segment_anything/automatic_mask_generator.py` 及官方源码；上游基线为 `dca509fe793f601edb92606367a655c15ac00fdf`。


## 项目概览

- **用途**：通过人工框选提示提取无人机前景，辅助制作融合数据所需的掩码。
- **输入**：待分割图片及 SAM 模型权重。
- **输出**：二值掩码和分割效果叠加图。
- **操作方式**：运行单图脚本后拖动鼠标框选目标，按 Enter 确认，按 `r` 重画，按 `q` 退出。

生成的掩码可整理为与前景图片同名的文件，供[泊松融合项目](https://github.com/Eolande666/poisson_image_editing)使用。

## 安装与使用

```bash
python -m pip install -e .
python -m pip install opencv-python matplotlib
python crop_by_hand_try.py
```

运行前修改脚本开头的 `IMAGE_PATH`、`SAM_CHECKPOINT` 和 `DEVICE`；默认设备为 Apple MPS，可按机器选择 CPU/CUDA。自行从上游获取 `sam_vit_b_01ec64.pth`，模型不随仓库上传。

- `crop_by_hand_try.py`：鼠标框选单张图片，生成 `mask.png` 和 `vis.png`。
- `crop_by_hand`：保留原始无扩展名的批处理脚本，可用 `python crop_by_hand` 运行；先调整其中的输入、输出路径。
- `notebooks/`、`scripts/`：上游示例，Notebook 已清除输出。

上游：[facebookresearch/segment-anything](https://github.com/facebookresearch/segment-anything)。安装说明及模型链接见 [原始 README](README.upstream.md)，许可证见 [LICENSE](LICENSE)。本仓库是个人实验整理版。
