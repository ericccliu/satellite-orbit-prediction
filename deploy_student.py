"""
Optional QAT/TensorRT preparation for the lightweight student model.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch

from config import config, logger
from distilled_dataset import DistilledSotaDataset
from student_model import LightweightStudentSTGNN
from graph_construction import SatelliteGraphBuilder
from predict_student import build_student_model_from_checkpoint, load_student_checkpoint

try:
    import torch_tensorrt  # type: ignore
except Exception:  # pragma: no cover
    torch_tensorrt = None


def parse_args():
    parser = argparse.ArgumentParser(description="学生模型 QAT + Torch-TensorRT 处理")
    parser.add_argument("--student-checkpoint", type=str, default=config.STUDENT_MODEL_PATH)
    parser.add_argument("--distill-file", type=str, default=config.STUDENT_DISTILL_FILE)
    parser.add_argument("--output", type=str, default="models/student_model_quantized.pth")
    parser.add_argument("--qat-steps", type=int, default=0, help="QAT 微调步数（0 表示跳过）")
    parser.add_argument("--tensorrt", action="store_true", help="尝试使用 Torch-TensorRT 编译")
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    logger.info("部署学生模型：device=%s", device)

    if not Path(args.student_checkpoint).exists():
        raise FileNotFoundError(f"未找到学生模型权重: {args.student_checkpoint}")

    builder = SatelliteGraphBuilder(strategy=getattr(config, "GRAPH_STRATEGY", "hybrid"))
    dataset = DistilledSotaDataset(
        distilled_file=args.distill_file,
        graph_builder=builder,
    )
    data = dataset.get_full_graph_data()

    checkpoint = load_student_checkpoint(args.student_checkpoint, map_location='cpu')
    model = build_student_model_from_checkpoint(
        checkpoint,
        input_dim=data.x_history.size(-1),
        seq_len=data.x_history.size(1),
        pred_len=data.y_teacher_labels.size(1),
        default_hidden_dim=config.STUDENT_HIDDEN_DIM,
        device=device,
    )

    if args.qat_steps > 0:
        logger.info("开始 QAT 微调，steps=%d", args.qat_steps)
        try:
            model.qconfig = torch.quantization.get_default_qat_qconfig('fbgemm')
            torch.quantization.prepare_qat(model, inplace=True)
            model.train()
            optimizer = torch.optim.Adam(model.parameters(), lr=config.STUDENT_LR)
            batch = data.to(device)
            for step in range(args.qat_steps):
                optimizer.zero_grad()
                pred = model(batch)
                loss = torch.nn.functional.mse_loss(pred, batch.y_teacher_labels)
                loss.backward()
                optimizer.step()
            model.eval()
            quantized = torch.quantization.convert(model.cpu())
            logger.info("QAT 转换完成。")
        except Exception as exc:  # pragma: no cover
            logger.warning("QAT 未能执行：%s", exc)
            quantized = model.cpu()
    else:
        quantized = model.cpu()

    quantized_path = Path(args.output)
    quantized_path.parent.mkdir(parents=True, exist_ok=True)
    if checkpoint['legacy']:
        logger.warning(
            "Saving a legacy raw deployment state_dict without inferred scale metadata; "
            "future inference must again supply an explicit legacy contract."
        )
        output_checkpoint = quantized.state_dict()
    else:
        output_checkpoint = dict(checkpoint['payload'])
        output_checkpoint['model_state_dict'] = quantized.state_dict()
    torch.save(output_checkpoint, quantized_path)
    logger.info("量化/基础模型已保存：%s", quantized_path)

    if args.tensorrt:
        if torch_tensorrt is None:
            logger.warning("未安装 torch_tensorrt，跳过编译。")
        else:
            logger.warning("当前 PyG Data 输入尚未与 Torch-TensorRT 集成，暂不执行编译。")


if __name__ == "__main__":
    main()
