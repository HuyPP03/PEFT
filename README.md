# PERT - PEFT Training Pipeline

**P**arameter-**E**fficient Fine-**T**uning cho Vietnamese Language Models

Một pipeline huấn luyện hoàn chỉnh hỗ trợ nhiều phương pháp PEFT (LoRA, QLoRA, DoRA, LoRA+) để fine-tune các mô hình ngôn ngữ tiếng Việt một cách hiệu quả.

---

## 🌟 Tính năng

- ✅ **4 phương pháp PEFT**: LoRA, QLoRA, DoRA, LoRA+
- ✅ **Tối ưu bộ nhớ**: Hỗ trợ quantization 4-bit (QLoRA)
- ✅ **CLI thân thiện**: Giao diện dòng lệnh dễ sử dụng với Typer
- ✅ **Logging đầy đủ**: Theo dõi quá trình training với Rich console
- ✅ **Cấu hình linh hoạt**: Dễ dàng tùy chỉnh hyperparameters
- ✅ **Vietnamese-focused**: Tối ưu cho tiếng Việt với dataset vi-alpaca

---

## 📋 Yêu cầu hệ thống

- **Python**: 3.10+
- **GPU**: NVIDIA GPU với CUDA (khuyến nghị 8GB+ VRAM)
- **RAM**: 16GB+ (tùy thuộc vào phương pháp)
- **Disk**: 20GB+ (cho model và dataset)

---

## 🚀 Cài đặt

### 1. Clone repository

```bash
git clone <repository-url>
cd PEFT
```

### 2. Cài đặt dependencies với uv

```bash
# Cài đặt uv nếu chưa có
curl -LsSf https://astral.sh/uv/install.sh | sh

# Cài đặt dependencies
uv sync
```

### 3. Kiểm tra cài đặt

```bash
uv run main.py --help
```

---

## 📖 Hướng dẫn sử dụng

### Lệnh cơ bản

#### 1. Huấn luyện mô hình

```bash
uv run main.py train --method <method> [OPTIONS]
```

**Ví dụ:**

```bash
# LoRA cơ bản
uv run main.py train --method lora --epochs 3 --batch-size 4

# QLoRA (tiết kiệm bộ nhớ)
uv run main.py train --method qlora --epochs 3 --batch-size 2

# DoRA (độ chính xác cao)
uv run main.py train --method dora --epochs 3 --batch-size 4

# LoRA+ (training nhanh)
uv run main.py train --method lora+ --epochs 3 --batch-size 4
```

#### 2. Xem thông tin về phương pháp

```bash
uv run main.py info <method>
```

**Ví dụ:**

```bash
uv run main.py info lora
uv run main.py info qlora
uv run main.py info dora
uv run main.py info lora+
```

#### 3. So sánh các phương pháp

```bash
uv run main.py compare
```

#### 4. Xem phiên bản

```bash
uv run main.py version
```

---

## ⚙️ Tùy chọn huấn luyện

### Các tham số chính

| Tham số             | Mô tả                                     | Mặc định                                              |
| -------------------- | ------------------------------------------- | -------------------------------------------------------- |
| `--method, -m`     | Phương pháp PEFT (lora/qlora/dora/lora+) | `lora`                                                 |
| `--model`          | Tên hoặc đường dẫn model              | `Qwen/Qwen2.5-3B`                                      |
| `--dataset`        | Tên hoặc đường dẫn dataset            | `bkai-foundation-models/vi-alpaca-input-output-format` |
| `--output, -o`     | Thư mục output                            | `./checkpoints`                                        |
| `--epochs, -e`     | Số epoch                                   | `3`                                                    |
| `--batch-size, -b` | Batch size mỗi device                      | `4`                                                    |
| `--lr`             | Learning rate                               | `2e-4`                                                 |
| `--max-length`     | Độ dài sequence tối đa                 | `512`                                                  |
| `--lora-r`         | LoRA rank                                   | `16`                                                   |
| `--lora-alpha`     | LoRA alpha                                  | `32`                                                   |
| `--wandb`          | Sử dụng Weights & Biases logging          | `False`                                                |
| `--name`           | Tên experiment                             | Tên method                                              |

### Ví dụ nâng cao

```bash
# Custom model và dataset
uv run main.py train \
  --method qlora \
  --model "vinai/phobert-base" \
  --dataset "your-dataset" \
  --epochs 5 \
  --batch-size 2

# Tùy chỉnh LoRA parameters
uv run main.py train \
  --method lora \
  --lora-r 32 \
  --lora-alpha 64 \
  --lr 1e-4 \
  --epochs 3

# Với W&B logging
uv run main.py train \
  --method lora+ \
  --wandb \
  --name "my-experiment" \
  --epochs 3
```

---

## 🎯 So sánh các phương pháp PEFT

| Phương pháp  | Bộ nhớ GPU | Tốc độ   | Độ chính xác | Phù hợp cho             |
| --------------- | ------------ | ----------- | ---------------- | ------------------------- |
| **LoRA**  | ~12GB        | Nhanh       | Baseline         | Mục đích chung         |
| **QLoRA** | ~6GB         | Trung bình | -1%              | GPU hạn chế (<12GB)     |
| **DoRA**  | ~13GB        | Trung bình | +1-3%            | Cần độ chính xác cao |
| **LoRA+** | ~12GB        | Nhanh nhất | +1%              | Cần training nhanh       |

### Khuyến nghị

- 🟢 **GPU < 12GB**: Dùng **QLoRA**
- 🟢 **Cần tốc độ**: Dùng **LoRA+**
- 🟢 **Cần độ chính xác**: Dùng **DoRA**
- 🟢 **Cân bằng/baseline**: Dùng **LoRA**

---

## 📁 Cấu trúc dự án

```
PERT/
├── main.py                      # Entry point CLI
├── pyproject.toml              # Dependencies và metadata
├── README.md                   # Documentation
├── scripts/
│   └── benchmark.py           # Benchmark các phương pháp
└── src/
    ├── peft_training/
    │   ├── config/            # Configuration classes
    │   │   ├── base_config.py
    │   │   └── training_config.py
    │   ├── data/              # Dataset và data collator
    │   │   ├── dataset.py
    │   │   └── collator.py
    │   ├── models/            # Model loader và PEFT config
    │   │   ├── loader.py
    │   │   └── peft_config.py
    │   ├── training/          # Training logic
    │   │   ├── trainer.py
    │   │   └── optimizer.py
    │   └── evaluation/        # Evaluation metrics
    │       ├── evaluator.py
    │       └── metrics.py
    └── utils/                 # Utilities
        ├── logging.py
        └── monitoring.py
```

---

## 🔬 Chi tiết các phương pháp

### 1. LoRA (Low-Rank Adaptation)

**Nguyên lý:**

- Đóng băng weights của base model
- Thêm các ma trận low-rank A và B có thể train được
- W' = W₀ + BA với r << min(d,k)

**Ưu điểm:**

- Giảm 99%+ parameters cần train
- Training và inference nhanh
- Có thể swap nhiều adapters

**Khi nào dùng:**

- Fine-tuning mục đích chung
- GPU memory đủ (>12GB)
- Baseline comparisons

### 2. QLoRA (Quantized LoRA)

**Nguyên lý:**

- LoRA + quantization 4-bit của base model
- Sử dụng NormalFloat4 (NF4) quantization
- Double quantization cho constants

**Ưu điểm:**

- Giảm 50% memory so với LoRA
- Training được trên consumer GPUs (6GB+)
- Loss accuracy tối thiểu (~1%)

**Khi nào dùng:**

- GPU memory hạn chế (<12GB)
- Training models lớn
- Môi trường hạn chế tài nguyên

### 3. DoRA (Weight-Decomposed LoRA)

**Nguyên lý:**

- Phân tách weights thành magnitude và direction
- W' = m · normalize(W₀ + BA)
- Học cả hai components riêng biệt

**Ưu điểm:**

- Độ chính xác tốt hơn (+1-3% so với LoRA)
- Convergence cải thiện
- Training ổn định hơn

**Khi nào dùng:**

- Cần độ chính xác cao nhất
- GPU memory đủ
- Research và experimentation

### 4. LoRA+ (LoRA with Differential Learning Rates)

**Nguyên lý:**

- Sử dụng learning rates khác nhau cho ma trận A và B
- η_B = 16 × η_A (thường)
- Ma trận B học nhanh hơn A

**Ưu điểm:**

- Convergence nhanh hơn 1.5-2x
- Độ chính xác tương đương hoặc tốt hơn
- Rất đơn giản để implement

**Khi nào dùng:**

- Cần training nhanh
- Dự án có deadline gấp
- Muốn hiệu quả của LoRA + tốc độ

---

## 🐛 Troubleshooting

### Lỗi thường gặp

#### 1. Out of Memory (OOM)

**Giải pháp:**

- Giảm `--batch-size`
- Giảm `--max-length`
- Dùng `--method qlora`
- Tăng `gradient_accumulation_steps`

```bash
# Thử với batch size nhỏ hơn
uv run main.py train --method qlora --batch-size 1 --max-length 256
```

#### 2. Import errors

**Giải pháp:**

```bash
# Reinstall dependencies
uv sync --reinstall
```

#### 3. CUDA errors

**Giải pháp:**

```bash
# Kiểm tra CUDA
python -c "import torch; print(torch.cuda.is_available())"

# Clear cache
python -c "import torch; torch.cuda.empty_cache()"
```

---

## 📊 Benchmark

Để benchmark và so sánh các phương pháp:

```bash
uv run python scripts/benchmark.py
```

Script này sẽ:

- Đo memory usage (GPU & CPU)
- Đo training time
- Đo inference speed
- Đưa ra khuyến nghị

---

## 🤝 Đóng góp

Contributions are welcome! Please feel free to submit a Pull Request.

---

## 📝 License

[Thêm license của bạn ở đây]

---

## 📧 Liên hệ

[Thêm thông tin liên hệ của bạn ở đây]

---

## 🙏 Acknowledgments

- [PEFT Library](https://github.com/huggingface/peft) by Hugging Face
- [LoRA Paper](https://arxiv.org/abs/2106.09685)
- [QLoRA Paper](https://arxiv.org/abs/2305.14314)
- [DoRA Paper](https://arxiv.org/abs/2402.09353)
- [LoRA+ Paper](https://arxiv.org/abs/2402.12354)
- [Vietnamese Alpaca Dataset](https://huggingface.co/datasets/bkai-foundation-models/vi-alpaca-input-output-format)

---

## 📚 Tài liệu tham khảo

### Papers

1. **LoRA**: [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
2. **QLoRA**: [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)
3. **DoRA**: [DoRA: Weight-Decomposed Low-Rank Adaptation](https://arxiv.org/abs/2402.09353)
4. **LoRA+**: [LoRA+: Efficient Low Rank Adaptation of Large Models](https://arxiv.org/abs/2402.12354)

### Resources

- [Hugging Face PEFT Documentation](https://huggingface.co/docs/peft)
- [Transformers Documentation](https://huggingface.co/docs/transformers)
- [BitsAndBytes Documentation](https://github.com/TimDettmers/bitsandbytes)

---

**Happy Fine-tuning! 🚀**
