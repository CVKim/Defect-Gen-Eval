---
# Defect Generation Evaluation Metrics code

````markdown
# Defect-Gen-Eval

A specialized tool for evaluating the quality and diversity of **Anomaly Image Generation** models. This library is designed based on the motivations of **AnomalyDiffusion (Duan et al. 2023)**, providing reliable metrics even in scenarios with limited anomaly data.

## 🚀 Key Features

- **Quality & Diversity Assessment**: Measures not only the visual quality of generated images but also the intra-class variation.
- **Optimized for Industrial Datasets**: Prioritizes **IS** and **IC-LPIPS** as primary metrics, addressing the instability of FID/KID when dealing with small sample sizes common in industrial defect detection.
- **Flexible Path Templating**: Automatically discovers complex dataset structures using `{categories}` and `{classes}` placeholders.

## 📊 Supported Metrics

1. **IS (Inception Score)**: Evaluates image quality and clarity (No reference data required).
2. **IC-LPIPS (Intra-cluster pairwise LPIPS)**: Measures the distance between images within the same class to assess diversity.
3. **FID (Frechet Inception Distance)**: Calculates the distance between the distribution of real and generated images (Requires reference data).
4. **KID (Kernel Inception Distance)**: Provides a more stable distribution comparison than FID for small datasets using a polynomial kernel.

## 🛠 Setup

Install the required dependencies:

```bash
pip install torch torchvision torchmetrics lpips tqdm numpy Pillow
```
````

## 💻 Usage

Run the evaluation script with the following command:

```bash
python evaluate_generation.py \
    --generated_dir './results/{categories}/{classes}' \
    --real_dir './datasets/real/{categories}_{classes}' \
    --output ./metrics.json \
    --image_size 256 \
    --batch_size 32
```

### Directory Layouts

- **Format A (Default)**: `<class>/image/*.png`
- **Labelme Flat**: Flat directory containing `<class>_<idx>.png` files.

## 🔗 References

- Ojha et al. 2021 (IC-LPIPS)
- Duan et al. 2023 (AnomalyDiffusion motivation)

```

```
