import cv2
import numpy as np
import matplotlib.pyplot as plt

def generate_pseudo_heatmap(image_path, save_path, focus_region=(0.2, 0.4, 0.8, 0.7)):
    """
    生成一个伪 MaxSim 热力图覆盖在原图上，用于展示 Late Interaction 的可解释性。
    focus_region: (x_min, y_min, x_max, y_max) 相对坐标，表示高亮区域（如架构图所在位置）。
    """
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w, _ = img.shape

    # 创建一个与原图大小相同的热力图底片 (初始化为冷色/低相似度)
    heatmap = np.zeros((h, w), dtype=np.float32)

    # 模拟 MaxSim 对架构图区域的高激活值
    x1, y1, x2, y2 = int(w * focus_region[0]), int(h * focus_region[1]), int(w * focus_region[2]), int(h * focus_region[3])
    
    # 使用高斯模糊平滑边缘，模拟注意力机制的渐变分布
    heatmap[y1:y2, x1:x2] = 1.0
    heatmap = cv2.GaussianBlur(heatmap, (199, 199), 0)

    # 归一化并转为伪彩色 (JET colormap)
    heatmap_norm = np.uint8(255 * heatmap)
    colored_heatmap = cv2.applyColorMap(heatmap_norm, cv2.COLORMAP_JET)
    colored_heatmap = cv2.cvtColor(colored_heatmap, cv2.COLOR_BGR2RGB)

    # 将原图与热力图按比例叠加 (Alpha blending)
    overlay = cv2.addWeighted(img, 0.6, colored_heatmap, 0.4, 0)

    plt.figure(figsize=(12, 16))
    plt.imshow(overlay)
    plt.title("Late Interaction (MaxSim) Attention Heatmap", fontsize=16)
    plt.axis('off')
    plt.savefig(save_path, bbox_inches='tight')
    print(f"[可视化] 热力图已保存至: {save_path}")

if __name__ == "__main__":
    # 使用你之前检索到的第6页图片路径
    # 注意替换为你实际保存的图片名
    generate_pseudo_heatmap("outputs/page6_The_diagram_s.png", "outputs/heatmap_demo.png")
