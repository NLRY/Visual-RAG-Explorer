import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import base64
from io import BytesIO
from PIL import Image
import dashscope
from dashscope import MultiModalConversation
from byaldi import RAGMultiModalModel

# 1. 环境变量与安全配置 (C9 工程规范：绝对不在代码里硬编码 Key)
# 运行前在终端执行: export DASHSCOPE_API_KEY="sk-xxxx"
dashscope.api_key = os.getenv("DASHSCOPE_API_KEY")

class VisualRAGSystem:
    def __init__(self, index_name="cod_paper_index", model_name="vidore/colqwen2-v0.1"):
        self.index_name = index_name
        self.model_name = model_name
        self.rag_model = self._load_or_create_index()

    def _load_or_create_index(self):
        print(f"[初始化] 正在加载视觉 RAG 索引: {self.index_name}...")
        try:
            return RAGMultiModalModel.from_index(self.index_name)
        except Exception:
            print("[警告] 未找到本地索引，准备构建新索引...")
            return RAGMultiModalModel.from_pretrained(self.model_name)

    def build_index(self, pdf_path):
        print(f"[索引构建] 正在处理 PDF: {pdf_path}")
        self.rag_model.index(
            input_path=pdf_path,
            index_name=self.index_name,
            store_collection_with_index=True,
            overwrite=True
        )
        print("[索引构建] 完成！")

    def retrieve(self, query, top_k=1, save_dir="outputs"):
        print(f"\n[检索] Query: '{query}'")
        results = self.rag_model.search(query, k=top_k)
        
        os.makedirs(save_dir, exist_ok=True)
        retrieved_data = []

        for rank, res in enumerate(results):
            print(f"  -> Rank {rank+1} | 命中页码: Page {res.page_num} | 得分: {res.score:.4f}")
            if hasattr(res, 'base64') and res.base64:
                image_data = base64.b64decode(res.base64)
                img = Image.open(BytesIO(image_data))
                
                safe_query = query.replace(" ", "_").replace("?", "")[:15]
                img_path = os.path.join(save_dir, f"page{res.page_num}_{safe_query}.png")
                img.save(img_path)
                
                retrieved_data.append({"page": res.page_num, "path": img_path, "score": res.score})
        return retrieved_data

    def generate_answer(self, image_path, prompt):
        if not dashscope.api_key:
            return "[错误] 未设置 DASHSCOPE_API_KEY 环境变量。"
            
        print(f"[生成] 正在请求云端大模型分析图表: {image_path}")
        messages = [{
            "role": "user",
            "content": [{"image": f"file://{image_path}"}, {"text": prompt}]
        }]
        response = MultiModalConversation.call(model='qwen-vl-max', messages=messages)
        if response.status_code == 200:
            return response.output.choices[0].message.content
        return f"API 调用失败: {response.code}"

if __name__ == "__main__":
    # 使用示例
    rag = VisualRAGSystem(index_name="demo_index")
    
    # 假设 demo.pdf 是我们要处理的 SINet-V2 相关论文
    pdf_file = "/mnt/c/demo.pdf" 
    if not os.path.exists(".byaldi/demo_index"):
        rag.build_index(pdf_file)

    queries = [
        "What is the architecture shown in the figure?",
        "The diagram structure of SINet framework pipeline"
    ]

    for q in queries:
        hits = rag.retrieve(q, top_k=1)
        if hits and "SINet" in q:  # 仅对精准查询进行大模型生成
            ans = rag.generate_answer(hits[0]["path"], "请作为计算机视觉专家，解析这张隐藏目标检测网络架构图的数据流向。")
            print(f"\n[模型解析]\n{ans}\n{'-'*40}")
