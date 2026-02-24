# evaluate_benchmark.py
# 目标：测试视觉 RAG 在图表召回上的准确率 (Recall@1)

class VisualRAGEvaluator:
    def __init__(self, rag_system):
        self.rag = rag_system
        # 模拟我们标注好的 5 篇 Concealed Object Detection (COD) 论文的 ground truth
        self.eval_dataset = [
            {"query": "The diagram structure of SINet framework pipeline", "true_page": 6},
            {"query": "Table showing quantitative comparison on COD10K dataset", "true_page": 8},
            {"query": "Visual comparison of camouflaged object detection results", "true_page": 9},
            # 在实际工程中，这里会有更多标注数据...
        ]

    def run_evaluation(self, k=1):
        print(f"\n=== 开始评测 Recall@{k} ===")
        correct = 0
        total = len(self.eval_dataset)
        
        for item in self.eval_dataset:
            results = self.rag.retrieve(item["query"], top_k=k)
            retrieved_pages = [r["page"] for r in results]
            
            if item["true_page"] in retrieved_pages:
                correct += 1
                print(f"[HIT] Query: '{item['query']}' -> 成功命中 Page {item['true_page']}")
            else:
                print(f"[MISS] Query: '{item['query']}' -> 预期 Page {item['true_page']}, 实际召回 {retrieved_pages}")
                
        recall = (correct / total) * 100
        print(f"=== 评测完成 | Recall@{k}: {recall:.1f}% ===\n")

if __name__ == "__main__":
    from visual_rag import VisualRAGSystem
    rag = VisualRAGSystem(index_name="sinet_index")
    evaluator = VisualRAGEvaluator(rag)
    evaluator.run_evaluation(k=1)
