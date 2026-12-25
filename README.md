# RootFuse

RootFuse 是一个面向 Solidity 智能合约的函数级漏洞检测框架，支持检测**重入、整数溢出与下溢、访问控制**三类漏洞。

功能相似的合约函数可能具有不同的安全行为。例如，两个提现函数都会转账并扣减余额，但操作顺序会影响外部回调时能够读到的余额。RootFuse 引导大语言模型从漏洞根因的角度描述这些关键操作之间的关系，再将描述与源代码结合，用于判断目标函数是否存在漏洞。

![RootFuse 整体框架：根因知识库构建、基于模式感知检索的描述生成与自适应门控语义融合](assets/rootfuse.png)

1. **构建根因知识库**。将合约函数及其上下文与安全行为模式、根因解释关联起来。
2. **生成根因感知描述**。使用 CodeT5+ 检索语义相似的候选案例，结合安全行为模式相似度重新排序。大语言模型参考排名第一的案例，根据目标函数及其上下文生成描述。
3. **融合语义并预测漏洞**。使用 CodeBERT 分别编码源代码和描述，通过自适应门控机制融合两种表示，完成漏洞分类。

<details>
<summary>查看示例：同一个提现函数的常规描述与根因感知描述有何区别？</summary>

常规描述概括了余额检查、转账和扣款流程。根因感知描述进一步指出，外部调用发生在余额扣减之前，接收方回调时仍可能读到原余额。

![Collect 函数的常规描述、源代码与根因感知描述对比](assets/collect.png)

</details>

## 环境准备

建议使用 Python 3.8，并根据本机 CUDA 版本安装 PyTorch（CPU 也可运行，但较慢）。在本目录执行：

```powershell
pip install -r requirements.txt
```

首次运行时，如本地模型目录不存在，项目会下载并缓存 `CodeT5+` 和 `CodeBERT`。

生成 RAG 描述需要配置 API Key：将密钥写入 `utils/api_key_gpt5.2.txt`，并按需修改 `generate_vul_desc_rag_new_top1.py` 中的接口地址与模型名称。

## 一键运行

```powershell
python train_with_rag_new_new.py --type Reentrancy --folds 5 --epochs 50 --batch-size 32
python train_with_rag_new_new.py --type "Integer Overflow" --folds 5 --epochs 50 --batch-size 32
python train_with_rag_new_new.py --type "Access Control" --folds 5 --epochs 50 --batch-size 32
```

流程依次执行：构建索引、检索 Top-K 样本、生成描述、提取向量和训练分类器。


## 主要目录

```text
generate_vul_reports/   RAG 样本库
data/<type>/            目标数据、描述、向量和实验结果
rag_index_new/          FAISS 检索索引
utils/                  模型加载、向量提取与工具脚本
```

```text
build_rag_index.py                构建 RAG 索引
export_rag_topk.py                导出检索结果
rag_search.py                     执行相似代码检索
generate_vul_desc_rag_top1.py     生成 RAG 辅助描述
utils/source_embedding.py             提取 CodeBERT 向量
train_with_rag_new_new.py             训练融合分类器
utils/model_loader.py                 加载并缓存模型
```

