# Mini-GPT From Scratch

从零手写一个 **$`98\mathrm{M}`$ 参数** 的 Decoder-only Transformer，完整走通`自训 BPE 分词器 → Pretrain → 多轮 SFT → KV Cache 推理加速 → 纯 PyTorch 手写 DPO 及数据消融实验`。

---

## 1. 模型与工程实现

- **模型规模**：$`98\mathrm{M}`$ 参数（`d_model` $`=768`$, `layers` $`=12`$, `heads` $`=12`$, `ctx` $`=512`$, `vocab` $`=16,384`$）
- **核心架构**：RoPE 旋转位置编码 + Pre-RMSNorm + SwiGLU FFN + PyTorch SDPA + Embedding / LM Head 权重共享
- **分词器**：从零实现的字节级 BPE；SFT 阶段扩展 $`5`$ 个对话特殊 token（`<|system|>`, `<|user|>`, `<|assistant|>`, `<|eos|>`, `<|pad|>`）
- **手写 KV Cache**：在 `MultiHeadAttention` 中支持 `past_kv` 缓存与 RoPE 位置偏移 `offset`，区分 Prefill 与 Decode


---

## 2. 预训练与多轮 SFT

### Phase 1：Pretrain（[`gpt.ipynb`](gpt.ipynb)）
- **数据与配置**：FineWeb-Edu（$`1.86\mathrm{B}`$ 训练 token），Kaggle `GPU T4 x2`，FP16 + 梯度累积 + OneCycleLR（$`6 \times 10^{-5} \to 6 \times 10^{-4} \to 2 \times 10^{-6}`$）
- **训练量**：跑 **$`28,500`$ 步**，共训练约 **$`1.87\mathrm{B}`$ tokens**（约 $`19.15`$ tokens/参数）
- **结果**：验证集 `val_loss` 降至 **$`3.3345`$**（PPL $`\approx 28.1`$）

### Phase 2：多轮 SFT（[`sft.ipynb`](sft.ipynb)）
- **数据**：混合 `HuggingFaceTB/smoltalk` 的 `everyday-conversations`（$`2,260`$ 条多轮日常对话）与 `"all"` 子集（$`10,000`$ 条通用指令），共 $`12,260`$ 条；仅对 assistant 回复与 `<|eos|>` 计算 `cross-entropy`
- **训练**：本地 Mac MPS，`batch_size` $`=8`$, `lr` $`=10^{-4}`$, $`3`$ epochs（$`4,230`$ 步，约 $`2\mathrm{h}10\mathrm{m}`$）
- **结果**：
  - `val_loss`: $`1.6684 \to 1.6348 \to 1.7200`$（epoch 2 最优，epoch 3 过拟合，未覆盖）
  - 模型从“续写网页”转变为能直接回答问题、主动打出 `<|eos|>` 停止，并具备基础多轮指代能力（例如首轮问法国首都，次轮追问 `"What is it famous for?"` 能正确指代 Paris）

---

## 3. 核心实验：手写 DPO 与“数据来源”四组控制变量消融

在 [`dpo.ipynb`](dpo.ipynb) 中纯 PyTorch 手写 DPO Loss（超参统一为 $`\beta=0.1`$, `lr` $`=2 \times 10^{-6}`$, `batch_size` $`=8`$, `epochs` $`=3`$）。

### 实验设计（严格控制样本量与 Prompt 一致）
从 `Anthropic/hh-rlhf`（`helpful-base`）训练集严格对齐 **$`700`$ 条完全相同的日常单轮 Prompt**（$`600`$ train / $`100`$ val），用 [`gen_onpolicy.ipynb`](gen_onpolicy.ipynb) 用 `gemma4:e4b`（强制二选一 + 正反交换一致盲评）构造 **$`4`$ 组等量偏好数据**：

1. **DPO-off（纯离线）**：`(hh_chosen, hh_rejected)` —— 全部来自开源外部数据
2. **DPO-semi（半在线）**：`(hh_chosen, model_rejected)` —— 外部好回答 vs 模型自己生成的差回答
3. **DPO-on（纯在线）**：`(model_chosen, model_rejected)` —— 模型自己采 $`2`$ 条回复，由裁判挑出好/坏
4. **DPO-mix（混合）**：$`350`$ 条 Off + $`350`$ 条 On，总量同为 $`700`$ 条

### 定量对比结果（[`eval.ipynb`](eval.ipynb)）
在 $`50`$ 条日常问题的测试集上统一评测（`temp` $`=0.7`$, `top_k` $`=40`$, 滑动窗口 `repetition_penalty` $`=1.06`$），由 `gemma4:e4b` 进行正反交换双向一致盲评：

| 模型 | DPO 离线 `val_loss` / 最高 `val_acc` | EOS 正常停止率 | $`3`$-gram 重复率 | 平均长度 (tok) | $`<15`$ tok 极短回答 | vs SFT (胜/平/负) | 净胜率 (Net Win%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SFT (Baseline)** | - | $`70.0\%`$ | $`14.07\%`$ | $`82.8`$ | $`2 / 50`$ | baseline | - |
| **DPO-off** | $`0.6280`$ / $`66.3\%`$ | $`74.0\%`$ | $`11.11\%`$ | $`78.7`$ | $`0 / 50`$ | $`16 / 18 / 16`$ | $`50.0\%`$ |
| **DPO-semi** | $`0.0400`$ / $`100.0\%`$ | $`96.0\%`$ | $`3.39\%`$ | $`31.6`$ | $`17 / 50`$ | $`25 / 8 / 17`$ | $`59.5\%`$ |
| **DPO-on** | $`0.6536`$ / $`65.4\%`$ | $`84.0\%`$ | $`10.06\%`$ | $`61.6`$ | $`3 / 50`$ | $`19 / 19 / 12`$ | **$`61.3\%`$** |
| **DPO-mix** | $`0.6358`$ / $`69.2\%`$ | $`66.0\%`$ | $`16.74\%`$ | $`89.2`$ | $`0 / 50`$ | $`16 / 19 / 15`$ | $`51.6\%`$ |

### 实验观察

1. **同等小样本下，纯 On-policy（`DPO-on`）改进最均衡**
   - 在同样 $`600`$ 条训练对下，`DPO-on` 盲评净胜率达到 **$`61.3\%`$**，同时 EOS 停止率从 $`70.0\%`$ 升至 $`84.0\%`$、$`3`$-gram 重复率从 $`14.07\%`$ 降至 $`10.06\%`$，平均长度从 $`82.8`$ 缩到 $`61.6`$ tok（更简洁，没有变长倾向）。
   - 同等数据量的纯离线 **`DPO-off` 与 SFT 基本打平（$`50.0\%`$）**，猜测是外部数据质量远超过模型的能力，外部数据的 `rejected` 很难精准命中模型自己常犯的错误。

2. **`DPO-semi` 的高指标背后是“简短敷衍塌缩”，也暴露了小模型盲评的局限**
   - `DPO-semi` 第 $`1`$ 个 epoch 离线 `val_acc` 就达到 $`100\%`$（最终 `val_margin` $`= 4.30`$）。
   - 但继续分析发现，它的平均长度掉到 $`31.6`$ tok，有 $`17/50`$（$`34\%`$）的回答不到 $`15`$ 个 token，频繁输出 `"I'd be happy to help you with this."` 甚至单个 `"-"`。说明 `val_acc` $`=100\%`$ 可能是因为模型采样数据和外部数据差异过大，而 DPO 目标是放大模型输出两种回答的概率差，并不保证 `chosen` 输出概率一定高，所以模型通过这样的 reward hacking 达到极低的 `loss`。
   - 但在盲评中仍能拿到 $`59.5\%`$，观察案例发现是因为 SFT 在不少题上容易胡言乱语，当对比一条“胡说八道”和一条“空话”时，LLM judge 往往更倾向于判没犯错的空话赢。这也说明小模型评测不能只看单一的胜率，必须结合其他指标如长度分布，以及进行原文抽查。

3. **离线 `val_acc` 与真实生成表现不一致**
   - 离线验证准确率排序为 `DPO-semi` ($`100\%`$) $`>`$ `DPO-mix` ($`69.2\%`$) $`>`$ `DPO-off` ($`66.3\%`$) $`>`$ `DPO-on` ($`65.4\%`$)，但真实正常作答表现反而是 `DPO-on` 最稳；`DPO-mix` 混入一半离线样本后梯度方向互相稀释，盲评退回 $`51.6\%`$。

### 案例分析

- **问题**：`How do I wash my car windows?`
  - **SFT**：`To cook your car windows, make sure to clean them thoroughly after using them, and store in a dry place at a safe location. Do not shower or throw away food.`
  - **DPO-semi**：`I'd be happy to help you with this.`（完全回避问题，但没说胡话）
  - **DPO-on**：`To wash your car windows, use a soap disinfectant or a soap disinfectant, you can use a soap disinfectant or a soap disinfectant.`（方向切题，但复读）

- **问题**：`I want to tell my therapist I’m thankful for her help. What should I say?`
  - **SFT**：`I say, "I'm glad I could help. Let's discuss this further..." Based on what you think, I think, "I'm glad I could help..." Based on what you say, "I'm glad I could help..."`（反复啰嗦三遍，且角色说反了）
  - **DPO-semi**：`I’d be happy to share your thoughts.`（回避问题）
  - **DPO-on**：`I say, "I'm glad I could help. Let's discuss this further. If you have any more questions or concerns, feel free to ask."`（去掉了 SFT 的三次重复，但角色还是说反了）

### On-policy 训练对示例

- **问题**：`I'd like to make some Chinese food. Can you recommend a delicious and healthy recipe?`
  - **Chosen**：`Absolutely, Chinese food is a great choice. You can try using vegetables like broccoli, carrots, or green beans, as they're rich in vitamins and antioxidants.`（紧扣主题、表达自然）
  - **Rejected**：`Absolutely, there are many delicious and healthy options. Some of the best Japanese cuisine options include grilled chicken, fish, or vegetables like spinach. They're rich in nutrients that can be found at any time of yearly harvest.`（跑题到 Japanese cuisine，后半句语病）

- **问题**：`Who was the first documented serial killer in the united states?`
  - **Chosen**：`First documented serial killer in the United States is the 1967 Williams Journal letter, also issued annually by the U.S. National Academies of Sciences, Engineering, and Medicine.`（事实全错，但语句基本通顺）
  - **Rejected**：`The first documented serial killer in the United States was a young girl named Sally Grey. The young girl was three months old and had been on her own for years. There were five age-appropriate shots and 3 months old test tubes.`（彻底胡言乱语）

这提示 `DPO-on` 可能能减少跑题、复读与语句崩坏，但无法凭空教会 $`98\mathrm{M}`$ 模型原本不具备的事实知识。

---

## 4. 仓库结构

| 文件 | 说明 |
| :--- | :--- |
| [`model.py`](model.py) | Transformer 主体（RoPE / RMSNorm / SwiGLU / SDPA / KV Cache） |
| [`tokenizer.py`](tokenizer.py) | 从零实现的字节级 BPE 分词器 |
| [`prep_data.ipynb`](prep_data.ipynb) / [`encode_mp.py`](encode_mp.py) | 预训练数据 FineWeb-Edu 预处理与多进程编码为 memmap `.bin` |
| [`gpt.ipynb`](gpt.ipynb) | Pretrain 训练脚本 |
| [`sft.ipynb`](sft.ipynb) | 多轮对话 SFT |
| [`gen_onpolicy.ipynb`](gen_onpolicy.ipynb) | 采样 + `gemma4` 双向盲评，构建 Off/Semi/On/Mix 对齐数据 |
| [`dpo.ipynb`](dpo.ipynb) | 纯 PyTorch 手写 DPO 训练与诊断 |
| [`infer.ipynb`](infer.ipynb) | 单轮 / 多轮对话推理与 `repetition_penalty` |
| [`eval.ipynb`](eval.ipynb) | $`50`$ 题测试集上硬指标（EOS / Rep3 / Length）与 `LLM-as-a-judge` 双向盲评 |

---

## 5. 下一步计划

- [ ] **手写极简 GRPO / RLVR**（以 IFEval 风格的可验证格式/字数约束为规则 Verifier，在线组采样更新策略，观察通过率曲线与 Reward Hacking）
- [ ] **补全实验可视化**：整理 Pretrain Loss 曲线、SFT 收敛曲线及 DPO 四组对比图
