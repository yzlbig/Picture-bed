目前论文存在的问题：

* 图：整体框架图的部分，图注给出整个框架闭环的wrokflow 但是三者相互独立起来 没有在图中体现出整个闭环以及pipeline 数据流向 模块之间的联系

* **==写作==：每个模块需要有机结合起来的感觉 就是有什么问题 所有才有这样子的方法 重点关注的是科学问题 然后再是我们的解决方法 ，建议找一篇top的期刊和目前我们做的任务相关的论文去写作参考，按照别人的写作思路来讲自己的故事，目前提出的创新点之间没有形成连贯性，看起来比较工程**

* 实验设定部分：到底开放哪些位点、每次修改几个位点、各位点对应什么化学约束，最好用一张清楚标注的结构图说明。其他对应的方法部分，需要参考其他论文去进行足够支撑方法的实验，具体涉及的取代基也可以列出来，reflow 的有效性、反应条件化部分是否真正有效

* 方法部分：如果chem-R中encoder能够编码分子图和反应条件，这部分如果拿新的encoder再去训有点增量（对应主图里面的b方法），可以参考llm去做sft+rl，并且整体如果要讲loop的话，建议参考**agentic rag**去做，这样子abc就可以串起来，评分器的迭代优化类似于在做rerank，能不能loop起来去做fragment中atom级别的refine也可以想一下

当前其实最主要的是故事讲清楚和完整，然后实验做充分，然后方法上其实本身如果是三个创新点都足够，所以在原有基础上看怎么用类似agentic rag的方法去做abc的loop。初始生成器的监督样本的构造，参考配体和片段之间的对应关系是什么也要讲清楚



label-free?

①确实  现在生成的配体都有点乱   这个得先解决

![image-20261102195653023](https://cdn.jsdelivr.net/gh/yzlbig/Picture-bed@img/img202611021956380.png)

恶唑啉通常N是1号位，O是3号位，因此，应该在2号位去通过桥（基团）去链接P原子，而4号位和5号位通常是可修饰部分，这两个位点也通常是产生手性的核心位点，传统phox都是在5号位进行修饰 并且，恶唑啉环中唯一的NC双键应该出现在1号位与2号位之间，而不是1号位与5号位之间，这是我的模型最常出现的问题



![image-20261103101730062](https://cdn.jsdelivr.net/gh/yzlbig/Picture-bed@img/img202611031017169.png)

![image-20261102210520280](https://cdn.jsdelivr.net/gh/yzlbig/Picture-bed@img/img202611022105441.png)





分反应统计  我记得可以加上这个  四类反应  我没记错的话

![image-20261103101709214](https://cdn.jsdelivr.net/gh/yzlbig/Picture-bed@img/img202611031017548.png)



在原有单位点编辑框架下，怎样减少化学不合格候选和不可靠评分进入反馈，提高后续推荐质量？





```
conversations:
  - from: system
    value: |
      Generate the replacement fragment for the specified PHOX edit unit.
      Preserve the reference structure outside that unit and follow its exact
      cut bonds and dummy labels. Return exactly one site-prefixed fragment line.

  - from: human
    value: |
      Reaction:
      substrate1_smiles: C=C(c1ccccc1)C1CCCCC1
      substrate2_smiles: [H][H]
      product_smiles: C[C@H](c1ccccc1)C1CCCCC1
      metal: [Ir(cod)Cl]2
      metal_loading: 1/1
      solvent: DCM
      temperature_c: 20.0
      temp_bin_10c: 20

      Reference ligand:
      CC(C)[C@H]1COC([C@@H](CP(C2CCCCC2)C2CCCCC2)c2ccccc2)=N1

      Current PHOX fragments:
      R1: C1CCC([*:1])CC1
      R2: C1CCC([*:2])CC1
      R3: CC(C)[*:3]

      Current edit-unit fragment: C1CCC([*:1])CC1
      Edit unit ID: R1
      Edit unit type: independent_single_cut
      Actual cut bonds (canonical reference atom indices):
      R1: P(core atom 9)-C(fragment atom 10), bond SINGLE
      Required attachment markers: [*:1]; exactly 1 dummy atom(s).
      Core rule: target 2-oxazoline N1=C2-O3-C4-C5-N1; preserve unedited core bonds and stereo.
      P,N bridge: C_O_Si_B_linker; the reference phosphorus linker exits the ring at C2; preserve this connection outside the edit unit. C5 here is standard oxazoline C4.
      P-arm rule: no global symmetry requirement is assumed; shared components must be replaced as one unit.
      Return exactly one line:
      R1: <replacement_fragment_smiles>
      Do not output a complete ligand or assign the source candidate ee to the assembled proposal.

  - from: gpt
    value: |
      R1: c1ccc([*:1])cc1
```





![image-20261124111649722](https://cdn.jsdelivr.net/gh/yzlbig/Picture-bed@img/img202611241116987.png)



现在的最终版数据分布是什么样的呢？

 [`datasets/releases/ligand_fragment_group811_20261117`](/root/autodl-fs/datasets/releases/ligand_fragment_group811_20261117/README.md)。

| 划分     | 可用编辑单元 | 占比     | 反应组    | 上游 point | 上游 pair |
| -------- | ------------ | -------- | --------- | ---------- | --------- |
| 训练     | 4,989        | 80.0%    | 2,610     | 3,617      | 4,819     |
| 验证     | 624          | 10.0%    | 331       | 666        | 894       |
| 测试     | 624          | 10.0%    | 332       | 684        | 865       |
| **合计** | **6,237**    | **100%** | **3,273** | **4,967**  | **6,578** |

正式训练文件是 [`training/train.jsonl`](/root/autodl-fs/datasets/releases/ligand_fragment_group811_20261117/training/train.jsonl)（4,989 行），验证文件是 [`training/val.jsonl`](/root/autodl-fs/datasets/releases/ligand_fragment_group811_20261117/training/val.jsonl)（624 行）。测试集的 624 道题与答案分开存放，不进入训练配置。详细计数见 [`build_summary.json`](/root/autodl-fs/datasets/releases/ligand_fragment_group811_20261117/version/build_summary.json) 和 [`acceptance_report.json`](/root/autodl-fs/datasets/releases/ligand_fragment_group811_20261117/version/acceptance_report.json)。
