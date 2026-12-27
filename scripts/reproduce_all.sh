#!/usr/bin/env bash
# 一键复现必做部分的全部实验结果(无需 GPU / 无需联网)
set -e
cd "$(dirname "$0")/.."
mkdir -p logs reports/figures

echo "== 1/5 有监督超参数网格搜索(+收敛曲线) =="
python3 ml/exp_supervised.py --folds 5 | tee logs/supervised.log

echo "== 2/5 K-Means 分群数搜索(轮廓系数 + 手肘 + ARI) =="
python3 ml/exp_cluster.py | tee logs/cluster.log

echo "== 3/5 推荐算法对比 + SocialMF 冷启动复现与改进 =="
python3 ml/exp_recommend.py | tee logs/recommend.log

echo "== 4/5 大模型审核模块评测(含重试/降级链路验证) =="
python3 ml/exp_llm.py | tee logs/llm.log

echo "== 5/5 推荐接口性能基准(优化前后 P95 分解) =="
python3 ml/exp_perf.py | tee logs/perf.log

echo "全部结果已写入 reports/ , 启动服务: python app/main.py"
