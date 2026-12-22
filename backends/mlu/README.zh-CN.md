# 寒武纪 MLU 后端

本后端通过 PrivateUse1 接入 InfiniTrain v0.7.0：支持单卡训练；装有 CNCL 时也支持框架的多卡并行（DP、TP、SP、PP、ZeRO、重计算、LoRA）。运行时和 BANG C 内核依赖 Neuware；CNNL 和 CNCL 都是可选依赖，未安装时配置阶段只给出警告：没有 CNNL 时 GEMM 回退到主机，没有 CNCL 时只有单卡。

构建时指定 `-DINFINITRAIN_BACKEND=mlu -DUSE_CUDA=OFF -DBUILD_TEST=ON`。构建后运行 `ctest --test-dir build-mlu -L '^mlu$' --output-on-failure`：包括 MLU 公共测试、六个把向量内核与标量内核逐位对拍的程序，以及按 CPU 参考值检查归约、掩码、拼接、gather 和外积入口的测试。GPT-2、Llama 3、Mixtral、Qwen 3 的示例共用主框架源码；各模型实测情况、所需数据、运行命令、历史十步结果和多卡验证结果见[英文指南](README.md)。
